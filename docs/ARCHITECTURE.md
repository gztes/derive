# derive — Technical Architecture & Math Reference

`derive` implements a complete modern reasoning LLM stack from scratch in pure PyTorch with zero model-library or RL-framework dependencies.

---

## 1. Transformer Internals (`src/derive/model.py`)

### Pre-Norm RMSNorm
Every sub-layer applies Root Mean Square Layer Normalization before attention and feed-forward projections, computing variance in `fp32` for `bf16` numerical stability:

$$\text{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{d}\sum_{i=1}^d x_i^2 + \epsilon}} \odot \gamma$$

### Rotary Positional Embeddings (RoPE)
Query and key vectors are rotated in 2D subspaces at position $m$ using frequencies $\theta_k = 10000^{-2k/d_h}$:

$$\begin{pmatrix} x'_{2k} \\ x'_{2k+1} \end{pmatrix} = \begin{pmatrix} \cos(m\theta_k) & -\sin(m\theta_k) \\ \sin(m\theta_k) & \cos(m\theta_k) \end{pmatrix} \begin{pmatrix} x_{2k} \\ x_{2k+1} \end{pmatrix}$$

Explicit `position_ids` tensors allow **left-padded batched KV-cached generation** to produce bit-for-bit identical logits to unbatched decoding (verified to `< 1e-5` in `tests/test_model.py`).

### Grouped-Query Attention (GQA) + KV-Cache
Queries use $H_q$ heads while keys and values share $H_{kv} < H_q$ heads, reducing KV-cache footprint by $1 - H_{kv}/H_q$ (50% on `nano` `4:2`, 75% on `small`/`base` `8:2`). During GRPO, sampling $G = 8$ rollouts per prompt in a single KV-cached batch eliminates $O(T^2)$ prefix recomputation.

### Bias-Free SwiGLU
$$\text{SwiGLU}(x) = W_{\text{down}}\!\left(\text{SiLU}(W_{\text{gate}} x) \odot W_{\text{up}} x\right)$$

---

## 2. Hybrid Muon + AdamW Optimizer (`src/derive/optim.py`)

Hidden 2D Transformer weight matrices ($W_q, W_k, W_v, W_o, W_{\text{gate}}, W_{\text{up}}, W_{\text{down}}$) can be optimized with **Muon** (MomentUm Orthogonalized by Newton-Schulz), while token embeddings / tied LM head / 1D RMSNorm parameters remain on AdamW.

For a 2D momentum matrix $G$, 5 quintic Newton-Schulz iterations approximate the polar factor $UV^\top$:

$$X_0 = \frac{G}{\|G\|_F + \epsilon}, \qquad X_{k+1} = a X_k + \left(b X_k X_k^\top + c (X_k X_k^\top)^2\right) X_k$$

with $(a, b, c) = (3.4445, -4.7750, 2.0315)$ and rectangular aspect-ratio scaling $\sqrt{\max(1, m/n)}$.

---

## 3. Pure PyTorch GRPO / RLVR (`src/derive/train_grpo.py`)

For each prompt $q$, the current policy $\pi_{\text{old}}$ generates a group of $G$ rollouts $\{o_1, \dots, o_G\}$ via batched KV-cached sampling. Each rollout is scored deterministically by the AST verifier ($r_i \in \{0.0, 0.1, 0.2, 1.0\}$):

1. **Zero-Variance-Safe Group Advantage:**
   $$A_i = \begin{cases} \dfrac{r_i - \mu_g}{\sigma_g + \epsilon} & \text{if } \sigma_g > 10^{-6} \\ 0 & \text{otherwise} \end{cases}$$

2. **Completion-Only Token Objective (PPO Clipped Surrogate + Unbiased Schulman KL):**
   Let $m_{i,t} \in \{0, 1\}$ mask out prompt and padding tokens, and $\rho_{i,t} = \exp(\log \pi_\theta(a_t) - \log \pi_{\text{old}}(a_t))$.

   $$D_{\text{KL}}^{(i,t)} = \exp(\log \pi_{\text{ref}} - \log \pi_\theta) - (\log \pi_{\text{ref}} - \log \pi_\theta) - 1 \ge 0$$

   $$\mathcal{L}_{\text{GRPO}}(\theta) = -\frac{\sum_{i,t} m_{i,t} \left[\min\!\left(\rho_{i,t} A_i,\; \text{clip}(\rho_{i,t}, 1-\epsilon, 1+\epsilon) A_i\right) - \beta D_{\text{KL}}^{(i,t)}\right]}{\max\!\left(1, \sum_{i,t} m_{i,t}\right)}$$

---

## 4. Anti-Reward-Hacking Verification & CoT Faithfulness (`env.py`, `analyze.py`)

RL policies aggressively exploit weak verifiers. `derive` enforces three strict guards:
1. **No `eval()`:** Parses `<answer>` via `ast.parse(..., mode="eval")`, allowing only non-negative integer literals and `+ - * /` (exact rational `Fraction` evaluation).
2. **Multiset number check:** Every integer literal used in `<answer>` must satisfy `Counter(used) <= Counter(prompt.numbers)` — preventing the model from inventing the target directly or reusing a number twice.
3. **CoT faithfulness & failure taxonomy:** `analyze.py` independently verifies every intermediate `a op b = c` step inside `<think>` and checks whether the final `<think>` value matches the evaluated `<answer>`, separating genuine reasoning gains from unfaithful guessing.
