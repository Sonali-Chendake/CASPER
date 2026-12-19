# Methodology — CASPER Framework

## 1. Problem Formulation

Given an imbalanced visual dataset $`\mathcal{D} = \{(x_i, y_i)\}_{i=1}^N`$ with $`y_i \in \{1, \dots, C\}`$, a feature encoder $E_\phi : \mathcal{X} \to \mathcal{Z}$ maps each input image into a $d$-dimensional latent representation:

```math
z_i = E_\phi(x_i) \in \mathbb{R}^d
```

For a minority class $c$, the set of real minority latent vectors is $`\mathcal{S}_c = \{z_i \mid y_i = c\}`$ with cardinality $N_{\text{real}}^{(c)}$. Rather than forcing 1:1 numerical parity with the majority class, CASPER synthesizes a validated set $\mathcal{S}_{\text{syn}}^{(c)}$ regulated by geometric candidate validation and saturation-aware stopping.

---

## 2. Four Geometric Sample Generation Strategies (M1–M4)

For each minority seed $z_i \in \mathcal{S}_c$, a neighbour $z_j \in \mathcal{N}_k(z_i)$ is randomly drawn from the $k$-nearest intra-class neighbourhood ($`k = \min(5, N_{\text{real}}^{(c)} - 1)`$, strictly excluding $z_i$).

### M1: Euclidean Generation (Comparison Baseline)
- **Implementation:** [`src/methods/m1_euclidean/generator.py`](../src/methods/m1_euclidean/generator.py)
- **Neighbour Selection:** Euclidean distance $`d(z_i, z_j) = \|z_i - z_j\|_2`$ (Eq. 4).
- **Generation:** Linear chord interpolation (Eq. 5):
```math
z_{\text{syn}} = z_i + \lambda(z_j - z_i), \quad \lambda \sim \mathcal{U}(0, 1)
```
- **Geometric Intuition:** Confines new points strictly inside the local convex hull segment connecting $z_i$ and $z_j$, minimizing boundary crossings under high class overlap (Category I: Fashion-MNIST, Caltech-101).

### M2: Cosine Generation (Comparison Strategy)
- **Implementation:** [`src/methods/m2_cosine/generator.py`](../src/methods/m2_cosine/generator.py)
- **Neighbour Selection:** Cosine similarity $`s(z_i, z_j) = \frac{z_i^T z_j}{\|z_i\|_2 \|z_j\|_2}`$ (Eq. 6).
- **Generation:** Chord interpolation along cosine-selected pairs (Eq. 7) — and SLERP along spherical arcs in directional manifold experiments (`use_slerp=True` in Exp 21/22):
```math
z_{\text{syn}} = z_i + \lambda(z_j - z_i)
```
- **Geometric Intuition:** Pairs samples by angular orientation rather than vector magnitude, preserving directional semantic rays under illumination/contrast shifts (Category II: GTSRB, Oxford Flowers 17).

### M3: Perpendicular Generation (Comparison Strategy)
- **Implementation:** [`src/methods/m3_perpendicular/generator.py`](../src/methods/m3_perpendicular/generator.py)
- **Neighbour Selection:** Euclidean $k$-NN.
- **Orthogonal Direction:** Let $v = z_j - z_i$ (Eq. 8). Removing its component parallel to $z_i$ via Gram–Schmidt orthogonalization yields (Eq. 9):
```math
\Delta z = v - \frac{v^T z_i}{z_i^T z_i} z_i
```
  With two numerical fallbacks: (i) if $`\|z_i\|_2 < 10^{-7}`$, sample $`\eta \sim \mathcal{N}(0, I)`$ and normalize; (ii) if $`\|\Delta z\|_2 < 10^{-7}`$ ($v$ parallel to $z_i$), draw $`\eta \sim \mathcal{N}(0, I)`$ and project perpendicular to $z_i$.
- **Generation (Eq. 10):**
```math
z_{\text{syn}} = z_i + \lambda \|z_j - z_i\|_2 \frac{\Delta z}{\|\Delta z\|_2}
```
- **Geometric Intuition:** Explores directions orthogonal to the seed vector, expanding support volume beyond repeated 1D interpolation chords in well-separated, scattered clusters (Category III: MNIST, CIFAR-10, Cats & Dogs).

### M4: Cosine–Perpendicular Generation (**Proposed Combined Strategy**)
- **Implementation:** [`src/methods/m4_cosine_perpendicular/generator.py`](../src/methods/m4_cosine_perpendicular/generator.py)
- **Neighbour Selection:** Cosine similarity $k$-NN (Eq. 6).
- **Generation (Eq. 11):**
```math
z_{\text{syn}} = z_i + \lambda(z_j - z_i) + \alpha \|z_j - z_i\|_2 \frac{\Delta z}{\|\Delta z\|_2}
```
  where $`\lambda \sim \mathcal{U}(0, 1)`$ controls progress along the neighbour chord and $`\alpha \sim \mathcal{N}(0, \sigma^2)`$ ($\sigma = 0.10$), clipped to `[-0.25, 0.25]`, controls lateral displacement.
- **Geometric Intuition:** Follows continuous, high-alignment minority manifolds along angularly aligned neighbours while adding controlled transverse thickness around the trajectory (Category IV: CarDD, EuroSAT RGB).

---

## 3. Dual-Stage Candidate Validation (Section 2.3)

Every candidate $z_{\text{cand}}$ must pass both gates before entering $\mathcal{S}_{\text{syn}}^{(c)}$:

1. **Gate A — Boundary-Clearance Criterion (Eqs. 12–13):**
```math
M(z) = \min_{x_k : y_k \neq c} \|z - E_\phi(x_k)\|_2, \qquad M(z_{\text{cand}}) \ge \beta \min\big(M(z_i), M(z_j)\big), \quad \beta = 0.92
```
   *(Note: Cosine margin $1 - \max \cos(\cdot)$ is used in vectorized scripts in Exp 17/18/20/21; see [`docs/reproducibility.md`](reproducibility.md)).*
2. **Gate B — Redundancy Criterion (Eqs. 14–16):**
```math
R(z_{\text{cand}}) = \max_{z_k \in \mathcal{S}_c \cup \mathcal{S}_{\text{syn}}^{(c)}} \frac{z_{\text{cand}}^T z_k}{\|z_{\text{cand}}\|_2 \|z_k\|_2} < \tau_{\text{red}}
```
   where:
```math
\tau_{\text{red}} = Q_{0.95}\!\left(\left\{\frac{z_u^T z_v}{\|z_u\|_2 \|z_v\|_2} \;\middle|\; u \neq v,\; z_u, z_v \in \mathcal{S}_c\right\}\right)
```
   is computed offline per minority class.

---

## 4. Multi-Tiered Saturation-Aware Stopping (Section 2.4)

1. **Level 1 — Acceptance-Rate Monitoring (Local Seed Deactivation, Eqs. 17–18):**  
   Candidates are drawn in batches of $B = 20$ per active seed. If the sliding-window moving average $`\bar{A}_i(t) = \frac{1}{W} \sum_{m=0}^{W-1} A_i(t - m)`$ over $W = 3$ rounds falls below $\alpha_{\min} = 0.15$ (< 9 accepted out of 60 attempts), seed $z_i$ is deactivated.
2. **Level 2 — Latent-Space Dispersion Monitoring (Eqs. 19–21):**  
   Computes average pairwise Euclidean distance $D_i(t)$ in $`\mathcal{S}_{i,t} = \{z_i\} \cup \mathcal{N}_k(z_i) \cup \mathcal{S}_{\text{syn}}(z_i)`$ and deactivates seed $z_i$ when $|D_i(t) - D_i(t-1)| < \varepsilon = 10^{-4}$.
3. **Level 3 — Global Computational Limits (Eqs. 22–23):**  
   - Attempt budget ceiling: $`T_{\max}(c) = \max\big(2000, 15 \times (N_{\text{maj}} - N_{\text{real}}^{(c)})\big)`$.
   - Synthetic multiplier bound: $`N_{\text{syn}}^{(c)} \le \min\big(3 N_{\text{real}}^{(c)}, N_{\text{maj}} - N_{\text{real}}^{(c)}\big)`$.
   - Termination when all seeds in $\mathcal{S}_c$ are deactivated.

---

## 5. Baselines

1. **Baseline (Real Only):** Imbalanced training set with no synthetic oversampling.
2. **DeepSMOTE (1:1 Parity)** (Dablain et al., 2023): Euclidean $k$-NN SMOTE interpolation in Conv-AE / latent space until full 1:1 class parity (`src/baselines/deepsmote_baseline.py`, `experiments/exp18*`, `exp19*`, `exp20*`, `exp21*`).
3. **Faithful RAE (1:1 Parity)** (Mondal et al., 2023): Class-preserving Regularized Auto-Encoder with conditional decoder, critic, and stochastic latent mixer (`src/baselines/faithful_rae.py`, `experiments/exp19*`, `exp20*`).

---

## 6. Empirical Strategy-Selection Policy (Section 3.3, Eq. 28)

Using the training set's **Class Overlap Index (COI)** and **Minority Neighborhood Alignment (MNA)** (`src/evaluation/geometric_characteristics.py`):

```math
\pi(\mathcal{D}) = \begin{cases} M_1, & \text{COI} \ge 10\% \text{ and MNA} < 0.80 \\ M_2, & 4\% \le \text{COI} < 10\% \text{ and MNA} < 0.80 \\ M_3, & \text{COI} < 4\% \text{ and MNA} < 0.80 \\ M_4, & \text{MNA} \ge 0.80 \end{cases}
```
