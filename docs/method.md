# Method

## 1. Spectral Residual Saliency

We use the spectral residual method from Hou & Zhang (2007) to identify salient regions. Given a grayscale image `I`, the log-amplitude spectrum `L(f) = log|F(I)|` is smoothed with a Gaussian to obtain a "prior" `L̄(f)`. The spectral residual `R(f) = L(f) - L̄(f)` captures unusual frequencies. The saliency map is:

```
S = G(|IFFT(exp(R(f) + iφ(f)))|²)
```

where `φ(f)` is the original phase spectrum and `G` is a Gaussian blur. This runs in O(HW log HW) per image and requires no learned parameters.

**Implementation:** `src/saliency.py:spectral_residual_saliency`  
**Reference:** X. Hou and L. Zhang, "Saliency detection: A spectral residual approach," CVPR 2007.

---

## 2. Peak Detection

Local maxima of the saliency map are found with a maximum filter. A border mask suppresses FFT edge artifacts (3-pixel margin). Peaks are kept in descending saliency order with a minimum inter-peak distance of 4 pixels, returning the top `k=5` seed coordinates.

**Implementation:** `src/saliency.py:find_top_k_peaks`

---

## 3. Tero PDE Slime Model

The Tero et al. (2010) model treats the image as a network of nodes (pixels) connected by edges with time-varying conductivities `D_{ij}(t)`. Flow is driven by pressure differences according to Kirchhoff's current law:

```
∑_j  D_{ij} (p_i - p_j) = b_i
```

where `b_i = +1` at the source node, `b_i = -1/K` at each of `K` sink nodes, and `b_i = 0` elsewhere. This is a sparse linear system solved with `scipy.sparse.linalg.spsolve` (direct sparse solver).

The flow through edge `(i,j)` is:

```
Q_{ij} = D_{ij} |p_i - p_j|
```

Conductivities are updated with the nonlinear reinforcement rule from Tero et al.:

```
dD_{ij}/dt = f(Q_{ij}) - μ D_{ij}
     f(Q) = Q^γ / (1 + Q^γ)
```

With `γ > 1`, f(Q) has an inflection point: weakly-used edges decay to zero while heavily-used edges are reinforced. This produces redundant networks with multiple viable paths — the same mechanism that causes real Physarum to grow its Tokyo subway structure (Tero et al. 2010).

**Hyperparameters used:**

| Parameter | Value | Meaning |
|-----------|-------|---------|
| `n_iter`  | 8     | PDE reinforcement steps |
| `γ`       | 1.8   | Nonlinearity exponent |
| `μ`       | 0.15  | Conductivity decay rate |
| `k_seeds` | 5     | Number of source/sink nodes |

The system is solved with one combined source/sink per iteration (one source node, K−1 sinks) rather than all C(K,2) pairwise solves, which reduces cost from O(K²·N) to O(K·N) per iteration.

**Implementation:** `src/slime.py:slime_mold_tero_pde`  
**Reference:** A. Tero et al., "Rules for Biologically Inspired Adaptive Network Design," Science 327, 2010.

---

## 4. Dijkstra Fast Approximation

The PDE model takes ~30–45 minutes to precompute for all 60 000 CIFAR-10 images on 2 CPU workers. The Dijkstra approximation runs ~10× faster.

A 8-connected grid graph is built where edge weights are:

```
w_{ij} = step · (1/2)(c_i + c_j)
    c_i = 1 / (s_i + 0.15)   (saliency-derived cost)
  step  = 1.0 for 4-connected, 1.414 for diagonals
```

Shortest paths between all pairs of seed nodes are found using `scipy.sparse.csgraph.dijkstra` (a C implementation). Each pixel on a path gets its `slime` counter incremented. After all pairs are processed, the cost field is updated to favour established paths (positive feedback):

```
cost ← cost / (1 + 0.5 · (slime / max(slime)))
```

This loop runs for `reinforce_iters=2` passes. The final map blends the path accumulator with the raw saliency map:

```
out = 0.7 · blur(slime/max) + 0.3 · saliency
```

and is Gaussian-blurred with `σ=1.2` to smooth the skeletal paths.

**Hyperparameters used:**

| Parameter         | Value | Meaning |
|-------------------|-------|---------|
| `reinforce_iters` | 2     | Feedback passes |
| `thickness`       | 1.2   | Output blur σ |
| `k_seeds`         | 5     | Seed nodes |
| cost offset       | 0.15  | Avoids zero-cost paths in uniform regions |

**Implementation:** `src/slime.py:slime_mold_fast`

---

## 5. Channel Stacking

Each image produces one Dijkstra map and one PDE map, both in [0, 1], precomputed for the entire dataset. At training time, the selected channels are concatenated:

- **rgb** (baseline): standard 3-channel image
- **dijkstra**: 3 RGB + 1 Dijkstra = 4 channels
- **pde**: 3 RGB + 1 PDE = 4 channels
- **both**: 3 RGB + 1 Dijkstra + 1 PDE = 5 channels

Slime channels are normalised to [−1, 1] via `(s − 0.5) × 2.0` to match the RGB normalisation scale. The ResNet's first convolution is initialised with `in_channels` matching the mode; all other layers are identical across conditions.

---

## 6. Model and Training

**Model:** ResNet-20 style (He et al. 2016) with width sequence 16→32→64, 3 blocks per stage, global average pooling, 10-class linear head. Accepts variable input channel count via a configurable first conv.

**Training:** SGD, momentum 0.9, weight decay 5×10⁻⁴, initial LR 0.2 with cosine annealing over 30 epochs, batch size 512. Data augmentation: random horizontal flip, random 32×32 crop with 4-pixel reflect padding.

**Reference:** K. He et al., "Deep Residual Learning for Image Recognition," CVPR 2016.
