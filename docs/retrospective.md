# Retrospective: What I Expected, What Happened, and Why

## What I Expected

The central hypothesis was that a slime-mold-inspired connectivity map between salient points in an image would encode relational structure that a CNN's local convolutions cannot easily learn from RGB alone. The Physarum polycephalum organism is remarkable: given nutrient sources at fixed locations, it grows a near-optimal transport network between them in hours, without any global plan (Tero et al. 2010; Nakagaki et al. 2000). Applied to images, the idea was that high-saliency regions act as "cities" and the slime map reveals how strongly those cities are connected — a kind of topological skeleton of the image's structure.

The concrete prediction was that the slime channel would provide 0.5–1% accuracy gain over the RGB baseline on CIFAR-10, driven by classes with strong spatial relationships between salient parts (e.g. animals with distinct head/body/legs). The per-class analysis would, I hoped, show consistent positive signal for structurally rich classes.

## What Happened

All four models converged to nearly identical test accuracy:

```
RGB baseline           best=0.8985  final=0.8985  Δ=+0.00%
RGB + Dijkstra slime   best=0.8995  final=0.8995  Δ=+0.10%
RGB + Tero PDE slime   best=0.8981  final=0.8981  Δ=-0.04%
RGB + Dijkstra + PDE   best=0.8997  final=0.8997  Δ=+0.12%
```

The largest delta is +0.12% (the "both" model). These are single-seed runs. Typical seed variance for CIFAR-10 with similar architectures is ±0.3–0.5%, so all three deltas are within noise. The per-class breakdown is equally uninformative: no class shows a consistent positive signal across both slime variants, and the signs are inconsistent (horse is +1.3% for Dijkstra but +0.1% for PDE; bird is 0.0% for Dijkstra but -1.0% for PDE).

The null result was clean. The slime channel does not help, at least not at this resolution and with this mechanism.

## Why It Probably Didn't Work

### (a) 32×32 is too small for topology to matter

At 32×32, there are typically 5 seed points spaced ~6–10 pixels apart. At that scale, the "network" that grows between them is essentially a straight-line skeleton — the Dijkstra paths have almost no non-trivial routing choices, and the PDE conductivities converge in a few iterations to the same near-direct paths. There is no meaningful topology to discover. The original Tero result is striking precisely because the Tokyo rail network is solving a hard routing problem over hundreds of kilometres with many competing paths — none of that structure is present in a 32×32 image.

This is probably the dominant reason. The mechanism is sound; the resolution is wrong. CUB-200-2011 (bird fine-grained classification at 224×224) or Tiny ImageNet (64×64) would give the slime meaningful geometric problems to solve.

### (b) The slime map is a deterministic function of RGB

The slime map is computed from spectral residual saliency, which is computed from grayscale, which is computed from RGB. There are no stochastic components. This means a sufficiently expressive CNN could, in principle, learn to compute an equivalent feature from the RGB channels without the slime channel being present at all. The question is whether the approximation it learns is as good as the explicit computation — but with a 250k-parameter ResNet-20 and 30 epochs on a well-understood dataset, the model has plenty of capacity to extract whatever signal the saliency map captures.

Providing the slime channel as explicit input is only strictly necessary if: (i) the network lacks capacity to compute it implicitly, or (ii) gradient-based learning on a flat saliency landscape is hard. Neither condition holds here.

### (c) Input-channel stacking is a weak mechanism

By adding the slime map as an extra input channel, we give the network the slime information but leave all the decisions to the first convolution layer. The slime channel never gates intermediate features, never modulates attention, and never directly influences which spatial regions get processed. A softly-learned 7×7 receptive field in the first conv will blend the slime signal with local RGB texture in a fixed linear combination — that is a very weak form of integration. The mechanism should instead be multiplicative: use the slime map to gate feature responses at some intermediate layer, so the network's processing of RGB features is actively routed by the slime topology. This is the attention interpretation.

## What Would Change in a Future Attempt

**Higher resolution input.** CUB-200-2011 is the obvious candidate: 200 fine-grained bird categories, 224×224 images, and categories where the spatial relationship between parts (beak, wing, tail) is taxonomically meaningful. At 224×224, the slime network would have to solve a real routing problem between ~5–10 seeds spaced 20–50 pixels apart.

**Slime as attention, not as input channel.** Instead of stacking the slime map at the input, compute it offline (or with a differentiable approximation) and use it as a soft spatial attention mask on intermediate feature maps. Concretely: at each residual block, multiply feature maps element-wise by `(1 + α·slime_map_upsampled)`, where `α` is a learned scalar. This gates which spatial regions get amplified, and the slime topology directly influences which features are passed to the next layer.

**Ablations against simpler baselines.** The slime channel is expensive to compute (~40ms per image). Before claiming it adds value, it would need to beat: raw saliency map (no slime simulation at all), Gaussian blobs centred at seeds, minimum spanning tree of seeds, Voronoi tessellation of seeds. If the Dijkstra slime doesn't beat raw saliency, the simulation is doing nothing.

**Differentiable end-to-end seed selection.** The current pipeline uses spectral residual saliency to pick seeds as a hard pre-processing step. The seed locations could instead be produced by a small learned network (e.g. gradient-based saliency from the classifier itself, or a tiny learnable attention network), and the slime simulation could be approximated differentiably in PyTorch tensors so that the seed selection is jointly optimised with the classifier.

**Multi-seed runs.** Even the small positive deltas (+0.10%, +0.12%) cannot be attributed to signal versus noise without at least 5 seeds per condition. A proper test would require running each condition ~10 times with different random seeds and performing a paired t-test or bootstrap confidence interval on the accuracy delta.

## What I Learned Regardless

**Sparse linear systems for PDEs.** The Tero model reduces to a sparse Laplacian system at each timestep. Building this with `scipy.sparse.lil_matrix`, converting to CSR, and solving with `scipy.sparse.linalg.spsolve` is straightforward but requires care with boundary condition pinning to make the system non-singular. The node-pinning trick (setting one row of L to identity, b[pin]=0) is the standard approach.

**Parallelized precomputation as a design pattern.** Computing 60 000 slime maps at ~40ms each takes ~40 minutes single-threaded. Using `multiprocessing.Pool.imap_unordered` with `chunksize=20` and workers=2 cuts this to ~10–15 minutes. The critical requirement is that worker functions are defined at module level so they can be pickled. Precomputing to `.pt` files and loading at training time is the right pattern for any augmentation that's too slow for on-the-fly computation.

**Ablation discipline.** The temptation when something doesn't work is to modify multiple things simultaneously ("maybe if I use a bigger model AND a different saliency method AND more seeds..."). The right response is to form a specific hypothesis about why it failed, change one thing, and test it. The retrospective analysis above identifies three specific failure modes; each warrants a separate ablation, not a joint change.
