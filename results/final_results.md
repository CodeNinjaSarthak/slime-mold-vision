# Final Results

Hardware: Tesla T4 (Google Colab)  
Seed: 42  
Epochs: 30  
Batch size: 512  
LR: 0.2 (cosine annealing)  
Architecture: ResNet-20 style (16→32→64 channels)

## Accuracy Summary

| Mode                  | Best test acc | Final test acc | Δ vs baseline |
|-----------------------|:-------------:|:--------------:|:-------------:|
| RGB baseline          |    0.8985     |     0.8985     |    +0.00%     |
| RGB + Dijkstra slime  |    0.8995     |     0.8995     |    +0.10%     |
| RGB + Tero PDE slime  |    0.8981     |     0.8981     |    -0.04%     |
| RGB + Dijkstra + PDE  |    0.8997     |     0.8997     |    +0.12%     |

All deltas are within typical single-seed noise for CIFAR-10 (~±0.3–0.5%).

## Per-Class Deltas vs RGB Baseline

| Class       | Dijkstra | PDE     | Both    |
|-------------|:--------:|:-------:|:-------:|
| airplane    |  +0.30%  | -0.60%  | -0.60%  |
| automobile  |  -0.20%  | -0.40%  | +0.00%  |
| bird        |  +0.00%  | -1.00%  | +1.90%  |
| cat         |  -0.20%  | +0.50%  | -0.80%  |
| deer        |  -0.60%  | -1.00%  | -0.80%  |
| dog         |  +0.80%  | -0.30%  | +1.00%  |
| frog        |  -0.80%  | +0.60%  | -0.50%  |
| horse       |  +1.30%  | +0.10%  | +0.60%  |
| ship        |  -0.10%  | -0.10%  | -0.80%  |
| truck       |  +0.50%  | +1.80%  | +1.20%  |

The per-class deltas are noisy and inconsistent across modes — no class shows
a coherent positive signal from the slime channel.

## Conclusion

The slime channel does not help at this resolution (32×32) with this mechanism
(input-channel stacking). See `docs/retrospective.md` for analysis.
