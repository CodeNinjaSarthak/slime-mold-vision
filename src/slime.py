import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.sparse import csr_matrix, lil_matrix
from scipy.sparse.csgraph import dijkstra as csgraph_dijkstra
from scipy.sparse.linalg import spsolve

from src.saliency import spectral_residual_saliency, find_top_k_peaks


def _build_grid_graph_vectorized(cost):
    """Build 8-connected sparse graph for a 2D grid. Fully vectorized."""
    H, W = cost.shape
    Y, X = np.mgrid[0:H, 0:W]

    rows_list, cols_list, weights_list = [], [], []
    for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]:
        y_valid = (Y + dy >= 0) & (Y + dy < H)
        x_valid = (X + dx >= 0) & (X + dx < W)
        valid = y_valid & x_valid

        ys, xs = Y[valid], X[valid]
        nys, nxs = ys + dy, xs + dx
        src = ys * W + xs
        tgt = nys * W + nxs

        step = 1.414 if (dy != 0 and dx != 0) else 1.0
        w = step * 0.5 * (cost[ys, xs] + cost[nys, nxs])

        rows_list.append(src)
        cols_list.append(tgt)
        weights_list.append(w)

    rows = np.concatenate(rows_list)
    cols = np.concatenate(cols_list)
    weights = np.concatenate(weights_list)
    return csr_matrix((weights, (rows, cols)), shape=(H * W, H * W))


def slime_mold_fast(food_map, seeds, reinforce_iters=2, thickness=1.2):
    """Slime network via saliency-weighted shortest paths (Dijkstra approximation).

    Uses scipy.sparse.csgraph.dijkstra (C-implemented) — ~50-100x faster
    than pure-Python heapq. Reinforcement iterations progressively lower
    the cost along established paths, mimicking positive feedback.

    Args:
        food_map: (H, W) float array, saliency/food distribution
        seeds: list of (row, col) coordinates
        reinforce_iters: number of reinforcement passes
        thickness: Gaussian blur sigma for the output network
    Returns:
        (H, W) float array in [0, 1]
    """
    H, W = food_map.shape
    seeds = [tuple(int(c) for c in s) for s in seeds]
    if len(seeds) < 2:
        seeds = seeds + [(H // 2, W // 2)]
    seed_indices = [s[0] * W + s[1] for s in seeds]

    cost = 1.0 / (food_map + 0.15)
    slime = np.zeros((H, W), dtype=np.float32)

    for it in range(reinforce_iters):
        graph = _build_grid_graph_vectorized(cost)
        for i, src in enumerate(seed_indices):
            distances, predecessors = csgraph_dijkstra(graph, indices=src, return_predecessors=True)
            for j, tgt in enumerate(seed_indices):
                if i >= j:
                    continue
                if predecessors[tgt] < 0:
                    continue
                path = [tgt]
                while path[-1] != src and predecessors[path[-1]] >= 0:
                    path.append(predecessors[path[-1]])
                for p in path:
                    slime[p // W, p % W] += 1.0

        if it < reinforce_iters - 1:
            cost = cost / (1.0 + 0.5 * (slime / (slime.max() + 1e-8)))

    slime = gaussian_filter(slime, sigma=thickness)
    slime = 0.7 * slime / (slime.max() + 1e-8) + 0.3 * food_map
    slime = (slime - slime.min()) / (slime.max() - slime.min() + 1e-8)
    return slime


def slime_mold_tero_pde(food_map, seeds, n_iter=8, gamma=1.8, mu=0.15):
    """Faithful Tero et al. 2010 PDE-based slime mold simulation.

    Solves the pressure Laplacian via Kirchhoff's law; updates conductivity
    with f(Q) = Q^gamma / (1 + Q^gamma). gamma > 1 produces redundant
    networks, as observed in real Physarum and the Tokyo subway result.

    Uses a single combined source/sink solve per iteration (one source,
    K-1 sinks splitting flow equally) instead of all C(K,2) pair solves.

    Args:
        food_map: (H, W) float array
        seeds: list of (row, col) coordinates
        n_iter: number of PDE reinforcement steps
        gamma: nonlinearity exponent; gamma > 1 = redundant networks
        mu: conductivity decay rate
    Returns:
        (H, W) float array in [0, 1]
    """
    H, W = food_map.shape
    N = H * W

    def idx(y, x):
        return y * W + x

    D = (0.5 + 0.5 * food_map).astype(np.float64)
    seeds = [tuple(int(c) for c in s) for s in seeds]
    if len(seeds) < 2:
        seeds = seeds + [(H // 2, W // 2)]

    edges = []
    for y in range(H):
        for x in range(W):
            if y < H - 1:
                edges.append((idx(y, x), idx(y + 1, x)))
            if x < W - 1:
                edges.append((idx(y, x), idx(y, x + 1)))
    edges = np.array(edges)
    e_i = edges[:, 0]
    e_j = edges[:, 1]

    src_i = idx(*seeds[0])
    sink_indices = [idx(*s) for s in seeds[1:]]
    sink_share = 1.0 / len(sink_indices)

    rows_t = np.concatenate([e_i, e_j, e_i, e_j])
    cols_t = np.concatenate([e_i, e_j, e_j, e_i])

    for iteration in range(n_iter):
        D_flat = D.flatten()
        edge_D = 0.5 * (D_flat[e_i] + D_flat[e_j])

        vals = np.concatenate([edge_D, edge_D, -edge_D, -edge_D])
        L = csr_matrix((vals, (rows_t, cols_t)), shape=(N, N)).tolil()

        b = np.zeros(N)
        b[src_i] = 1.0
        for si in sink_indices:
            b[si] = -sink_share

        pin = sink_indices[0]
        L[pin, :] = 0
        L[pin, pin] = 1
        b[pin] = 0

        try:
            p = spsolve(L.tocsr(), b)
        except Exception:
            break

        q = edge_D * np.abs(p[e_i] - p[e_j])
        f_q = (q ** gamma) / (1 + q ** gamma + 1e-8)

        node_update = np.zeros(N)
        np.add.at(node_update, e_i, f_q)
        np.add.at(node_update, e_j, f_q)
        node_update /= 4.0

        D_flat = D_flat + 0.5 * node_update - mu * D_flat
        D_flat = np.clip(D_flat, 0.01, 10.0)
        D = D_flat.reshape(H, W)

    lo, hi = np.percentile(D, 2), np.percentile(D, 98)
    D = np.clip((D - lo) / (hi - lo + 1e-8), 0, 1)
    return D


def compute_slime_channel(img_np, k_seeds=5):
    """Dijkstra pipeline: image → saliency → seeds → slime map.

    Returns:
        slime: (H, W) float array
        sal: (H, W) saliency map
        seeds: (k, 2) seed coordinates
    """
    sal = spectral_residual_saliency(img_np)
    seeds = find_top_k_peaks(sal, k=k_seeds, min_distance=4)
    slime = slime_mold_fast(sal, seeds, reinforce_iters=2)
    return slime, sal, seeds


def compute_slime_channel_pde(img_np, k_seeds=5, n_iter=8):
    """Tero PDE pipeline: image → saliency → seeds → slime map.

    Returns:
        slime: (H, W) float array
        sal: (H, W) saliency map
        seeds: (k, 2) seed coordinates
    """
    sal = spectral_residual_saliency(img_np)
    seeds = find_top_k_peaks(sal, k=k_seeds, min_distance=4)
    slime = slime_mold_tero_pde(sal, seeds, n_iter=n_iter)
    return slime, sal, seeds


# Module-level worker functions required for multiprocessing (must be picklable)
def _compute_dijk_one(args):
    i, img_np = args
    slime, _, _ = compute_slime_channel(img_np, k_seeds=5)
    return i, slime.astype(np.float32)


def _compute_pde_one(args):
    i, img_np = args
    slime, _, _ = compute_slime_channel_pde(img_np, k_seeds=5, n_iter=6)
    return i, slime.astype(np.float32)
