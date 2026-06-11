"""Precompute Dijkstra and Tero PDE slime maps for all CIFAR-10 images.

Saves results to ./slime_cache/{train,test}_slime{,_pde}.pt.
Run from the repo root:

    python scripts/precompute_slime.py
    python scripts/precompute_slime.py --workers 4 --pde-iters 6
"""
import argparse
import os
import sys
from multiprocessing import Pool

import numpy as np
import torch
import torchvision
import torchvision.transforms as transforms
from tqdm.auto import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.slime import _compute_dijk_one, _compute_pde_one


def precompute_parallel(dataset, save_path, worker_fn, desc, n_workers=2):
    """Compute slime maps in parallel and save to disk.

    Skips computation if save_path already exists.
    """
    if os.path.exists(save_path):
        print(f'  Already cached: {save_path}')
        return torch.load(save_path)

    args_list = [
        (i, dataset[i][0].permute(1, 2, 0).numpy())
        for i in range(len(dataset))
    ]

    H, W = args_list[0][1].shape[:2]
    slime_maps = np.zeros((len(dataset), H, W), dtype=np.float32)

    with Pool(n_workers) as pool:
        for i, slime in tqdm(
            pool.imap_unordered(worker_fn, args_list, chunksize=20),
            total=len(args_list),
            desc=desc,
        ):
            slime_maps[i] = slime

    slime_tensor = torch.from_numpy(slime_maps)
    torch.save(slime_tensor, save_path)
    print(f'  Saved: {save_path}  ({slime_tensor.shape})')
    return slime_tensor


def main():
    parser = argparse.ArgumentParser(description='Precompute slime maps for CIFAR-10')
    parser.add_argument('--workers', type=int, default=2, help='multiprocessing workers')
    parser.add_argument('--cache-dir', default='./slime_cache', help='output directory')
    parser.add_argument('--data-dir', default='./data', help='CIFAR-10 data directory')
    parser.add_argument('--pde-iters', type=int, default=6, help='PDE iteration count')
    args = parser.parse_args()

    os.makedirs(args.cache_dir, exist_ok=True)

    transform = transforms.Compose([transforms.ToTensor()])
    trainset = torchvision.datasets.CIFAR10(root=args.data_dir, train=True, download=True, transform=transform)
    testset = torchvision.datasets.CIFAR10(root=args.data_dir, train=False, download=True, transform=transform)

    print('=== Dijkstra slime maps ===')
    precompute_parallel(
        trainset,
        os.path.join(args.cache_dir, 'train_slime.pt'),
        _compute_dijk_one,
        'Train Dijkstra',
        n_workers=args.workers,
    )
    precompute_parallel(
        testset,
        os.path.join(args.cache_dir, 'test_slime.pt'),
        _compute_dijk_one,
        'Test Dijkstra',
        n_workers=args.workers,
    )

    print('\n=== Tero PDE slime maps ===')
    precompute_parallel(
        trainset,
        os.path.join(args.cache_dir, 'train_slime_pde.pt'),
        _compute_pde_one,
        'Train PDE',
        n_workers=args.workers,
    )
    precompute_parallel(
        testset,
        os.path.join(args.cache_dir, 'test_slime_pde.pt'),
        _compute_pde_one,
        'Test PDE',
        n_workers=args.workers,
    )

    print('\nDone.')


if __name__ == '__main__':
    import multiprocessing
    multiprocessing.set_start_method('fork')
    main()
