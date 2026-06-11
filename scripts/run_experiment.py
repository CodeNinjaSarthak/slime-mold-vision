"""End-to-end training script for the slime mold vision experiment.

Trains 4 model variants (rgb / dijkstra / pde / both) on CIFAR-10 and
saves results to results/.

Run from the repo root:

    python scripts/run_experiment.py
    python scripts/run_experiment.py --epochs 30 --batch-size 512
"""
import argparse
import os
import subprocess
import sys
import time
from datetime import timedelta

import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.dataset import CIFAR10MultiSlime, CHANNELS
from src.model import ResNetCIFAR
from src.train import per_class_accuracy, train_model

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
CLASSES = ('airplane', 'automobile', 'bird', 'cat', 'deer',
           'dog', 'frog', 'horse', 'ship', 'truck')
LABELS = {
    'rgb': 'RGB baseline',
    'dijkstra': 'RGB + Dijkstra slime',
    'pde': 'RGB + Tero PDE slime',
    'both': 'RGB + Dijkstra + PDE',
}


def load_slime_cache(cache_dir):
    """Load precomputed slime tensors; run precompute script if missing."""
    paths = {
        'train_dijk': os.path.join(cache_dir, 'train_slime.pt'),
        'test_dijk': os.path.join(cache_dir, 'test_slime.pt'),
        'train_pde': os.path.join(cache_dir, 'train_slime_pde.pt'),
        'test_pde': os.path.join(cache_dir, 'test_slime_pde.pt'),
    }

    missing = [k for k, p in paths.items() if not os.path.exists(p)]
    if missing:
        print(f'Cache files missing ({missing}). Running precompute_slime.py...')
        subprocess.run(
            [sys.executable, 'scripts/precompute_slime.py',
             '--cache-dir', cache_dir],
            check=True,
        )

    return {k: torch.load(p) for k, p in paths.items()}


def make_loaders(mode, base_train, base_test, cache, batch_size):
    train_ds = CIFAR10MultiSlime(
        base_train,
        slime_dijk=cache['train_dijk'],
        slime_pde=cache['train_pde'],
        mode=mode,
        train=True,
    )
    test_ds = CIFAR10MultiSlime(
        base_test,
        slime_dijk=cache['test_dijk'],
        slime_pde=cache['test_pde'],
        mode=mode,
        train=False,
    )
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=2, pin_memory=True,
        persistent_workers=True, prefetch_factor=4,
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        num_workers=2, pin_memory=True, persistent_workers=True,
    )
    return train_loader, test_loader


def save_training_curves(histories, results_dir):
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    for mode in ['rgb', 'dijkstra', 'pde', 'both']:
        axes[0].plot(histories[mode]['test_acc'], label=LABELS[mode], linewidth=2)
        axes[1].plot(histories[mode]['test_loss'], label=LABELS[mode], linewidth=2)

    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Test accuracy')
    axes[0].set_title('Test accuracy comparison')
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Test loss')
    axes[1].set_title('Test loss comparison')
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    path = os.path.join(results_dir, 'test_accuracy.png')
    plt.savefig(path, dpi=120)
    plt.close()
    print(f'Saved: {path}')


def save_per_class_chart(per_class, results_dir):
    x = np.arange(10)
    width = 0.2
    fig, ax = plt.subplots(figsize=(14, 5))
    for i, mode in enumerate(['rgb', 'dijkstra', 'pde', 'both']):
        ax.bar(x + (i - 1.5) * width, per_class[mode], width, label=LABELS[mode])
    ax.set_xticks(x)
    ax.set_xticklabels(CLASSES, rotation=20)
    ax.set_ylabel('Test accuracy')
    ax.set_title('Per-class accuracy by model')
    ax.legend()
    ax.grid(alpha=0.3, axis='y')
    plt.tight_layout()
    path = os.path.join(results_dir, 'per_class_accuracy.png')
    plt.savefig(path, dpi=120)
    plt.close()
    print(f'Saved: {path}')


def main():
    parser = argparse.ArgumentParser(description='Run slime mold vision experiment')
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch-size', type=int, default=512)
    parser.add_argument('--lr', type=float, default=0.2)
    parser.add_argument('--cache-dir', default='./slime_cache')
    parser.add_argument('--data-dir', default='./data')
    parser.add_argument('--results-dir', default='./results')
    args = parser.parse_args()

    os.makedirs(args.results_dir, exist_ok=True)

    print(f'Device: {DEVICE}')
    if torch.cuda.is_available():
        print(f'GPU: {torch.cuda.get_device_name(0)}')

    torch.manual_seed(42)
    np.random.seed(42)

    transform = transforms.Compose([transforms.ToTensor()])
    base_train = torchvision.datasets.CIFAR10(root=args.data_dir, train=True, download=True, transform=transform)
    base_test = torchvision.datasets.CIFAR10(root=args.data_dir, train=False, download=True, transform=transform)

    cache = load_slime_cache(args.cache_dir)

    log_path = os.path.join(args.results_dir, 'training_log.txt')
    log_file = open(log_path, 'w')

    def log(msg):
        print(msg)
        log_file.write(msg + '\n')
        log_file.flush()

    histories = {}
    models = {}
    model_times = {}
    overall_start = time.time()

    for i, mode in enumerate(['rgb', 'dijkstra', 'pde', 'both']):
        log(f'\n{"=" * 70}')
        log(f'[{i + 1}/4] Training: {mode}  ({CHANNELS[mode]} channels)')
        if model_times:
            avg_t = np.mean(list(model_times.values()))
            remaining = len(['rgb', 'dijkstra', 'pde', 'both']) - i
            log(f'    Elapsed: {timedelta(seconds=int(time.time() - overall_start))}  |  '
                f'Estimated remaining: {timedelta(seconds=int(avg_t * remaining))}')
        log(f'{"=" * 70}')

        t0 = time.time()
        train_loader, test_loader = make_loaders(mode, base_train, base_test, cache, args.batch_size)
        model = ResNetCIFAR(in_channels=CHANNELS[mode])

        import sys as _sys
        original_stdout = _sys.stdout

        class Tee:
            def write(self, s):
                original_stdout.write(s)
                log_file.write(s)
                log_file.flush()
            def flush(self):
                original_stdout.flush()
                log_file.flush()

        _sys.stdout = Tee()
        history = train_model(model, train_loader, test_loader,
                              epochs=args.epochs, lr=args.lr, device=DEVICE)
        _sys.stdout = original_stdout

        histories[mode] = history
        models[mode] = model
        model_times[mode] = time.time() - t0

    total_time = time.time() - overall_start
    log(f'\n{"=" * 70}')
    log(f'ALL TRAINING DONE in {timedelta(seconds=int(total_time))}')
    log(f'{"=" * 70}')
    for mode, t in model_times.items():
        log(f'  {mode:10s}: {timedelta(seconds=int(t))}')

    log('\n=== Final Results ===')
    best_rgb = max(histories['rgb']['test_acc'])
    for mode in ['rgb', 'dijkstra', 'pde', 'both']:
        best = max(histories[mode]['test_acc'])
        final = histories[mode]['test_acc'][-1]
        delta = (best - best_rgb) * 100
        log(f'{LABELS[mode]:30s} | best: {best:.4f} | final: {final:.4f} | Δ: {delta:+.2f}%')

    log_file.close()

    save_training_curves(histories, args.results_dir)

    per_class = {}
    for mode in ['rgb', 'dijkstra', 'pde', 'both']:
        _, test_loader = make_loaders(mode, base_train, base_test, cache, args.batch_size)
        per_class[mode] = per_class_accuracy(models[mode], test_loader, device=DEVICE)

    save_per_class_chart(per_class, args.results_dir)

    print(f'\nLog saved to {log_path}')


if __name__ == '__main__':
    main()
