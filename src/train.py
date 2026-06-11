import time
from datetime import timedelta

import numpy as np
import torch
import torch.nn as nn


def train_model(model, train_loader, test_loader, epochs=30, lr=0.1, device=None):
    """Train a model with SGD + cosine annealing; return per-epoch history.

    Args:
        model: nn.Module
        train_loader, test_loader: DataLoader instances
        epochs: number of training epochs
        lr: initial learning rate
        device: torch.device (defaults to CUDA if available)
    Returns:
        dict with keys: train_acc, test_acc, train_loss, test_loss, epoch_time
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = model.to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()

    history = {
        'train_acc': [],
        'test_acc': [],
        'train_loss': [],
        'test_loss': [],
        'epoch_time': [],
    }

    model_start = time.time()

    for epoch in range(epochs):
        epoch_start = time.time()

        model.train()
        correct, total, loss_sum = 0, 0, 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * x.size(0)
            correct += (out.argmax(1) == y).sum().item()
            total += x.size(0)
        train_acc = correct / total
        train_loss = loss_sum / total

        model.eval()
        correct, total, loss_sum = 0, 0, 0.0
        with torch.no_grad():
            for x, y in test_loader:
                x, y = x.to(device), y.to(device)
                out = model(x)
                loss = criterion(out, y)
                loss_sum += loss.item() * x.size(0)
                correct += (out.argmax(1) == y).sum().item()
                total += x.size(0)
        test_acc = correct / total
        test_loss = loss_sum / total

        epoch_time = time.time() - epoch_start
        history['train_acc'].append(train_acc)
        history['test_acc'].append(test_acc)
        history['train_loss'].append(train_loss)
        history['test_loss'].append(test_loss)
        history['epoch_time'].append(epoch_time)

        avg_epoch_time = np.mean(history['epoch_time'][-3:])
        remaining_epochs = epochs - (epoch + 1)
        eta_str = str(timedelta(seconds=int(avg_epoch_time * remaining_epochs)))

        scheduler.step()
        print(
            f'Epoch {epoch + 1:2d}/{epochs} | '
            f'train_loss={train_loss:.4f} train_acc={train_acc:.4f} | '
            f'test_loss={test_loss:.4f} test_acc={test_acc:.4f} | '
            f'time={epoch_time:.1f}s | ETA={eta_str}'
        )

    total_model_time = time.time() - model_start
    print(f'  → Model finished in {timedelta(seconds=int(total_model_time))}')
    return history


def per_class_accuracy(model, loader, num_classes=10, device=None):
    """Compute per-class test accuracy.

    Returns:
        np.ndarray of shape (num_classes,), accuracy per class in [0, 1]
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model.eval()
    correct = np.zeros(num_classes)
    total = np.zeros(num_classes)
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            preds = model(x).argmax(1)
            for c in range(num_classes):
                mask = (y == c)
                correct[c] += ((preds == y) & mask).sum().item()
                total[c] += mask.sum().item()
    return correct / (total + 1e-8)
