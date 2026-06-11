import numpy as np
import torch
from torch.utils.data import Dataset
import torchvision.transforms as transforms
import torch.nn.functional as F

CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)

CHANNELS = {'rgb': 3, 'dijkstra': 4, 'pde': 4, 'both': 5}


class CIFAR10MultiSlime(Dataset):
    """CIFAR-10 dataset supporting multiple slime channel modes.

    Modes:
        'rgb'      — standard 3-channel input (baseline)
        'dijkstra' — RGB + Dijkstra slime channel (4 channels)
        'pde'      — RGB + Tero PDE slime channel (4 channels)
        'both'     — RGB + Dijkstra + PDE (5 channels)
    """

    def __init__(self, base_dataset, slime_dijk=None, slime_pde=None,
                 mode='rgb', train=True):
        self.base = base_dataset
        self.slime_dijk = slime_dijk
        self.slime_pde = slime_pde
        self.mode = mode
        self.train = train
        self.normalize = transforms.Normalize(CIFAR_MEAN, CIFAR_STD)

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        img, label = self.base[idx]
        img = self.normalize(img)

        extra_channels = []
        if self.mode in ('dijkstra', 'both'):
            s = (self.slime_dijk[idx].unsqueeze(0) - 0.5) * 2.0
            extra_channels.append(s)
        if self.mode in ('pde', 'both'):
            s = (self.slime_pde[idx].unsqueeze(0) - 0.5) * 2.0
            extra_channels.append(s)

        if extra_channels:
            img = torch.cat([img] + extra_channels, dim=0)

        if self.train:
            if np.random.rand() < 0.5:
                img = torch.flip(img, dims=[2])
            img = F.pad(img.unsqueeze(0), (4, 4, 4, 4), mode='reflect').squeeze(0)
            top = np.random.randint(0, 9)
            left = np.random.randint(0, 9)
            img = img[:, top:top + 32, left:left + 32]

        return img, label
