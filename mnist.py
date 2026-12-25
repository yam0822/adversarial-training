"""MNIST loaders and a baseline (clean-only) training loop.

Boilerplate so robust.py has something to train and attack. The defense itself
is in robust.py.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from robust import MNIST_MEAN, MNIST_STD


def get_mnist_loaders(batch_size: int = 128, data_dir: str = "data", subset: int | None = None):
    tf = transforms.Compose([transforms.ToTensor(),
                             transforms.Normalize((MNIST_MEAN,), (MNIST_STD,))])
    train_set = datasets.MNIST(data_dir, train=True, download=True, transform=tf)
    test_set = datasets.MNIST(data_dir, train=False, download=True, transform=tf)
    if subset is not None:
        train_set = torch.utils.data.Subset(train_set, range(subset))
    return (DataLoader(train_set, batch_size, shuffle=True),
            DataLoader(test_set, batch_size))


def train_baseline(model, loader, device, epochs: int = 5, lr: float = 1e-3):
    model.to(device).train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(epochs):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            F.cross_entropy(model(x), y).backward()
            opt.step()
    return model
