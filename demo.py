"""Train a baseline LeNet5, break it with FGSM, then adversarially train one and
watch the robustness gap close.

    python demo.py
"""
from __future__ import annotations

import torch

from robust import (LeNet5, evaluate_accuracy, evaluate_adversarial_accuracy,
                    train_adversarial)
from mnist import get_mnist_loaders, train_baseline

EPS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
BASELINE_EPOCHS = 5
ADV_EPOCHS = 12


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(1337)
    train_loader, test_loader = get_mnist_loaders()

    print("Training baseline (clean data only)...")
    baseline = train_baseline(LeNet5(), train_loader, device, epochs=BASELINE_EPOCHS)
    print("Adversarial training...")
    robust = train_adversarial(LeNet5(), train_loader, test_loader, device, epochs=ADV_EPOCHS)

    report(baseline, robust, test_loader, device)
    save_plot(baseline, robust, test_loader, device)


def report(baseline, robust, loader, device) -> None:
    print(f"\nClean accuracy: baseline {evaluate_accuracy(baseline, loader, device):.1f}%, "
          f"adv-trained {evaluate_accuracy(robust, loader, device):.1f}%")
    print("\nAccuracy under FGSM attack (higher = more robust):")
    print(f"{'epsilon':>8} | {'baseline':>9} | {'adv-trained':>11}")
    print("-" * 34)
    for eps in EPS:
        b = evaluate_adversarial_accuracy(baseline, loader, device, eps, num_batches=20)
        r = evaluate_adversarial_accuracy(robust, loader, device, eps, num_batches=20)
        print(f"{eps:>8.1f} | {b:>8.1f}% | {r:>10.1f}%")


def save_plot(baseline, robust, loader, device, path="robustness.png") -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    b = [evaluate_adversarial_accuracy(baseline, loader, device, e, num_batches=20) for e in EPS]
    r = [evaluate_adversarial_accuracy(robust, loader, device, e, num_batches=20) for e in EPS]
    plt.figure(figsize=(6, 4))
    plt.plot(EPS, b, "o-", label="baseline")
    plt.plot(EPS, r, "s-", label="adversarially trained")
    plt.xlabel("FGSM epsilon"), plt.ylabel("accuracy under attack (%)")
    plt.title("Adversarial training robustness"), plt.legend(), plt.grid(alpha=.3)
    plt.tight_layout(), plt.savefig(path, dpi=120)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
