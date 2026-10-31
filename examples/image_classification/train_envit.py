"""
EnViT Training Script
"""

import argparse
import logging
import os
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from envit import EnViT

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

DATASET_CONFIGS = {
    "cifar100": {
        "class": datasets.CIFAR100,
        "num_classes": 100,
        "mean": (0.5071, 0.4865, 0.4409),
        "std": (0.2673, 0.2564, 0.2762),
    },
    "cifar10": {
        "class": datasets.CIFAR10,
        "num_classes": 10,
        "mean": (0.4914, 0.4822, 0.4465),
        "std": (0.2023, 0.1994, 0.2010),
    },
}


def get_dataloaders(dataset_name: str, data_root: str, batch_size: int, img_size: int = 224):
    cfg = DATASET_CONFIGS[dataset_name]
    mean, std = cfg["mean"], cfg["std"]

    train_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandAugment(num_ops=2, magnitude=9),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    val_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    DatasetClass = cfg["class"]
    train_ds = DatasetClass(data_root, train=True, download=True, transform=train_transform)
    val_ds = DatasetClass(data_root, train=False, download=True, transform=val_transform)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=4, pin_memory=True)

    return train_loader, val_loader, cfg["num_classes"]


# ---------------------------------------------------------------------------
# Training / Evaluation
# ---------------------------------------------------------------------------

def train_one_epoch(model, loader, optimizer, device, epoch):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for step, (images, labels) in enumerate(loader):
        images, labels = images.to(device), labels.to(device)

        loss, exit_logits, exit_masks = model(images, labels)

        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item()

        # Accuracy from the last exit (full model)
        last_logits = exit_logits[-1]
        last_mask = exit_masks[-1]
        last_labels = labels[last_mask]
        if last_logits.numel() > 0:
            preds = last_logits.argmax(dim=-1)
            correct += (preds == last_labels).sum().item()
            total += last_labels.size(0)

        if step % 50 == 0:
            acc = correct / max(total, 1) * 100
            log.info(f"  Epoch {epoch} step {step}/{len(loader)}  loss={loss.item():.4f}  acc={acc:.2f}%")

    return total_loss / len(loader)


@torch.no_grad()
def evaluate(model, loader, device, threshold=0.5):
    model.eval()
    correct = 0
    total = 0
    exit_counts = {}

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits, exit_idx = model(images, threshold=threshold)

        preds = logits.argmax(dim=-1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

        for idx in exit_idx.tolist():
            exit_counts[idx] = exit_counts.get(idx, 0) + 1

    acc = correct / total * 100
    return acc, exit_counts


def compute_speedup(exit_counts, exit_layers, total_layers):
    """
    Speed-up = N * C_L / sum(n_i * C_i)
    where C_i = cost up to exit i (proportional to layer index).
    """
    total_samples = sum(exit_counts.values())
    if total_samples == 0:
        return 1.0

    full_cost = total_layers  # C_L proportional to total layers
    weighted_cost = 0
    for exit_idx, count in exit_counts.items():
        layer = exit_layers[exit_idx] + 1  # 1-indexed depth
        weighted_cost += count * layer

    speedup = (total_samples * full_cost) / max(weighted_cost, 1)
    return speedup


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Train EnViT")
    p.add_argument("--dataset", default="cifar100", choices=list(DATASET_CONFIGS.keys()))
    p.add_argument("--data_root", default="./data")
    p.add_argument("--model_name", default="vit_base_patch16_224",
                   help="timm model name")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--p_max", type=float, default=0.3,
                   help="Maximum structured dropout probability for last segment")
    p.add_argument("--alpha", type=float, default=0.5,
                   help="Distillation loss weight")
    p.add_argument("--temperature", type=float, default=4.0,
                   help="KD temperature")
    p.add_argument("--exit_every", type=int, default=2,
                   help="Place exits every N layers")
    p.add_argument("--threshold", type=float, default=0.6,
                   help="Inference exit confidence threshold")
    p.add_argument("--save_dir", default="./checkpoints")
    p.add_argument("--device", default="cuda:1" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device)
    os.makedirs(args.save_dir, exist_ok=True)

    log.info(f"Loading dataset: {args.dataset}")
    train_loader, val_loader, num_classes = get_dataloaders(
        args.dataset, args.data_root, args.batch_size
    )

    log.info(f"Building EnViT from {args.model_name}")
    model = EnViT(
        timm_model_name=args.model_name,
        pretrained=True,
        num_classes=num_classes,
        exit_every_n_layers=args.exit_every,
        p_max=args.p_max,
        alpha=args.alpha,
        temperature=args.temperature,
        exit_threshold=args.threshold,
    ).to(device)

    log.info(f"Exit layers (0-indexed): {model.exit_layers}")
    log.info(f"Number of exits M={model.M}")
    log.info(f"Layer dropout probs: {[f'{p:.3f}' for p in model.layer_dropout_probs]}")

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log.info(f"Trainable parameters: {n_params/1e6:.1f}M")

    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_acc = 0.0
    for epoch in range(1, args.epochs + 1):
        log.info(f"\n=== Epoch {epoch}/{args.epochs} ===")
        train_loss = train_one_epoch(model, train_loader, optimizer, device, epoch)
        scheduler.step()

        acc, exit_counts = evaluate(model, val_loader, device, threshold=args.threshold)
        speedup = compute_speedup(exit_counts, model.exit_layers, model.num_layers)

        log.info(f"Val Acc: {acc:.2f}%  Speed-up: {speedup:.2f}x  Train Loss: {train_loss:.4f}")
        log.info(f"Exit distribution: { {f'exit_{k}': v for k,v in sorted(exit_counts.items())} }")

        ckpt_path = os.path.join(args.save_dir, f"envit_best_{epoch}.pt")
        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "acc": acc,
            "speedup": speedup,
            "args": vars(args),
        }, ckpt_path)
        log.info(f"Saved best model → {ckpt_path}")

    log.info(f"\nBest Val Accuracy: {best_acc:.2f}%")


if __name__ == "__main__":
    main()