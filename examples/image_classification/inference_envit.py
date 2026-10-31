"""
EnViT Inference — Threshold Sweep
Supports plain EnViT, PrunedEnViT, and JointEnViT checkpoints.

Usage
-----
# JointEnViT checkpoint (Task 2)
python inference.py --model joint \
    --checkpoint checkpoints/combined_best_layers9.pt \
    --arch vit_base_patch16_224

# PrunedEnViT checkpoint (Task 1)
python inference.py --model pruned \
    --checkpoint checkpoints/task1_best.pt \
    --pruning_ckpt checkpoints/phase2_best_layers_9.pt \
    --arch vit_large_patch16_224

# Plain EnViT checkpoint
python inference.py --model envit \
    --checkpoint checkpoints/envit_best.pt
"""

import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

sys.path.insert(0, str(Path(__file__).parent))
from joint_envit  import JointEnViT, AlphaGatedBlock
from pruned_envit import PrunedEnViT
from envit        import EnViT


# ── data ─────────────────────────────────────────────────────────────────────

def get_val_loader(data_root, batch_size):
    mean = (0.485, 0.456, 0.406)
    std  = (0.229, 0.224, 0.225)
    tf   = transforms.Compose([
        transforms.Resize(224),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    ds = datasets.CIFAR100(data_root, train=False, download=True, transform=tf)
    return DataLoader(ds, batch_size=batch_size, shuffle=False,
                      num_workers=4, pin_memory=True)


# ── speedup ──────────────────────────────────────────────────────────────────

def compute_speedup(exit_counts, exit_layers, active_idxs, total_layers):
    """
    Speedup relative to the original uncompressed model (total_layers = baseline).
    Cost at each exit = number of active layers executed up to that exit.
    """
    n = sum(exit_counts.values())
    if n == 0:
        return 1.0
    active_set = sorted(active_idxs)

    def executed_up_to(layer_idx):
        return sum(1 for a in active_set if a <= layer_idx)

    weighted_cost = sum(
        count * executed_up_to(exit_layers[ei])
        for ei, count in exit_counts.items()
    )
    return (n * total_layers) / max(weighted_cost, 1)


# ── evaluation ───────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate_threshold(model, loader, device, threshold, active_idxs):
    model.eval()
    correct = total = 0
    exit_counts = {}

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits, exit_idx = model(images, threshold=threshold)
        correct += logits.argmax(dim=-1).eq(labels).sum().item()
        total   += labels.size(0)
        for i in exit_idx.tolist():
            exit_counts[i] = exit_counts.get(i, 0) + 1

    acc     = correct / total * 100
    speedup = compute_speedup(
        exit_counts, model.exit_layers, active_idxs, model.num_layers
    )
    return acc, speedup, exit_counts


# ── model loaders ─────────────────────────────────────────────────────────────

def load_joint(ckpt_path, arch, device):
    ckpt  = torch.load(ckpt_path, map_location=device)
    saved = ckpt.get("args", {})

    # Step 1: build model with full topology (all layers active, all exits present)
    model = JointEnViT(
        timm_model_name = arch,
        pretrained      = False,
        num_classes     = 100,
        exit_every      = saved.get("exit_every", 2),
        init_alpha      = saved.get("init_alpha", 0.9),
        p_max           = saved.get("p_max", 0.3),
        alpha           = saved.get("alpha", 0.5),
        temperature     = saved.get("temperature", 4.0),
    ).to(device)

    # Step 2: replay drops BEFORE loading state dict so that _rebuild_exits
    # removes the same classifiers that were removed during training.
    # The saved model_state only contains weights for exits that survived.
    drop_history = ckpt.get("drop_history", [])
    dropped_idxs = {entry[1] for entry in drop_history}

    # Replay drops in the original order (sorted by step) so exit rebuilding
    # follows the exact same sequence as during training.
    for _, layer_idx, _ in sorted(drop_history, key=lambda e: e[0]):
        for blk in model.blocks:
            if isinstance(blk, AlphaGatedBlock) and blk.layer_idx == layer_idx:
                if blk.active:
                    blk.drop()
                    model._on_layer_dropped(layer_idx)  # rebuilds exits after each drop
                break

    # Step 3: now the model topology matches the checkpoint — load weights
    model.load_state_dict(ckpt["model_state"], strict=True)

    active_idxs = model._active_idxs()
    print(f"[JointEnViT] Active layers : {active_idxs}  ({len(active_idxs)}/{model.num_layers})")
    print(f"[JointEnViT] Dropped layers: {sorted(dropped_idxs)}")
    print(f"[JointEnViT] Exit layers   : {model.exit_layers}  (M={model.M})")
    return model, active_idxs


def load_pruned(ckpt_path, pruning_ckpt, arch, device, exit_every):
    model = PrunedEnViT.from_pruning_checkpoint(
        ckpt_path  = pruning_ckpt,
        arch       = arch,
        num_classes = 100,
        exit_every  = exit_every,
        freeze_backbone = False,
        device     = str(device),
    ).to(device)

    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state"], strict=True)

    active_idxs = model.active_idxs
    print(f"[PrunedEnViT] Active layers: {active_idxs}  ({len(active_idxs)}/{model.num_layers})")
    print(f"[PrunedEnViT] Exit layers  : {model.exit_layers}  (M={model.M})")
    return model, active_idxs


def load_envit(ckpt_path, arch, device, exit_every):
    ckpt  = torch.load(ckpt_path, map_location=device)
    saved = ckpt.get("args", {})

    model = EnViT(
        timm_model_name   = arch,
        pretrained        = False,
        num_classes       = 100,
        exit_every_n_layers = exit_every,
        p_max             = saved.get("p_max", 0.3),
        alpha             = saved.get("alpha", 0.5),
        temperature       = saved.get("temperature", 4.0),
    ).to(device)

    model.load_state_dict(ckpt["model_state_dict"], strict=True)

    active_idxs = list(range(model.num_layers))
    print(f"[EnViT] Exit layers: {model.exit_layers}  (M={model.M})")
    return model, active_idxs


# ── sweep ─────────────────────────────────────────────────────────────────────

def run_sweep(model, val_loader, device, active_idxs, thresholds):
    print(f"\n{'Threshold':>10} | {'Accuracy':>10} | {'Speed-up':>10} | Exit distribution")
    print("-" * 90)

    results = []
    for t in thresholds:
        acc, speedup, exit_counts = evaluate_threshold(
            model, val_loader, device, t, active_idxs
        )
        # Map exit index → layer index for readability
        dist = "  ".join(
            f"L{model.exit_layers[k]}:{v}"
            for k, v in sorted(exit_counts.items())
        )
        print(f"{t:>10.2f} | {acc:>9.2f}% | {speedup:>9.2f}x | {dist}")
        results.append((t, acc, speedup, exit_counts))

    # Summary: best accuracy and best speedup
    best_acc  = max(results, key=lambda r: r[1])
    best_spd  = max(results, key=lambda r: r[2])
    print("-" * 90)
    print(f"Best accuracy : {best_acc[1]:.2f}%  at threshold={best_acc[0]:.2f}  (speedup={best_acc[2]:.2f}x)")
    print(f"Best speed-up : {best_spd[2]:.2f}x  at threshold={best_spd[0]:.2f}  (accuracy={best_spd[1]:.2f}%)")
    return results


# ── CLI ──────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--model",       required=True, choices=["joint", "pruned", "envit"],
                   help="Which model type the checkpoint belongs to")
    p.add_argument("--checkpoint",  required=True, help="Path to the model checkpoint")
    p.add_argument("--arch",        default="vit_base_patch16_224")
    p.add_argument("--data_root",   default="./data")
    p.add_argument("--batch_size",  type=int,   default=128)
    p.add_argument("--exit_every",  type=int,   default=2,
                   help="Used when rebuilding EnViT / PrunedEnViT architecture")
    p.add_argument("--pruning_ckpt", default=None,
                   help="[pruned only] Path to the phase-2 pruning checkpoint")
    p.add_argument("--thresholds",  nargs="+", type=float,
                   default=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99],
                   help="Confidence thresholds to sweep")
    p.add_argument("--device",      default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def main():
    args   = parse_args()
    device = torch.device(args.device)

    print(f"Device : {device}")
    print(f"Model  : {args.model}")
    print(f"Ckpt   : {args.checkpoint}\n")

    val_loader = get_val_loader(args.data_root, args.batch_size)

    if args.model == "joint":
        model, active_idxs = load_joint(args.checkpoint, args.arch, device)

    elif args.model == "pruned":
        assert args.pruning_ckpt, "--pruning_ckpt is required for --model pruned"
        model, active_idxs = load_pruned(
            args.checkpoint, args.pruning_ckpt, args.arch, device, args.exit_every
        )

    else:  # envit
        model, active_idxs = load_envit(
            args.checkpoint, args.arch, device, args.exit_every
        )

    model.eval()
    run_sweep(model, val_loader, device, active_idxs, args.thresholds)


if __name__ == "__main__":
    main()