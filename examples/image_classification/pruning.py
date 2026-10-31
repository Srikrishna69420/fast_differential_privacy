import torch
import timm
import torch.nn as nn
from torch.nn.functional import normalize


def angular_distance(model, loader, layer_idx, device):
    """
    Measure how much block `layer_idx` transforms its input representation.
    Low distance = lazy layer = candidate for dropping.
    """
    acts = {}

    h_in = model.blocks[layer_idx].register_forward_pre_hook(
        lambda m, inp: acts.update({'inp': inp[0].detach()})
    )
    h_out = model.blocks[layer_idx].register_forward_hook(
        lambda m, inp, out: acts.update({'out': out.detach()})
    )

    dists = []
    with torch.no_grad():
        for x, _ in loader:
            x = x.to(device)          # respect device argument
            model(x)
            cos_sim = (
                normalize(acts['inp'], dim=-1) *
                normalize(acts['out'], dim=-1)
            ).sum(dim=-1).mean()
            dists.append((1 - cos_sim).item())

    h_in.remove()
    h_out.remove()
    return sum(dists) / len(dists)


def get_pruned_vit(model_name, num_classes, device, public_loader, layers_to_drop):
    """
    Load a pretrained ViT, score its blocks on public_loader,
    drop the `layers_to_drop` laziest blocks, replace the head.

    Args:
        model_name:     timm model string, e.g. 'vit_base_patch16_224'
        num_classes:    number of downstream classes (5 for EyePACS)
        device:         torch.device
        public_loader:  DataLoader over PUBLIC data only — never EyePACS
        layers_to_drop: how many blocks to remove (start with 3)
    """
    model = timm.create_model(model_name, pretrained=True)
    model = model.eval().to(device)

    num_blocks = len(model.blocks)   # 12 for ViT-B, 24 for ViT-L, etc.

    # Score every block on public data
    scores = [
        angular_distance(model, public_loader, i, device)
        for i in range(num_blocks)
    ]

    print("Layer angular distances (lower = lazier):")
    for i, s in enumerate(scores):
        print(f"  block {i:2d}: {s:.4f}")

    # Drop the laziest blocks
    drop_indices = set(
        sorted(range(num_blocks), key=lambda i: scores[i])[:layers_to_drop]
    )
    print(f"\nDropping blocks: {sorted(drop_indices)}")

    keep_blocks = [model.blocks[i] for i in range(num_blocks) if i not in drop_indices]
    model.blocks = nn.Sequential(*keep_blocks).to(device)

    # Replace classification head
    # model.num_features is guaranteed by timm across all ViT variants
    embed_dim = model.num_features
    model.head = nn.Sequential(
        nn.Linear(embed_dim, 256),
        nn.GELU(),
        nn.Dropout(0.3),
        nn.Linear(256, num_classes),
    )
    model = model.to(device)

    return model, sorted(drop_indices), scores
    