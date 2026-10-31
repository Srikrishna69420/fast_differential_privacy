import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from torchvision import datasets, transforms
import timm
from torch.utils.data import DataLoader
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# 1. SMART CHECKPOINT LOADER
# ─────────────────────────────────────────────

def inspect_checkpoint(checkpoint_path, device="cpu"):
    """
    Prints everything useful from your checkpoint before loading.
    Run this first to understand what's inside.
    """
    ckpt = torch.load(checkpoint_path, map_location=device)
    
    print("=" * 60)
    print(f"CHECKPOINT: {checkpoint_path}")
    print("=" * 60)
    
    if not isinstance(ckpt, dict):
        print("  Not a dict checkpoint — raw state dict")
        return ckpt
    
    print(f"  Top-level keys: {list(ckpt.keys())}")
    
    if 'val_acc'          in ckpt: print(f"  val_acc:          {ckpt['val_acc']:.4f}%")
    if 'epoch'            in ckpt: print(f"  epoch:            {ckpt['epoch']}")
    if 'phase'            in ckpt: print(f"  phase:            {ckpt['phase']}")
    if 'transition_epoch' in ckpt: print(f"  transition_epoch: {ckpt['transition_epoch']}")
    if 'singer_m_layers'  in ckpt: print(f"  singer_m_layers:  {ckpt['singer_m_layers']}")
    
    if 'drop_history' in ckpt:
        print(f"  drop_history:")
        for entry in ckpt['drop_history']:
            step, layer_idx, alpha_val, phase = entry
            print(f"    step={step:>6d} | layer={layer_idx:>2d} | alpha={alpha_val:.4f} | phase={phase}")
    
    # Inspect state dict keys
    state_dict = ckpt.get('model_state', ckpt.get('model', ckpt.get('state_dict', None)))
    if state_dict is not None:
        sample_keys = list(state_dict.keys())[:8]
        print(f"\n  Sample state_dict keys:")
        for k in sample_keys:
            print(f"    {k}")
        
        is_alpha_gated = any('alpha_raw' in k for k in state_dict.keys())
        print(f"\n  AlphaGated checkpoint: {is_alpha_gated}")
        
        if is_alpha_gated:
            # Print all alpha values
            print(f"\n  Alpha values per layer:")
            for k, v in state_dict.items():
                if 'alpha_raw' in k:
                    layer_idx = int(k.split('.')[1])
                    alpha_val = torch.sigmoid(v).item()
                    bar = "█" * int(alpha_val * 20) + "░" * (20 - int(alpha_val * 20))
                    print(f"    Layer {layer_idx:>2d} │ {bar} │ α={alpha_val:.4f}")
    
    print("=" * 60)
    return ckpt


def load_teacher(
    model_name: str = 'vit_large_patch16_224',
    checkpoint_path: str = None,
    device: str = "cpu"
):
    print(f"\nLoading teacher: {model_name}")
    ckpt       = torch.load(checkpoint_path, map_location=device)
    base       = timm.create_model(model_name, pretrained=False, num_classes=100)
    state_dict = ckpt.get('state_dict', ckpt)
    
    # Verify architecture
    ckpt_dim = None
    for k, v in state_dict.items():
        if 'blocks.0.attn.qkv.weight' in k:
            ckpt_dim = v.shape[1]
            break
    if ckpt_dim:
        model_dim = base.blocks[0].attn.qkv.weight.shape[1]
        print(f"  Checkpoint dim: {ckpt_dim} | Model dim: {model_dim}")
        if ckpt_dim != model_dim:
            raise ValueError(
                f"Architecture mismatch! Checkpoint dim={ckpt_dim}, model dim={model_dim}. "
                f"Use the correct model name."
            )
    
    missing, unexpected = base.load_state_dict(state_dict, strict=False)
    print(f"  Missing keys:    {len(missing)}")
    print(f"  Unexpected keys: {len(unexpected)}")
    base._active_layers = list(range(len(base.blocks)))
    base._dropped_layers = set()
    base._is_alpha_gated = False
    return base.to(device).eval()


def load_student_from_checkpoint(
    model_name: str,
    checkpoint_path: str,
    device: str = "cpu"
):
    """
    Correctly loads an AlphaGated student checkpoint into a plain timm model
    by remapping keys: blocks.X.block.* → blocks.X.*
    """
    print(f"\nLoading student: {model_name}")
    print(f"  From: {checkpoint_path}")
    
    ckpt = torch.load(checkpoint_path, map_location=device)
    
    # ── Get raw state dict ────────────────────────────────────
    if isinstance(ckpt, dict):
        state_dict = ckpt.get('model_state',
                    ckpt.get('model',
                    ckpt.get('state_dict', ckpt)))
    else:
        state_dict = ckpt
    
    # Strip DataParallel prefix
    state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
    
    # ── Detect checkpoint type ────────────────────────────────
    is_alpha_gated = any('alpha_raw' in k for k in state_dict.keys())
    print(f"  AlphaGated checkpoint: {is_alpha_gated}")
    
    model = timm.create_model(model_name, pretrained=False, num_classes=100)
    
    if is_alpha_gated:
        # ── Remap keys: blocks.X.block.Y → blocks.X.Y ────────
        remapped    = {}
        alpha_info  = {}  # layer_idx → alpha value
        
        for k, v in state_dict.items():
            if 'alpha_raw' in k:
                layer_idx        = int(k.split('.')[1])
                alpha_info[layer_idx] = torch.sigmoid(v).item()
                continue  # skip — not in plain timm model
            
            if re.match(r'blocks\.\d+\.block\.', k):
                # blocks.X.block.rest → blocks.X.rest
                new_key = re.sub(r'(blocks\.\d+)\.block\.', r'\1.', k)
                remapped[new_key] = v
            else:
                remapped[k] = v
        
        missing, unexpected = model.load_state_dict(remapped, strict=False)
        print(f"  Missing keys:    {len(missing)}")
        print(f"  Unexpected keys: {len(unexpected)}")
        if missing:
            print(f"  Sample missing: {missing[:3]}")
        
        # ── Determine active/dropped layers ───────────────────
        drop_history  = ckpt.get('drop_history', []) if isinstance(ckpt, dict) else []
        dropped_layers = {int(entry[1]) for entry in drop_history}
        n_blocks       = len(model.blocks)
        active_layers  = [i for i in range(n_blocks) if i not in dropped_layers]
        
        model._alpha_info    = alpha_info
        model._dropped_layers = dropped_layers
        model._active_layers  = active_layers
        model._is_alpha_gated = True
        
        print(f"\n  Layer status ({n_blocks} total):")
        for i in range(n_blocks):
            alpha = alpha_info.get(i, 0.0)
            status = "DROPPED ✂" if i in dropped_layers else "active ✓"
            bar = "█" * int(alpha * 15) + "░" * (15 - int(alpha * 15))
            print(f"    Layer {i:>2d} │ {bar} │ α={alpha:.4f} │ {status}")
        
        print(f"\n  Active layers:  {active_layers}")
        print(f"  Dropped layers: {sorted(dropped_layers)}")
        
    else:
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        print(f"  Missing keys: {len(missing)} | Unexpected: {len(unexpected)}")
        model._active_layers  = list(range(len(model.blocks)))
        model._dropped_layers = set()
        model._is_alpha_gated = False
    
    return model.to(device).eval()


# ─────────────────────────────────────────────
# 2. SMART FEATURE EXTRACTOR
# ─────────────────────────────────────────────

class PatchFeatureExtractor:
    """
    Hooks into the correct layer of a ViT model.
    For AlphaGated students → last ACTIVE block.
    For teacher            → last block.
    """
    def __init__(self, model, layer_idx: int = None):
        self.model    = model
        self.features = None
        
        # ── Choose layer to hook ──────────────────────────────
        if layer_idx is not None:
            self.layer_idx = layer_idx
        elif hasattr(model, '_active_layers') and model._active_layers:
            self.layer_idx = model._active_layers[-1]
        else:
            self.layer_idx = len(model.blocks) - 1
        
        n_blocks = len(model.blocks)
        dropped  = getattr(model, '_dropped_layers', set())
        print(f"  Hooking layer {self.layer_idx} / {n_blocks - 1} "
              f"({'DROPPED ⚠' if self.layer_idx in dropped else 'active ✓'})")
        
        self._register_hook()

    def _register_hook(self):
        def hook_fn(module, input, output):
            t = output if isinstance(output, torch.Tensor) else output[0]
            # Remove CLS token → [B, N, D]
            self.features = t[:, 1:, :].detach()
        
        self.model.blocks[self.layer_idx].register_forward_hook(hook_fn)

    @torch.no_grad()
    def extract(self, image_tensor):
        self.model.eval()
        _ = self.model(image_tensor)
        if self.features is None:
            raise RuntimeError(
                f"Hook at layer {self.layer_idx} returned nothing. "
                f"Check that the layer is active."
            )
        return self.features[0]  # [N, D]


class MultiLayerFeatureExtractor:
    """
    Extracts features from MULTIPLE layers simultaneously.
    Useful for comparing distillation quality across layers.
    """
    def __init__(self, model, layer_indices: list):
        self.model         = model
        self.layer_indices = layer_indices
        self.features      = {}
        self._hooks        = []
        self._register_hooks()
    
    def _register_hooks(self):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
        self.features.clear()
        
        for idx in self.layer_indices:
            def make_hook(i):
                def hook_fn(module, input, output):
                    t = output if isinstance(output, torch.Tensor) else output[0]
                    self.features[i] = t[:, 1:, :].detach()
                return hook_fn
            h = self.model.blocks[idx].register_forward_hook(make_hook(idx))
            self._hooks.append(h)
    
    @torch.no_grad()
    def extract(self, image_tensor):
        self.features.clear()
        self.model.eval()
        _ = self.model(image_tensor)
        return {k: v[0] for k, v in self.features.items()}  # {layer_idx: [N, D]}


# ─────────────────────────────────────────────
# 3. VISUALIZATION FUNCTIONS (unchanged)
# ─────────────────────────────────────────────

def get_patch_grid_size(features):
    N    = features.shape[0]
    H    = W = int(N ** 0.5)
    assert H * W == N, f"Expected square patch grid, got {N} patches"
    return H, W

def plot_patch_norm_map(features, ax, title="Patch Norms"):
    H, W     = get_patch_grid_size(features)
    norms    = features.norm(dim=-1).cpu().numpy().reshape(H, W)
    im       = ax.imshow(norms, cmap='inferno', interpolation='nearest')
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title(title, fontsize=9)
    ax.axis('off')

def plot_cosine_similarity_map(teacher_feats, student_feats, ax, title=""):
    H, W    = get_patch_grid_size(teacher_feats)
    t       = F.normalize(teacher_feats, dim=-1)
    s       = F.normalize(student_feats, dim=-1)
    sim     = (t * s).sum(dim=-1).cpu().numpy().reshape(H, W)
    im      = ax.imshow(sim, cmap='viridis', interpolation='nearest', vmin=-1, vmax=1)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title(title, fontsize=9)
    ax.axis('off')

def plot_cross_patch_similarity(features, query_patch_idx, ax, title=""):
    H, W      = get_patch_grid_size(features)
    feat_norm = F.normalize(features, dim=-1)
    query     = feat_norm[query_patch_idx]
    sim_map   = (feat_norm @ query).cpu().numpy().reshape(H, W)
    ax.imshow(sim_map, cmap='viridis', interpolation='nearest', vmin=-0.5, vmax=1.0)
    row, col  = query_patch_idx // W, query_patch_idx % W
    ax.scatter(col, row, c='red', marker='x', s=120, linewidths=2.5, zorder=5)
    ax.set_title(title, fontsize=9)
    ax.axis('off')

def plot_input_image(image_tensor, ax, title="Input"):
    img  = image_tensor.squeeze(0).cpu()
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    img  = (img * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()
    ax.imshow(img)
    ax.set_title(title, fontsize=9)
    ax.axis('off')

def structural_similarity_score(teacher_feats, student_feats):
    T     = F.normalize(teacher_feats, dim=-1)
    S     = F.normalize(student_feats, dim=-1)
    t_sim = (T @ T.T).flatten()
    s_sim = (S @ S.T).flatten()
    return F.cosine_similarity(t_sim.unsqueeze(0), s_sim.unsqueeze(0)).item()

def get_salient_patch(teacher_feats):
    return teacher_feats.norm(dim=-1).argmax().item()


# ─────────────────────────────────────────────
# 4. MAIN VISUALIZATION
# ─────────────────────────────────────────────

def visualize_kd_quality(
    teacher_model,
    student_models: dict,
    dataloader,
    num_samples:     int  = 4,
    query_patch_idx: int  = None,
    device:          str  = "cuda" if torch.cuda.is_available() else "cpu",
    save_path:       str  = None,
    show_layer_info: bool = True,       # annotate which layer was hooked
):
    teacher_model = teacher_model.to(device).eval()
    student_models_on_device = {k: v.to(device).eval() for k, v in student_models.items()}

    print("\n── Building feature extractors ──────────────────────────")
    print(f"Teacher (hooks last block = {len(teacher_model.blocks)-1}):")
    teacher_extractor = PatchFeatureExtractor(teacher_model)

    student_extractors = {}
    for name, model in student_models_on_device.items():
        print(f"\nStudent '{name}':")
        student_extractors[name] = PatchFeatureExtractor(model)
    print("─" * 50)

    student_names = list(student_models.keys())
    n_students    = len(student_names)
    n_row1_cols   = n_students * 2
    n_row2_cols   = 2 + n_students       # input + teacher + students
    total_cols    = max(n_row1_cols, n_row2_cols)

    samples_collected = 0

    for batch_images, _ in dataloader:
        for i in range(batch_images.shape[0]):
            if samples_collected >= num_samples:
                break

            image = batch_images[i].unsqueeze(0).to(device)

            teacher_feats = teacher_extractor.extract(image)
            student_feats_dict = {
                name: extractor.extract(image)
                for name, extractor in student_extractors.items()
            }

            q_idx = query_patch_idx if query_patch_idx is not None \
                    else get_salient_patch(teacher_feats)

            fig = plt.figure(figsize=(max(14, total_cols * 3.0), 8))

            # Build subtitle with layer info
            layer_info_parts = []
            for name, model in student_models_on_device.items():
                hooked_layer = student_extractors[name].layer_idx
                dropped      = getattr(model, '_dropped_layers', set())
                active       = getattr(model, '_active_layers',  list(range(len(model.blocks))))
                layer_info_parts.append(
                    f"{name.replace(chr(10),' ')}: "
                    f"layer {hooked_layer}/{len(model.blocks)-1} "
                    f"(active={active[-3:]}...)"
                )
            
            fig.suptitle(
                f"Sample {samples_collected + 1}  |  Query patch: {q_idx}\n" +
                " | ".join(layer_info_parts),
                fontsize=9, fontweight='bold', y=1.02
            )

            gs = gridspec.GridSpec(2, total_cols, figure=fig, hspace=0.5, wspace=0.3)

            # ── ROW 1: Norm maps + Cosine sim ────────────────
            for s_idx, name in enumerate(student_names):
                s_feats  = student_feats_dict[name]
                score    = structural_similarity_score(teacher_feats, s_feats)
                model    = student_models_on_device[name]
                hooked   = student_extractors[name].layer_idx
                dropped  = getattr(model, '_dropped_layers', set())

                col_norm = s_idx * 2
                col_cos  = s_idx * 2 + 1

                ax_norm = fig.add_subplot(gs[0, col_norm])
                ax_cos  = fig.add_subplot(gs[0, col_cos])

                plot_patch_norm_map(
                    s_feats, ax_norm,
                    title=f"{name}\nPatch Norms [layer {hooked}]"
                )
                plot_cosine_similarity_map(
                    teacher_feats, s_feats, ax_cos,
                    title=f"{name}\nCosine Sim to Teacher\n"
                          f"struct={score:.3f} [layer {hooked}]"
                )

            # ── ROW 2: Cross-patch similarity maps ───────────
            ax_input = fig.add_subplot(gs[1, 0])
            plot_input_image(image, ax_input, "Input")

            ax_teacher = fig.add_subplot(gs[1, 1])
            plot_cross_patch_similarity(
                teacher_feats, q_idx, ax_teacher,
                f"Teacher\n[layer {teacher_extractor.layer_idx}]"
            )

            for s_idx, name in enumerate(student_names):
                hooked = student_extractors[name].layer_idx
                ax_s   = fig.add_subplot(gs[1, 2 + s_idx])
                plot_cross_patch_similarity(
                    student_feats_dict[name], q_idx, ax_s,
                    f"{name}\n[layer {hooked}]"
                )

            plt.tight_layout()

            if save_path:
                path = save_path.replace('.png', f'_sample{samples_collected+1}.png')
                fig.savefig(path, bbox_inches='tight', dpi=150)
                print(f"Saved: {path}")

            plt.show()
            samples_collected += 1

        if samples_collected >= num_samples:
            break


# ─────────────────────────────────────────────
# 5. BONUS: MULTI-LAYER COMPARISON
#    See how distillation quality varies by layer
# ─────────────────────────────────────────────

def visualize_per_layer_quality(
    teacher_model,
    student_model,
    student_name: str,
    dataloader,
    num_samples: int = 2,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    save_path: str = None,
):
    """
    Shows structural similarity score at EVERY student layer
    so you can see which layers learned from distillation.
    """
    teacher_model = teacher_model.to(device).eval()
    student_model = student_model.to(device).eval()

    active_layers  = getattr(student_model, '_active_layers',
                             list(range(len(student_model.blocks))))
    dropped_layers = getattr(student_model, '_dropped_layers', set())

    # Hook all active layers at once
    t_extractor = MultiLayerFeatureExtractor(teacher_model, active_layers)
    s_extractor = MultiLayerFeatureExtractor(student_model, active_layers)

    samples_done = 0
    for batch_images, _ in dataloader:
        for i in range(batch_images.shape[0]):
            if samples_done >= num_samples:
                break

            image = batch_images[i].unsqueeze(0).to(device)

            t_feats_by_layer = t_extractor.extract(image)
            s_feats_by_layer = s_extractor.extract(image)

            # ── Plot structural similarity at each layer ──────
            scores = []
            for l in active_layers:
                t_f = t_feats_by_layer.get(l)
                s_f = s_feats_by_layer.get(l)
                if t_f is not None and s_f is not None:
                    scores.append((l, structural_similarity_score(t_f, s_f)))

            fig, axes = plt.subplots(1, 2, figsize=(14, 5))
            fig.suptitle(
                f"{student_name} — Sample {samples_done+1}\n"
                f"Per-layer structural similarity to teacher",
                fontsize=11, fontweight='bold'
            )

            # Left: bar chart of scores per layer
            layers_x = [s[0] for s in scores]
            scores_y = [s[1] for s in scores]
            colors   = ['red' if l in dropped_layers else 'steelblue' for l in layers_x]

            axes[0].bar(layers_x, scores_y, color=colors, alpha=0.8)
            axes[0].axhline(y=0.9, color='green',  linestyle='--', label='Good (0.9)')
            axes[0].axhline(y=0.7, color='orange', linestyle='--', label='OK (0.7)')
            axes[0].set_xlabel("Layer index")
            axes[0].set_ylabel("Structural similarity score")
            axes[0].set_title("Structural similarity per layer\n(red = dropped)")
            axes[0].legend()
            axes[0].set_ylim(0, 1.05)

            # Annotate distilled layers if available
            distill_layers = getattr(student_model, '_singer_m_layers', [])
            for l in distill_layers:
                if l in layers_x:
                    idx = layers_x.index(l)
                    axes[0].annotate('★ distilled',
                                     (l, scores_y[idx]),
                                     textcoords="offset points",
                                     xytext=(0, 5), ha='center', fontsize=7)

            # Right: show best and worst layer's cross-patch map
            if scores:
                best_layer  = max(scores, key=lambda x: x[1])
                worst_layer = min(scores, key=lambda x: x[1])

                q_idx = get_salient_patch(t_feats_by_layer[active_layers[-1]])

                inner_gs = gridspec.GridSpecFromSubplotSpec(
                    2, 4, subplot_spec=axes[1].get_subplotspec(),
                    wspace=0.3, hspace=0.4
                )
                axes[1].remove()

                for col, (layer_idx, score) in enumerate([best_layer, worst_layer]):
                    label = "Best" if col == 0 else "Worst"
                    t_f   = t_feats_by_layer[layer_idx]
                    s_f   = s_feats_by_layer[layer_idx]

                    ax_t = fig.add_subplot(inner_gs[0, col * 2])
                    ax_s = fig.add_subplot(inner_gs[0, col * 2 + 1])
                    ax_n = fig.add_subplot(inner_gs[1, col * 2 : col * 2 + 2])

                    plot_cross_patch_similarity(t_f, q_idx, ax_t,
                                               f"{label} (L{layer_idx})\nTeacher")
                    plot_cross_patch_similarity(s_f, q_idx, ax_s,
                                               f"{label} (L{layer_idx})\nStudent\nscore={score:.3f}")
                    plot_patch_norm_map(s_f, ax_n, f"Student norms\nLayer {layer_idx}")

            plt.tight_layout()
            if save_path:
                p = save_path.replace('.png', f'_layerviz_sample{samples_done+1}.png')
                fig.savefig(p, bbox_inches='tight', dpi=150)
            plt.show()
            samples_done += 1

        if samples_done >= num_samples:
            break


# ─────────────────────────────────────────────
# 6. DATASET
# ─────────────────────────────────────────────

def get_cifar100_loader(batch_size: int = 4):
    transform = transforms.Compose([
        transforms.Resize(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std= [0.229, 0.224, 0.225]),
    ])
    dataset = datasets.CIFAR100(root='./data', train=False,
                                download=True, transform=transform)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True)


# ─────────────────────────────────────────────
# 7. MAIN
# ─────────────────────────────────────────────

if __name__ == "__main__":
    import re   # needed for key remapping

    device = "cuda:1" if torch.cuda.is_available() else "cpu"

    # ── Step 1: Inspect checkpoints first ──────────────────────
    print("\n" + "="*60)
    print("STEP 1: INSPECTING CHECKPOINTS")
    print("="*60)

    inspect_checkpoint(
        '/home/gourish/work/ishan/fast-differential-privacy/'
        'examples/image_classification/vit_cifar100_singer_pruned.pt',
        device=device
    )

    # ── Step 2: Load models ─────────────────────────────────────
    print("\n" + "="*60)
    print("STEP 2: LOADING MODELS")
    print("="*60)

    teacher = load_teacher(
        model_name       = 'vit_large_patch16_224',
        checkpoint_path  = (
            '/home/gourish/work/ishan/fast-differential-privacy/'
            'examples/poolformer/logs/vit_base_20260418_214349/best_model.pth'
        ),
        device = device,
    )

    student  = load_student_from_checkpoint(
        'vit_large_patch16_224',
        '/home/gourish/work/ishan/fast-differential-privacy/'
        'examples/image_classification/vit_cifar100_singer_pruned.pt',
        device = device,
    )
    student1 = load_student_from_checkpoint(
        'vit_large_patch16_224',
        '/home/gourish/work/ishan/fast-differential-privacy/'
        'examples/image_classification/vit_cifar100_singer_pruned1.pt',
        device = device,
    )
    student2 = load_student_from_checkpoint(
        'vit_large_patch16_224',
        '/home/gourish/work/ishan/fast-differential-privacy/'
        'examples/image_classification/vit_cifar100_singer_pruned3.pt',
        device = device,
    )

    # ── Step 3: Load data ───────────────────────────────────────
    loader = get_cifar100_loader(batch_size=4)

    student_models = {
        "ViT-Large\n(Singer)":  student,
        "ViT-Large\n(Singer1)": student1,
        "ViT-Large\n(Singer2)": student2,
    }

    # ── Step 4: Standard visualization ─────────────────────────
    print("\n" + "="*60)
    print("STEP 3: VISUALIZING (correct active layers)")
    print("="*60)

    visualize_kd_quality(
        teacher_model   = teacher,
        student_models  = student_models,
        dataloader      = loader,
        num_samples     = 3,
        query_patch_idx = None,
        device          = device,
        save_path       = 'kd_analysis_fixed.png',
    )

    # ── Step 5: Per-layer quality for one student ───────────────
    print("\n" + "="*60)
    print("STEP 4: PER-LAYER QUALITY (which layers learned?)")
    print("="*60)

    visualize_per_layer_quality(
        teacher_model = teacher,
        student_model = student,
        student_name  = "Singer",
        dataloader    = loader,
        num_samples   = 2,
        device        = device,
        save_path     = 'layer_quality.png',
    )