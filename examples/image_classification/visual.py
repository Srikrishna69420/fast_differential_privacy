import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from torchvision import datasets, transforms
from torchvision.transforms.functional import to_pil_image
import timm
from torch.utils.data import DataLoader
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# 1. FEATURE EXTRACTOR
# ─────────────────────────────────────────────

class PatchFeatureExtractor:
    """
    Hooks into the last transformer block of any timm ViT
    and returns patch features (CLS token removed).
    """
    def __init__(self, model):
        self.model = model
        self.features = None
        self._register_hook()

    def _register_hook(self):
        def hook_fn(module, input, output):
            # output: [B, N+1, D] — remove CLS token
            self.features = output[:, 1:, :].detach()

        # Works for timm ViTs: model.blocks[-1]
        self.model.blocks[-1].register_forward_hook(hook_fn)

    @torch.no_grad()
    def extract(self, image_tensor):
        """
        image_tensor: [1, 3, H, W]
        returns: [N, D] patch features
        """
        self.model.eval()
        _ = self.model(image_tensor)
        return self.features[0]  # [N, D]


# ─────────────────────────────────────────────
# 2. VISUALIZATION FUNCTIONS
# ─────────────────────────────────────────────

def get_patch_grid_size(features):
    N = features.shape[0]
    H = W = int(N ** 0.5)
    assert H * W == N, f"Expected square patch grid, got {N} patches"
    return H, W


def plot_patch_norm_map(features, ax, title="Patch Norms"):
    """Row 1 Left: color each patch by its L2 norm."""
    H, W = get_patch_grid_size(features)
    norms = features.norm(dim=-1).cpu().numpy()
    norm_map = norms.reshape(H, W)

    im = ax.imshow(norm_map, cmap='inferno', interpolation='nearest')
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title(title, fontsize=9)
    ax.axis('off')


def plot_cosine_similarity_map(teacher_feats, student_feats, ax, title="Cosine Sim\n(Student vs Teacher)"):
    """Row 1 Right: patch-wise cosine similarity between teacher and student."""
    H, W = get_patch_grid_size(teacher_feats)

    t = F.normalize(teacher_feats, dim=-1)
    s = F.normalize(student_feats, dim=-1)

    # element-wise cosine similarity per patch
    sim = (t * s).sum(dim=-1).cpu().numpy()
    sim_map = sim.reshape(H, W)

    im = ax.imshow(sim_map, cmap='viridis', interpolation='nearest',
                   vmin=-1, vmax=1)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title(title, fontsize=9)
    ax.axis('off')


def plot_cross_patch_similarity(features, query_patch_idx, ax, title=""):
    """
    Row 2: cosine similarity of all patches to a single query patch.
    Marks the query patch with a red ×.
    """
    H, W = get_patch_grid_size(features)
    feat_norm = F.normalize(features, dim=-1)           # [N, D]
    query = feat_norm[query_patch_idx]                  # [D]
    sim = (feat_norm @ query).cpu().numpy()             # [N]
    sim_map = sim.reshape(H, W)

    ax.imshow(sim_map, cmap='viridis', interpolation='nearest', vmin=-0.5, vmax=1.0)

    # Mark query patch
    row = query_patch_idx // W
    col = query_patch_idx % W
    ax.scatter(col, row, c='red', marker='x', s=120, linewidths=2.5, zorder=5)

    ax.set_title(title, fontsize=9)
    ax.axis('off')


def plot_input_image(image_tensor, ax, title="Input"):
    """Display the original input image."""
    img = image_tensor.squeeze(0).cpu()
    # Denormalize from ImageNet stats
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    img = img * std + mean
    img = img.clamp(0, 1).permute(1, 2, 0).numpy()

    ax.imshow(img)
    ax.set_title(title, fontsize=9)
    ax.axis('off')


# ─────────────────────────────────────────────
# 3. STRUCTURAL SIMILARITY SCORE
# ─────────────────────────────────────────────

def structural_similarity_score(teacher_feats, student_feats):
    """
    Measures how well the student preserves the teacher's
    patch relational structure.
    Score = 1.0 → perfect structural match
    Score = 0.0 → completely different structure
    """
    T = F.normalize(teacher_feats, dim=-1)
    S = F.normalize(student_feats, dim=-1)

    t_sim = (T @ T.T).flatten()
    s_sim = (S @ S.T).flatten()

    score = F.cosine_similarity(t_sim.unsqueeze(0), s_sim.unsqueeze(0))
    return score.item()


# ─────────────────────────────────────────────
# 4. CHOOSE QUERY PATCH
# ─────────────────────────────────────────────

def get_salient_patch(teacher_feats):
    """
    Automatically pick the most salient patch (highest norm)
    as the query — usually lands on the main subject.
    Or you can override with a fixed index.
    """
    norms = teacher_feats.norm(dim=-1)
    return norms.argmax().item()


# ─────────────────────────────────────────────
# 5. MAIN VISUALIZATION FUNCTION
# ─────────────────────────────────────────────

def visualize_kd_quality(
    teacher_model,
    student_models: dict,          # {"ViT-Tiny (FitNet)": model, "SiNGER": model, ...}
    dataloader,
    num_samples: int = 4,
    query_patch_idx: int = None,   # None = auto-select per image
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    save_path: str = None,
):
    """
    Produces Figure 2-style plots for num_samples images.

    Layout per sample:
    ┌─────────────────────────────────────────────────────────┐
    │ ROW 1: [Norm Map] [Cosine Sim Map]  ← per model         │
    │ ROW 2: [Input] [Teacher] [Student1] [Student2] ...      │
    └─────────────────────────────────────────────────────────┘
    """
    teacher_model = teacher_model.to(device).eval()
    student_models_on_device = {k: v.to(device).eval() for k, v in student_models.items()}

    teacher_extractor = PatchFeatureExtractor(teacher_model)
    student_extractors = {k: PatchFeatureExtractor(v) for k, v in student_models_on_device.items()}

    student_names = list(student_models.keys())
    n_students = len(student_names)

    # ── Layout ──────────────────────────────────────────────
    # Row 1: for each student → [norm_map | cosine_sim_map]
    # Row 2: [input | teacher | student1 | student2 | ...]
    # Each student in row1 takes 2 columns
    n_row1_cols = n_students * 2
    n_row2_cols = 1 + 1 + n_students  # input + teacher + students

    total_cols = max(n_row1_cols, n_row2_cols)

    samples_collected = 0
    fig_list = []

    for batch_images, batch_labels in dataloader:
        for i in range(batch_images.shape[0]):
            if samples_collected >= num_samples:
                break

            image = batch_images[i].unsqueeze(0).to(device)  # [1, 3, H, W]

            # ── Extract features ────────────────────────────
            teacher_feats = teacher_extractor.extract(image)      # [N, D_teacher]
            student_feats_dict = {
                name: extractor.extract(image)
                for name, extractor in student_extractors.items()
            }

            # ── Choose query patch ───────────────────────────
            q_idx = query_patch_idx if query_patch_idx is not None \
                    else get_salient_patch(teacher_feats)

            # ── Build figure ─────────────────────────────────
            fig = plt.figure(figsize=(max(14, total_cols * 2.8), 7))
            fig.suptitle(
                f"Sample {samples_collected + 1}  |  "
                f"Query patch: {q_idx}",
                fontsize=11, fontweight='bold', y=1.01
            )

            gs = gridspec.GridSpec(
                2, total_cols,
                figure=fig,
                hspace=0.45, wspace=0.3
            )

            # ── ROW 1: Norm maps + Cosine similarity maps ────
            for s_idx, name in enumerate(student_names):
                s_feats = student_feats_dict[name]
                score = structural_similarity_score(teacher_feats, s_feats)

                col_norm = s_idx * 2
                col_cos  = s_idx * 2 + 1

                ax_norm = fig.add_subplot(gs[0, col_norm])
                ax_cos  = fig.add_subplot(gs[0, col_cos])

                plot_patch_norm_map(
                    s_feats, ax_norm,
                    title=f"{name}\nPatch Norms"
                )
                plot_cosine_similarity_map(
                    teacher_feats, s_feats, ax_cos,
                    title=f"{name}\nCosine Sim to Teacher\n(struct score: {score:.3f})"
                )

            # ── ROW 2: Input + Teacher + Students ───────────
            # Input image
            ax_input = fig.add_subplot(gs[1, 0])
            plot_input_image(image, ax_input, title="Input")

            # Teacher similarity map
            ax_teacher = fig.add_subplot(gs[1, 1])
            plot_cross_patch_similarity(
                teacher_feats, q_idx, ax_teacher,
                title="Teacher\n(ViT-Large)"
            )

            # Each student similarity map
            for s_idx, name in enumerate(student_names):
                s_feats = student_feats_dict[name]
                ax_s = fig.add_subplot(gs[1, 2 + s_idx])
                plot_cross_patch_similarity(
                    s_feats, q_idx, ax_s,
                    title=name
                )

            plt.tight_layout()

            if save_path:
                path = save_path.replace('.png', f'_sample{samples_collected+1}.png')
                fig.savefig(path, bbox_inches='tight', dpi=150)
                print(f"Saved: {path}")

            fig_list.append(fig)
            plt.show()
            samples_collected += 1

        if samples_collected >= num_samples:
            break

    return fig_list


# ─────────────────────────────────────────────
# 6. DATASET SETUP
# ─────────────────────────────────────────────

def get_imagenet_loader(data_dir: str, batch_size: int = 8, num_workers: int = 2):
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
    ])
    dataset = datasets.ImageFolder(data_dir, transform=transform)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)


def get_cifar10_loader(batch_size: int = 8):
    """Quick test with CIFAR-10 (auto-downloads)."""
    transform = transforms.Compose([
        transforms.Resize(224),   # ViT expects 224×224
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
    ])
    dataset = datasets.CIFAR10(root='./data', train=False,
                               download=True, transform=transform)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True)


# ─────────────────────────────────────────────
# 7. LOAD MODELS HELPER
# ─────────────────────────────────────────────

def load_teacher(model_name: str = 'vit_large_patch16_224', pretrained: bool = True, device: torch.device = torch.device("cpu"), checkpoint_path: str = None):
    print(f"Loading teacher from: {checkpoint_path}")
    ckpt    = torch.load(checkpoint_path, map_location=device)
    base    = timm.create_model(model_name, pretrained=pretrained, num_classes=100)
    state_dict = ckpt.get('state_dict', ckpt)
    base.load_state_dict(state_dict)
    return base


def load_student_from_checkpoint(
    model_name: str,
    checkpoint_path: str,
    device: str = "cpu"
):
    """
    Load a student model from a saved checkpoint.
    Handles both full model saves and state_dict saves.
    """
    model = timm.create_model(model_name, pretrained=False,num_classes = 100)
    checkpoint = torch.load(checkpoint_path, map_location=device)

    # Handle different checkpoint formats
    if isinstance(checkpoint, dict):
        state_dict = checkpoint.get('model', checkpoint.get('state_dict', checkpoint))
    else:
        state_dict = checkpoint

    # Strip 'module.' prefix if saved with DataParallel
    state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}

    model.load_state_dict(state_dict, strict=False)
    print(f"Loaded student '{model_name}' from {checkpoint_path}")
    return model


# ─────────────────────────────────────────────
# 8. EXAMPLE USAGE
# ─────────────────────────────────────────────

if __name__ == "__main__":

    # ── Option A: Quick test with pretrained models ──────────
    # (No checkpoints needed — just to see the visualization)

    print("Loading models...")
    device = "cuda:0"

    teacher = load_teacher('vit_large_patch16_224', pretrained=True,device=device,
    checkpoint_path="/home/gourish/work/ishan/fast-differential-privacy/examples/poolformer/logs/vit_base_20260418_214349/best_model.pth"
    )

    student = load_student_from_checkpoint('vit_large_patch16_224',
    checkpoint_path='/home/gourish/work/ishan/fast-differential-privacy/examples/image_classification/vit_cifar100_singer_pruned.pt',
    device = device,
    )
    student1= load_student_from_checkpoint('vit_large_patch16_224',
    checkpoint_path='/home/gourish/work/ishan/fast-differential-privacy/examples/image_classification/vit_cifar100_singer_pruned1.pt',
    device = device,
    )
    student2 = load_student_from_checkpoint('vit_large_patch16_224',
    checkpoint_path='/home/gourish/work/ishan/fast-differential-privacy/examples/image_classification/vit_cifar100_singer_pruned2.pt',
    device = device,
    )

    # student_base = load_student_from_checkpoint('vit_base_patch16_224',
    # checkpoint_path='/home/gourish/work/ishan/fast-differential-privacy/examples/poolformer/logs/vit_base_20260110_124014/best_model.pth',
    # device = device,
    # )
        
    student_models = {
        "ViT-Large\n(Singer)":  student,
        "ViT-Large\n(Singer1)":  student1,

        "ViT-Large\n(Singer2)":  student2,
    }

    print("Loading dataset...")
    loader = get_cifar10_loader(batch_size=4)

    print("Generating visualizations...")
    visualize_kd_quality(
        teacher_model=teacher,
        student_models=student_models,
        dataloader=loader,
        num_samples=3,            # How many images to visualize
        query_patch_idx=None,     # None = auto-pick salient patch
        save_path='kd_analysis.png',  # or None to not save
    )


    # ── Option B: Your own distilled checkpoints ────────────
    # Uncomment and fill in your paths:

    # teacher = load_teacher('vit_large_patch16_224', pretrained=True)
    #
    # student_models = {
    #     "FitNet":  load_student_from_checkpoint(
    #                    'vit_tiny_patch16_224',
    #                    '/path/to/fitnet_checkpoint.pth'
    #                ),
    #     "ViTKD":   load_student_from_checkpoint(
    #                    'vit_tiny_patch16_224',
    #                    '/path/to/vitkd_checkpoint.pth'
    #                ),
    #     "SiNGER":  load_student_from_checkpoint(
    #                    'vit_tiny_patch16_224',
    #                    '/path/to/singer_checkpoint.pth'
    #                ),
    # }
    #
    # loader = get_imagenet_loader('/path/to/imagenet/val')
    #
    # visualize_kd_quality(
    #     teacher_model=teacher,
    #     student_models=student_models,
    #     dataloader=loader,
    #     num_samples=5,
    #     query_patch_idx=None,
    #     save_path='kd_comparison.png',
    # )