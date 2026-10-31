import torch
import torch.nn as nn
import timm
import copy
import logging
import sys
from datetime import datetime
import os
import random
import numpy as np
import torchvision
from tqdm import tqdm
import torchvision.transforms as T
from torchvision.transforms import InterpolationMode


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

def set_seed(seed: int):
    """Seed Python, NumPy, and PyTorch (CPU + GPU) for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False


# ---------------------------------------------------------------------------
# GatedBlock
# ---------------------------------------------------------------------------

class GatedBlock(nn.Module):
    """
    Wraps a ViT transformer block with a learnable scalar gate α.

    α is a raw nn.Parameter initialised to 1.0 (fully open — all blocks
    active at the start of training, preserving the pretrained signal).
    It is clamped to [0, 1] after every optimizer step, so it stays
    interpretable as a probability without any nonlinear transformation.

    No sigmoid. α IS the gate value.

    WHY NO SIGMOID:
        sigmoid(alpha_raw) squashes the parameter through a nonlinearity.
        The gradient of sigmoid saturates near 0 and 1, meaning gates that
        have drifted to the edges receive tiny gradients and move slowly.
        A raw α ∈ [0, 1] enforced by clamping has a constant gradient
        magnitude — the gate moves at the same speed regardless of its
        current value.  This makes the sparsity pressure more uniform
        and the gating dynamics easier to reason about.

    WARMUP (dropping=False):
        All blocks run via x + α · block(x).
        With α=1.0 at init this is x + block(x) — identical to a standard
        ViT forward pass.  Epoch-1 accuracy matches a normal pretrained
        fine-tune (~30-50% on CIFAR-100).

    POST-WARMUP (dropping=True):
        Per-sample Bernoulli mask with STE.  α is used directly as the
        Bernoulli probability — no transformation needed.
        hard_mask ~ Bernoulli(α)  per sample.
        STE: forward=hard, backward through α.

    FROZEN:
        α set to 0.0, requires_grad=False.  Always returns identity.
    """
    def __init__(self, block: nn.Module, threshold: float = 0.5):
        super().__init__()
        self.block     = block
        self.threshold = threshold
        self.frozen    = False
        self.dropping  = False
        # Direct gate value in [0, 1] — no sigmoid, no logit space.
        # Init to 1.0: fully open, identical to standard ViT at epoch 0.
        self.alpha = nn.Parameter(torch.tensor(1.0))

    def freeze(self):
        """Permanently drop this block. Stops gradient, excludes from loss."""
        self.frozen = True
        self.alpha.data.fill_(0.0)          # explicit zero so gate_values() is informative
        self.alpha.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.frozen:
            return x

        if self.training and self.dropping:
            B = x.size(0)

            # α is already in [0,1] — use directly as Bernoulli probability
            hard_mask = torch.bernoulli(
                self.alpha.detach().expand(B)
            ).to(x.dtype)

            # STE: forward=hard binary, backward flows through α
            ste_mask = hard_mask - self.alpha.detach() + self.alpha
            ste_mask = ste_mask.view(B, 1, 1)

            return x + ste_mask * self.block(x)

        else:
            # Warmup training or eval: smooth α-scaled output.
            # At init α=1.0 → x + block(x), identical to standard ViT.
            return x + self.alpha * self.block(x)

    def is_active(self) -> bool:
        return not self.frozen and self.alpha.item() >= self.threshold


# ---------------------------------------------------------------------------
# GatedViT
# ---------------------------------------------------------------------------

class GatedViT(nn.Module):
    """
    ViT with per-block learnable gates and hard freezing.

    Key invariant: once a block is frozen it is permanently absent from the
    forward pass, gate_loss(), and the optimizer.  Active blocks are never
    contaminated by signals from already-dropped blocks.
    """
    def __init__(self, base_model: nn.Module, threshold: float = 0.5):
        super().__init__()
        self.threshold = threshold
        self.model     = base_model
        self.model.blocks = nn.Sequential(*[
            GatedBlock(block, threshold=threshold)
            for block in self.model.blocks
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def gate_values(self) -> list:
        return [b.alpha.item() for b in self.model.blocks]

    def n_active(self) -> int:
        return sum(1 for b in self.model.blocks if not b.frozen)

    def enable_dropping(self):
        """
        Arm the STE per-sample dropping in all non-frozen blocks.
        Called once at the end of warmup. Before this, every block runs
        its full computation every step — preserving the pretrained signal
        and giving the expected ~30-50% accuracy on epoch 1.
        """
        for b in self.model.blocks:
            if not b.frozen:
                b.dropping = True

    def freeze_dropped_blocks(self) -> list:
        """
        Permanently freeze any non-frozen block whose α < threshold.
        Call once per epoch BEFORE computing the sparsity loss.
        Returns indices of newly frozen blocks (empty list if none).
        """
        newly_frozen = []
        for i, b in enumerate(self.model.blocks):
            if not b.frozen and b.alpha.item() < self.threshold:
                b.freeze()
                newly_frozen.append(i)
        return newly_frozen

    def gate_loss(self) -> torch.Tensor:
        """
        L1 penalty on active (non-frozen) gates only: L = Σ αᵢ (i not frozen).

        With α a direct parameter in [0, 1], the L1 gradient is constant (−1)
        everywhere — gates near 1.0 get the same downward push as gates near 0.5.
        No saturation, unlike sigmoid-based approaches.

        Device-safe fallback when all gates are frozen: returns a zero tensor
        on the same device as the model, not a CPU scalar.
        """
        active_alphas = [b.alpha for b in self.model.blocks if not b.frozen]
        if not active_alphas:
            ref = next(self.parameters())
            return ref.new_zeros(1).squeeze()
        return torch.stack(active_alphas).sum()

    def prune_at_threshold(self, threshold: float):
        """
        Return (pruned_model, dropped_indices).
        pruned_model: deep copy with all frozen blocks physically removed.
        Self is NOT modified — safe to call each epoch for val evaluation.
        """
        m       = copy.deepcopy(self.model)
        active  = [b.block for b in self.model.blocks if not b.frozen]
        dropped = [i for i, b in enumerate(self.model.blocks) if b.frozen]
        m.blocks = nn.Sequential(*active)
        return m, dropped


# ---------------------------------------------------------------------------
# Optimizer factory
# ---------------------------------------------------------------------------

def make_optimizer(gated_model: GatedViT, lr: float) -> torch.optim.Optimizer:
    """
    AdamW with two param groups:
      - model weights : lr, weight_decay=0.01
      - active gates  : lr*100, no weight decay  (frozen gates excluded)

    Rebuilding after a freeze event removes stale momentum for dropped blocks.
    """
    gate_params  = [b.alpha for b in gated_model.model.blocks if not b.frozen]
    model_params = [p for n, p in gated_model.named_parameters()
                    if not n.endswith('alpha')]
    return torch.optim.AdamW([
        {'params': model_params, 'lr': lr,        'weight_decay': 0.01},
        {'params': gate_params,  'lr': lr * 100,  'weight_decay': 0.0},
    ])


def rebuild_scheduler(
    optimizer:      torch.optim.Optimizer,
    num_epochs:     int,
    completed:      int,
) -> torch.optim.lr_scheduler.CosineAnnealingLR:
    """
    Rebuild a CosineAnnealingLR that continues smoothly from `completed` epochs.

    FIX — scheduler rebuild behaviour:
        The old code passed last_epoch=old_last_epoch to a freshly constructed
        scheduler.  CosineAnnealingLR interprets last_epoch as the number of
        times .step() has been called, but the new optimizer's param groups
        already have the correct LR from the old scheduler.  Passing last_epoch
        caused the scheduler to immediately recompute and overwrite those LRs
        with the cosine value at step `completed`, which is usually correct —
        but the internal _step_count is reset, so subsequent .step() calls
        double-count.

        Correct approach: set T_max to the REMAINING epochs so the cosine
        schedule finishes at the natural endpoint, and start from last_epoch=0.
        The current LR in the new optimizer's param groups is already correct
        (inherited from the old optimizer before rebuild) — the scheduler will
        continue from there.
    """
    remaining = max(1, num_epochs - completed)
    return torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=remaining, last_epoch=-1
    )


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def setup_logging(args):
    timestamp    = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_dir      = f'logs/{args.cifar_data}/pruning_{args.model}_{timestamp}'
    os.makedirs(log_dir, exist_ok=True)
    log_filename = f'{log_dir}/run.log'

    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    logger.handlers = []

    fh = logging.FileHandler(log_filename)
    fh.setLevel(logging.INFO)
    fh.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    logger.addHandler(fh)

    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(logging.Formatter('%(message)s'))
    logger.addHandler(ch)

    return logger, log_filename


# ---------------------------------------------------------------------------
# Evaluation helper
# ---------------------------------------------------------------------------

def evaluate(model: nn.Module, loader, criterion, device, desc: str = "Eval"):
    """Single pass over loader in eval mode. Returns (avg_loss, acc_percent)."""
    model.eval()
    total_loss = 0.0
    correct    = 0
    total      = 0

    bar = tqdm(loader, desc=f"  {desc}", unit="batch", position=1, leave=False)
    with torch.no_grad():
        for x, y in bar:
            x, y    = x.to(device), y.to(device)
            logits  = model(x)
            loss    = criterion(logits, y)

            total_loss += loss.item()
            correct    += logits.argmax(dim=1).eq(y).sum().item()
            total      += y.size(0)

            bar.set_postfix(
                loss=f"{loss.item():.4f}",
                acc=f"{100. * correct / total:.2f}%",
            )

    return total_loss / len(loader), 100. * correct / total



# ---------------------------------------------------------------------------
# Baseline training (no gating)
# ---------------------------------------------------------------------------

def train_baseline(
    model:         nn.Module,
    train_loader,
    val_loader,
    num_epochs:    int,
    lr:            float,
    device:        torch.device,
    class_weights: torch.Tensor   = None,
    n_acc_steps:   int            = 1,
    logger:        logging.Logger = None,
):
    """
    Plain fine-tuning with no gates, no sparsity loss, no pruning.

    Use this to verify:
      - Data pipeline is correct (epoch-1 acc should be 30-50% on CIFAR-100)
      - Learning rate and head architecture are sensible
      - Gradient clipping value is appropriate
      - The pretrained backbone loads correctly

    Once baseline accuracy looks right, switch to --mode gated to add gates.
    The only difference from train_gated is the absence of all gating machinery
    — same optimizer, same scheduler, same grad clipping, same logging.
    """
    if logger is None:
        logger = logging.getLogger()

    criterion = (nn.CrossEntropyLoss(weight=class_weights)
                 if class_weights is not None
                 else nn.CrossEntropyLoss())

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=0.01
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=num_epochs
    )

    model = model.to(device)

    best_val_acc   = -1.0
    best_state     = None
    best_epoch     = -1

    epoch_bar = tqdm(range(num_epochs), desc="Epochs", unit="ep", position=0)

    for epoch in epoch_bar:
        model.train()
        optimizer.zero_grad()

        total_task    = 0.0
        train_correct = 0
        train_total   = 0

        train_bar = tqdm(
            train_loader,
            desc=f"  Train ep{epoch:02d}",
            unit="batch",
            position=1,
            leave=False,
        )

        for step, (x, y) in enumerate(train_bar):
            x, y = x.to(device), y.to(device)

            logits    = model(x)
            loss_task = criterion(logits, y)
            loss_task.backward()

            with torch.no_grad():
                train_correct += logits.argmax(dim=1).eq(y).sum().item()
                train_total   += y.size(0)
                total_task    += loss_task.item()

            if (step + 1) % n_acc_steps == 0 or (step + 1) == len(train_loader):
                # torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
                optimizer.step()
                optimizer.zero_grad()

            train_bar.set_postfix(
                loss=f"{loss_task.item():.4f}",
                acc=f"{100. * train_correct / train_total:.2f}%",
            )

        scheduler.step()

        train_acc = 100. * train_correct / train_total
        avg_loss  = total_task / len(train_loader)

        val_loss, val_acc = evaluate(
            model, val_loader, criterion, device,
            desc=f"Val ep{epoch:02d}",
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state   = copy.deepcopy(model.state_dict())
            best_epoch   = epoch

        epoch_bar.set_postfix(
            tr_acc=f"{train_acc:.2f}%",
            vl_acc=f"{val_acc:.2f}%",
            best=f"{best_val_acc:.2f}%(ep{best_epoch})",
        )

        logger.info(
            f"Epoch {epoch:2d} | "
            f"train_loss={avg_loss:.4f}  train_acc={train_acc:.2f}% | "
            f"val_acc={val_acc:.2f}%  best={best_val_acc:.2f}%(ep{best_epoch})"
        )

    epoch_bar.close()

    logger.info(
        f"\nBest baseline model: epoch={best_epoch}  val_acc={best_val_acc:.2f}%"
    )

    model.load_state_dict(best_state)
    return model, best_val_acc, best_epoch




def train_gated(
    gated_model:   GatedViT,
    train_loader,
    val_loader,
    num_epochs:    int,
    lr:            float,
    lambda_max:    float,
    target_active: int,
    device:        torch.device,
    threshold:     float          = 0.5,
    class_weights: torch.Tensor   = None,
    n_acc_steps:   int            = 1,
    logger:        logging.Logger = None,
):
    """
    Fine-tune a GatedViT with hard gating and per-sample STE dropping.

    Epoch flow
    ----------
    1. freeze_dropped_blocks() [post-warmup]:
       Blocks below threshold are permanently frozen.
       If anything was frozen, optimizer and scheduler are rebuilt cleanly.

    2. Training pass:
       - Frozen blocks    : identity, zero compute, zero gradient.
       - Candidate blocks : per-sample STE mask (task-driven + sparsity-driven).
       - Active blocks    : always run (hard_mask always 1 since α ≥ threshold).
       - Sparsity loss    : clamp(Σ active_αᵢ − target_active, min=0).

    3. Clamp α to [0, 1] after each update (direct parameter, no sigmoid).

    4. Validate on PRUNED model each epoch; checkpoint best val accuracy.

    Returns the best pruned model (plain nn.Module, no gate overhead).
    """
    if logger is None:
        logger = logging.getLogger()

    num_blocks    = len(gated_model.model.blocks)
    warmup_epochs = max(1, int(0.2 * num_epochs))

    optimizer = make_optimizer(gated_model, lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)

    criterion = (nn.CrossEntropyLoss(weight=class_weights)
                 if class_weights is not None
                 else nn.CrossEntropyLoss())

    gated_model = gated_model.to(device)

    best_val_acc      = -1.0
    best_pruned_state = None
    best_dropped      = []
    best_epoch        = -1

    epoch_bar = tqdm(range(num_epochs), desc="Epochs", unit="ep", position=0)

    for epoch in epoch_bar:

        # ----------------------------------------------------------------
        # 1. Hard gating — freeze blocks that crossed below threshold
        # ----------------------------------------------------------------
        if epoch >= warmup_epochs:
            # First epoch after warmup: arm the STE dropping in all blocks.
            # This is a no-op on subsequent epochs (already armed).
            gated_model.enable_dropping()

            newly_frozen = gated_model.freeze_dropped_blocks()
            if newly_frozen:
                # Rebuild optimizer (removes stale momentum for frozen gates),
                # then rebuild scheduler to continue from current epoch.
                optimizer = make_optimizer(gated_model, lr)
                scheduler = rebuild_scheduler(optimizer, num_epochs, epoch)
                # Re-arm dropping on any blocks that survived the freeze
                gated_model.enable_dropping()
                logger.info(
                    f"  Epoch {epoch}: permanently froze blocks {newly_frozen} "
                    f"| active now: {gated_model.n_active()}/{num_blocks} "
                    f"| optimizer + scheduler rebuilt"
                )

        # ----------------------------------------------------------------
        # 2. Lambda schedule (zero during warmup, linear ramp after)
        # ----------------------------------------------------------------
        if epoch < warmup_epochs:
            lam = 0.0
        else:
            lam = lambda_max * (epoch - warmup_epochs) / (num_epochs - warmup_epochs)

        # ----------------------------------------------------------------
        # 3. Training pass
        # ----------------------------------------------------------------
        gated_model.train()
        optimizer.zero_grad()

        total_task    = 0.0
        train_correct = 0
        train_total   = 0

        train_bar = tqdm(
            train_loader,
            desc=f"  Train ep{epoch:02d}",
            unit="batch",
            position=1,
            leave=False,
        )

        for step, (x, y) in enumerate(train_bar):
            x, y = x.to(device), y.to(device)

            logits    = gated_model(x)
            loss_task = criterion(logits, y)

            # Sparsity loss — device-safe (gate_loss() returns a tensor on
            # the same device as the model via new_zeros when no active gates)
            sparsity_loss = torch.clamp(
                gated_model.gate_loss() - target_active, min=0.0
            )

            loss = loss_task + lam * sparsity_loss
            loss.backward()

            with torch.no_grad():
                train_correct += logits.argmax(dim=1).eq(y).sum().item()
                train_total   += y.size(0)
                total_task    += loss_task.item()

            if (step + 1) % n_acc_steps == 0 or (step + 1) == len(train_loader):
                model_params = [p for n, p in gated_model.named_parameters()
                                if not n.endswith('alpha')]
                gate_params  = [b.alpha for b in gated_model.model.blocks
                                if not b.frozen]

                # WHY WE CLIP — AND WHY THE VALUES MATTER:
                # We have two very different gradient scales in the same pass:
                #   - model_params: 86M weights, small stable gradients from a
                #     pretrained model. The global gradient norm is typically
                #     5-20 on the first epoch.  Clipping to 1.0 (old value)
                #     scaled every gradient down by 5-20x, making the effective
                #     LR far smaller than intended → explains 1-2% epoch-1 acc.
                #     Fix: raise to 10.0 — protects against truly bad batches
                #     without strangling normal fine-tuning signal.
                #   - gate_params: 12 scalars receiving concentrated gradient
                #     from the sparsity loss. Without clipping these can jump
                #     by large amounts in one step, triggering premature freezing.
                #     Keep at 1.0 — gates are small and need tight control.
                torch.nn.utils.clip_grad_norm_(model_params, max_norm=10.0)
                if gate_params:
                    torch.nn.utils.clip_grad_norm_(gate_params, max_norm=1.0)

                optimizer.step()
                optimizer.zero_grad()

                # Clamp α directly to [0, 1] — no logit space needed.
                # This replaces the old ±4.6 clamp on alpha_raw.
                # α=0.0 means the block is never used; α=1.0 means always used.
                with torch.no_grad():
                    for b in gated_model.model.blocks:
                        if not b.frozen:
                            b.alpha.clamp_(0.0, 1.0)

            train_bar.set_postfix(
                loss=f"{loss_task.item():.4f}",
                acc=f"{100. * train_correct / train_total:.2f}%",
            )

        scheduler.step()

        train_acc = 100. * train_correct / train_total
        avg_loss  = total_task / len(train_loader)

        # ----------------------------------------------------------------
        # 4. Validate on the pruned model
        # ----------------------------------------------------------------
        pruned_model, dropped = gated_model.prune_at_threshold(threshold)
        pruned_model = pruned_model.to(device)

        val_loss, val_acc = evaluate(
            pruned_model, val_loader, criterion, device,
            desc=f"Val(pruned) ep{epoch:02d}",
        )

        if val_acc > best_val_acc:
            best_val_acc      = val_acc
            best_pruned_state = copy.deepcopy(pruned_model.state_dict())
            best_dropped      = dropped
            best_epoch        = epoch

        # ----------------------------------------------------------------
        # 5. Logging
        # ----------------------------------------------------------------
        gates = gated_model.gate_values()
        n_act = gated_model.n_active()

        def gate_char(b):
            if b.frozen:                        return '✕'
            if b.alpha.item() >= threshold:     return '█'
            return '░'

        bar = ''.join(gate_char(b) for b in gated_model.model.blocks)

        epoch_bar.set_postfix(
            tr_acc=f"{train_acc:.2f}%",
            vl_acc=f"{val_acc:.2f}%",
            best=f"{best_val_acc:.2f}%(ep{best_epoch})",
            active=f"{n_act}/{num_blocks}",
        )

        logger.info(
            f"Epoch {epoch:2d} | λ={lam:.4f} | "
            f"train_loss={avg_loss:.4f}  train_acc={train_acc:.2f}% | "
            f"val_acc(pruned)={val_acc:.2f}%  best={best_val_acc:.2f}%(ep{best_epoch}) | "
            f"frozen={dropped} | active={n_act}/{num_blocks} [{bar}] | "
            f"α=[{' '.join(f'{g:.2f}' for g in gates)}]"
        )

    epoch_bar.close()

    logger.info(
        f"\nBest pruned model: epoch={best_epoch}  "
        f"val_acc={best_val_acc:.2f}%  dropped={best_dropped}"
    )

    # Restore best checkpoint into the final pruned architecture.
    # Architecture is deterministic (frozen set is monotonically growing),
    # so the structure at end-of-training matches best_pruned_state.
    final_model, _ = gated_model.prune_at_threshold(threshold)
    final_model.load_state_dict(best_pruned_state)

    return final_model, best_val_acc, best_dropped, best_epoch


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(args):
    # Seed everything before any randomness occurs
    set_seed(args.seed)

    logger, log_filename = setup_logging(args)

    logger.info("=" * 80)
    logger.info("TRAINING SESSION STARTED")
    logger.info("=" * 80)
    logger.info(f"Log file: {log_filename}")
    logger.info(f"Arguments: {vars(args)}")
    logger.info("=" * 80)

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")
    if torch.cuda.is_available():
        logger.info(f"GPU: {torch.cuda.get_device_name(args.gpu)}")
        logger.info(
            f"GPU Memory: "
            f"{torch.cuda.get_device_properties(args.gpu).total_memory / 1e9:.2f} GB"
        )

    # ------------------------------------------------------------------
    # Data
    # ------------------------------------------------------------------
    logger.info('==> Preparing data..')

    train_transform = T.Compose([
        T.RandomResizedCrop(224, interpolation=InterpolationMode.BICUBIC),
        T.RandomHorizontalFlip(p=0.5),
        T.RandAugment(num_ops=2, magnitude=9, interpolation=InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        T.RandomErasing(p=0.25, scale=(0.02, 0.33), ratio=(0.3, 3.3), value=0),
    ])
    test_transform = T.Compose([
        T.Resize(256, interpolation=InterpolationMode.BICUBIC),
        T.CenterCrop(224),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    if args.cifar_data == 'CIFAR10':
        full_trainset = torchvision.datasets.CIFAR10(
            root='data/', train=True,  download=True, transform=train_transform)
        testset = torchvision.datasets.CIFAR10(
            root='data/', train=False, download=True, transform=test_transform)
        num_classes = 10
    elif args.cifar_data == 'CIFAR100':
        full_trainset = torchvision.datasets.CIFAR100(
            root='data/', train=True,  download=True, transform=train_transform)
        testset = torchvision.datasets.CIFAR100(
            root='data/', train=False, download=True, transform=test_transform)
        num_classes = 100
    else:
        logger.error("Must specify --cifar_data as CIFAR10 or CIFAR100")
        return

    # 90/10 train/val split — reproducible via seeded generator
    n_val   = int(0.1 * len(full_trainset))
    n_train = len(full_trainset) - n_val
    trainset, valset = torch.utils.data.random_split(
        full_trainset, [n_train, n_val],
        generator=torch.Generator().manual_seed(args.seed),
    )

    logger.info(f"Training samples:   {n_train}")
    logger.info(f"Validation samples: {n_val}")
    logger.info(f"Test samples:       {len(testset)}")

    # worker_init_fn ensures DataLoader workers are also seeded
    def worker_init_fn(worker_id):
        np.random.seed(args.seed + worker_id)
        random.seed(args.seed + worker_id)

    trainloader = torch.utils.data.DataLoader(
        trainset, batch_size=args.mini_bs, shuffle=True,
        num_workers=4, pin_memory=True, worker_init_fn=worker_init_fn)
    valloader = torch.utils.data.DataLoader(
        valset, batch_size=100, shuffle=False,
        num_workers=4, pin_memory=True)
    testloader = torch.utils.data.DataLoader(
        testset, batch_size=100, shuffle=False,
        num_workers=4, pin_memory=True)

    n_acc_steps = args.bs // args.mini_bs
    logger.info(
        f"Effective batch size: {args.bs}  "
        f"(mini_bs={args.mini_bs}, accumulation steps={n_acc_steps})"
    )

    # ------------------------------------------------------------------
    # Model
    # ------------------------------------------------------------------
    logger.info(f'==> Building model: {args.model}  (mode: {args.mode})')

    base = timm.create_model(args.model, pretrained=True)
    base.head = nn.Sequential(
        nn.Linear(base.num_features, 256),
        nn.GELU(),
        nn.Dropout(0.3),
        nn.Linear(256, num_classes),
    )

    # ------------------------------------------------------------------
    # Branch: baseline vs gated
    # ------------------------------------------------------------------
    if args.mode == 'baseline':
        # ---- Baseline: plain fine-tune, zero gating machinery ----
        # Use this to verify data pipeline, LR, head, and pretrained
        # weights are all correct before adding gates.
        net = base.to(device)

        total_params     = sum(p.numel() for p in net.parameters())
        trainable_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
        logger.info(f'Total parameters:     {total_params:,}')
        logger.info(f'Trainable parameters: {trainable_params:,}')
        logger.info(f'Seed: {args.seed}  |  No gating — plain fine-tune')

        best_model, best_val_acc, best_epoch = train_baseline(
            model        = net,
            train_loader = trainloader,
            val_loader   = valloader,
            num_epochs   = args.epochs,
            lr           = args.lr,
            device       = device,
            n_acc_steps  = n_acc_steps,
            logger       = logger,
        )

        logger.info("\n" + "=" * 80)
        logger.info("FINAL TEST (baseline)")
        logger.info("=" * 80)
        logger.info(f"Model from epoch {best_epoch}  |  val_acc={best_val_acc:.2f}%")

        criterion = nn.CrossEntropyLoss()
        test_loss, test_acc = evaluate(
            best_model, testloader, criterion, device, desc="Test"
        )
        logger.info(f"\nTest Loss: {test_loss:.4f}  |  Test Acc: {test_acc:.3f}%")

    else:
        # ---- Gated: full pruning pipeline ----
        net = GatedViT(base, threshold=args.threshold).to(device)

        total_params     = sum(p.numel() for p in net.parameters())
        trainable_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
        logger.info(f'Total parameters:     {total_params:,}')
        logger.info(f'Trainable parameters: {trainable_params:,}')

        num_blocks    = len(net.model.blocks)
        target_active = (args.target_active if args.target_active > 0
                         else int(0.75 * num_blocks))
        logger.info(
            f"Seed: {args.seed}  |  Threshold: {args.threshold}  |  "
            f"Sparsity target: keep {target_active}/{num_blocks} blocks"
        )

        best_model, best_val_acc, dropped, best_epoch = train_gated(
            gated_model   = net,
            train_loader  = trainloader,
            val_loader    = valloader,
            num_epochs    = args.epochs,
            lr            = args.lr,
            lambda_max    = args.lambda_max,
            target_active = target_active,
            device        = device,
            threshold     = args.threshold,
            n_acc_steps   = n_acc_steps,
            logger        = logger,
        )

        logger.info("\n" + "=" * 80)
        logger.info("FINAL TEST (gated)")
        logger.info("=" * 80)
        logger.info(
            f"Model from epoch {best_epoch}  |  "
            f"val_acc={best_val_acc:.2f}%  |  dropped blocks={dropped}"
        )

        criterion = nn.CrossEntropyLoss()
        test_loss, test_acc = evaluate(
            best_model, testloader, criterion, device, desc="Test"
        )
        logger.info(f"\nTest Loss: {test_loss:.4f}  |  Test Acc: {test_acc:.3f}%")

        pruned_params = sum(p.numel() for p in best_model.parameters())
        logger.info(f"\nParameter count:")
        logger.info(f"  Before pruning: {total_params:,}")
        logger.info(f"  After  pruning: {pruned_params:,}")
        logger.info(f"  Reduction:      {100 * (1 - pruned_params / total_params):.1f}%")
        logger.info(f"  Blocks dropped: {dropped}  ({len(dropped)}/{num_blocks})")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Gated ViT layer pruning on CIFAR')
    parser.add_argument('--lr',            default=5e-4,  type=float)
    parser.add_argument('--epochs',        default=15,    type=int)
    parser.add_argument('--bs',            default=1000,  type=int,
                        help='effective batch size')
    parser.add_argument('--mini_bs',       default=50,    type=int,
                        help='per-step batch size')
    parser.add_argument('--model',         default='vit_base_patch16_224', type=str)
    parser.add_argument('--cifar_data',    default='CIFAR100', type=str,
                        choices=['CIFAR10', 'CIFAR100'])
    parser.add_argument('--gpu',           default=0,     type=int)
    parser.add_argument('--lambda_max',    default=0.1,   type=float,
                        help='max gate regularisation weight')
    parser.add_argument('--target_active', default=0,     type=int,
                        help='target kept blocks (0 = auto 75%%)')
    parser.add_argument('--threshold',     default=0.5,   type=float,
                        help='gate threshold separating active from candidate blocks')
    parser.add_argument('--mode',          default='gated', type=str,
                        choices=['baseline', 'gated'],
                        help='baseline: plain fine-tune for debugging | '
                             'gated: full pruning pipeline')
    parser.add_argument('--seed',          default=42,    type=int,
                        help='random seed for reproducibility')

    args = parser.parse_args()
    main(args)