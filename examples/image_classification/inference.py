import torch
import timm
import numpy as np

# (Assume wrap_vit_with_alpha_gates and AlphaGatedBlock are imported from your main script)
from entropy import wrap_vit_with_alpha_gates

@torch.no_grad()
def benchmark_compressed_model(
    checkpoint_path: str,
    arch: str = "vit_large_patch16_224",
    num_classes: int = 100,
    device: str = "cuda:0",
    batch_size: int = 64,
    image_size: int = 224
):
    device = torch.device(device)
    print(f"Loading checkpoint: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location=device)
    
    # ── 1. Load the "Bloated" Model ──────────────────────────────────────────
    # We must recreate the exact Phase 2 architecture to absorb the state_dict
    model = timm.create_model(arch, pretrained=False, num_classes=num_classes)
    model = wrap_vit_with_alpha_gates(model, init_alpha=0.9)
    model.to(device)
    model.load_state_dict(ckpt["model_state"])
    print(f"(val_acc={ckpt.get('val_acc', '?'):.2f}%)")
    
    # ── 2. Extract the Compressed Subnetwork ─────────────────────────────────
    drop_history = ckpt.get("drop_history", [])
    dropped_indices = {item[1] for item in drop_history}
    total_layers = len(model.blocks)
    
    active_blocks = []
    for i in range(total_layers):
        if i not in dropped_indices:
            # Strip the AlphaGatedBlock wrapper entirely!
            # We just want the raw Transformer block underneath.
            clean_block = model.blocks[i].block
            active_blocks.append(clean_block)
            
    # Overwrite the blocks sequential with ONLY the surviving, clean blocks
    model.blocks = torch.nn.Sequential(*active_blocks)
    model.eval()
    
    kept_count = len(active_blocks)
    print(f"Extraction complete: Kept {kept_count}/{total_layers} layers.")
    
    # ── 3. Measure Memory Footprint ──────────────────────────────────────────
    # Static Parameter Size
    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    param_mb = param_bytes / (1024 ** 2)
    print(f"Compressed Model Size: {param_mb:.2f} MB")
    
    # Peak VRAM Usage
    dummy_input = torch.randn(batch_size, 3, image_size, image_size, device=device)
    torch.cuda.reset_peak_memory_stats(device)
    _ = model(dummy_input)
    peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    print(f"Peak Forward VRAM (Batch Size {batch_size}): {peak_vram_mb:.2f} MB")
    
    # ── 4. Measure Inference Latency ─────────────────────────────────────────
    # Warmup
    for _ in range(20):
        _ = model(dummy_input)
        
    torch.cuda.synchronize()
    
    # Benchmark
    iterations = 100
    starter = torch.cuda.Event(enable_timing=True)
    ender = torch.cuda.Event(enable_timing=True)
    times = []
    
    for _ in range(iterations):
        starter.record()
        _ = model(dummy_input)
        ender.record()
        torch.cuda.synchronize()
        times.append(starter.elapsed_time(ender))
        
    avg_latency = np.mean(times)
    std_latency = np.std(times)
    fps = (1000.0 / avg_latency) * batch_size
    
    print("-" * 50)
    print("Inference Benchmarks:")
    print(f"Average Latency : {avg_latency:.2f} ms ± {std_latency:.2f} ms")
    print(f"Throughput      : {fps:.2f} Images/Sec")
    print("-" * 50)
    
    return model

if __name__ == "__main__":
    # Point this to your Phase 2 saved checkpoint
    benchmark_compressed_model(
        checkpoint_path="/home/gourish/work/ishan/fast-differential-privacy/examples/image_classification/checkpoints/phase1_entropy_base_best.pt",
        arch="vit_base_patch16_224"
    )