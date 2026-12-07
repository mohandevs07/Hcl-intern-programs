"""Program 45: Compare CNN and Vision Transformer inference.
Uses pretrained ResNet18 (CNN) and ViT-B/16 from torchvision.
No separate image dataset is needed: the goal here is inference latency,
so a reproducible batch of random 224x224 input tensors is used.
Pretrained weights download automatically on first run.
Run: python 45_vit_vs_cnn_inference.py
"""
import time
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torchvision.models import (
    resnet18, ResNet18_Weights,
    vit_b_16, ViT_B_16_Weights,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
WARMUP = 5
RUNS = 30
Path("results").mkdir(exist_ok=True)

def count_parameters(model):
    return sum(p.numel() for p in model.parameters())

def benchmark(model, x):
    model.eval()
    with torch.inference_mode():
        for _ in range(WARMUP):
            _ = model(x)
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(RUNS):
            _ = model(x)
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
    return (elapsed / RUNS) * 1000

def main():
    print(f"Device: {DEVICE}")
    print("Loading pretrained CNN (ResNet18)...")
    cnn_weights = ResNet18_Weights.DEFAULT
    cnn = resnet18(weights=cnn_weights).to(DEVICE)

    print("Loading pretrained Vision Transformer (ViT-B/16)...")
    vit_weights = ViT_B_16_Weights.DEFAULT
    vit = vit_b_16(weights=vit_weights).to(DEVICE)

    # Batch size 1 keeps memory use modest.
    sample = torch.rand(1, 3, 224, 224, device=DEVICE)

    cnn_ms = benchmark(cnn, sample)
    vit_ms = benchmark(vit, sample)

    results = {
        "ResNet18 (CNN)": {
            "latency_ms": cnn_ms,
            "parameters_m": count_parameters(cnn) / 1_000_000,
        },
        "ViT-B/16": {
            "latency_ms": vit_ms,
            "parameters_m": count_parameters(vit) / 1_000_000,
        },
    }

    print("\nINFERENCE COMPARISON")
    print("-" * 55)
    for name, values in results.items():
        print(f"{name:18s} | {values['latency_ms']:8.2f} ms/image "
              f"| {values['parameters_m']:.2f} million parameters")
    print("\nNote: timings depend on your CPU/GPU, drivers, and background load.")
    print("This experiment compares latency and model size, not classification accuracy.")

    names = list(results.keys())
    latencies = [results[n]["latency_ms"] for n in names]
    plt.figure(figsize=(7, 4))
    plt.bar(names, latencies)
    plt.ylabel("Average inference time (ms/image)")
    plt.title(f"CNN vs ViT Inference Latency ({DEVICE})")
    plt.tight_layout()
    plt.savefig("results/vit_vs_cnn_latency.png")
    print("\nSaved: results/vit_vs_cnn_latency.png")

    with open("results/vit_vs_cnn_metrics.txt", "w", encoding="utf-8") as f:
        for name, values in results.items():
            f.write(f"{name}: {values['latency_ms']:.3f} ms/image, "
                    f"{values['parameters_m']:.3f} million parameters\n")
        f.write(f"Device: {DEVICE}\n")
    print("Saved: results/vit_vs_cnn_metrics.txt")

if __name__ == "__main__":
    main()
