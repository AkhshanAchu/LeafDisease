import time
import torch


def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total Parameters: {total:,}")
    print(f"Trainable Parameters: {trainable:,}")
    return total, trainable


def measure_runtime(model, device="cpu", runs=100):
    model.to(device)
    model.eval()
    dummy = torch.randn(1, 3, 224, 224).to(device)

    for _ in range(10):
        _ = model(dummy)

    if device == "cuda":
        torch.cuda.synchronize()

    start = time.time()
    for _ in range(runs):
        _ = model(dummy)
    if device == "cuda":
        torch.cuda.synchronize()
    end = time.time()

    avg_time = (end - start) / runs
    print(f"\nDevice: {device}")
    print(f"Avg inference time: {avg_time * 1000:.3f} ms")
    print(f"FPS: {1 / avg_time:.2f}")
    return avg_time
