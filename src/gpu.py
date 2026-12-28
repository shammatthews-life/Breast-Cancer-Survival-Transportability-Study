from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class GPUStatus:
    available: bool
    device: str
    backend: str
    message: str


def gpu_status() -> GPUStatus:
    try:
        import torch
        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            return GPUStatus(
                available=True,
                device=name,
                backend="torch-cuda",
                message=f"CUDA available: {name}",
            )
        return GPUStatus(
            available=False,
            device="CPU",
            backend="torch-cpu",
            message="PyTorch installed but CUDA is unavailable",
        )
    except ImportError:
        return GPUStatus(
            available=False,
            device="CPU",
            backend="cpu",
            message="PyTorch is not installed",
        )


def gpu_standard_scale(
    train_array: np.ndarray,
    test_array: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    status = gpu_status()
    if not status.available:
        raise RuntimeError("GPU standard scaling requested but CUDA is unavailable")

    import torch
    train = torch.as_tensor(
        train_array,
        dtype=torch.float32,
        device="cuda",
    )
    test = torch.as_tensor(
        test_array,
        dtype=torch.float32,
        device="cuda",
    )
    mean = train.mean(dim=0, keepdim=True)
    std = train.std(dim=0, unbiased=False, keepdim=True)
    std = torch.where(std > 1e-8, std, torch.ones_like(std))
    train_scaled = ((train - mean) / std).cpu().numpy()
    test_scaled = ((test - mean) / std).cpu().numpy()
    return train_scaled, test_scaled
