#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from model import TGSR


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run TGSR on one LR image.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--scale", type=int, default=4, choices=(2, 3, 4))
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def load_image(path: Path) -> torch.Tensor:
    image = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0)


def save_image(tensor: torch.Tensor, path: Path) -> None:
    image = tensor.squeeze(0).clamp(0, 1).permute(1, 2, 0).cpu().numpy()
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.round(image * 255.0).astype(np.uint8)).save(path)


def load_checkpoint(model: torch.nn.Module, path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"TGSR checkpoint not found: {path}. Supply a trained checkpoint for this scale.")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    state_dict = checkpoint.get("state_dict", checkpoint.get("model", checkpoint))
    state_dict = {key.removeprefix("module."): value for key, value in state_dict.items()}
    model.load_state_dict(state_dict, strict=True)


def load_model(checkpoint: Path, scale: int, device_name: str) -> TGSR:
    device = torch.device("cpu" if device_name == "cuda" and not torch.cuda.is_available() else device_name)
    model = TGSR(upscale=scale)
    load_checkpoint(model, checkpoint)
    return model.to(device).eval()


@torch.inference_mode()
def reconstruct(model: TGSR, lr: torch.Tensor) -> torch.Tensor:
    height, width = lr.shape[-2:]
    pad_h = max(0, 32 - height)
    pad_w = max(0, 32 - width)
    if pad_h or pad_w:
        lr = F.pad(lr, (0, pad_w, 0, pad_h), mode="replicate")

    sr = model(lr)[..., : height * model.scale, : width * model.scale]
    if not torch.isfinite(sr).all():
        raise ValueError("Model produced non-finite pixels. Check the checkpoint and input.")
    return sr


def main() -> None:
    args = parse_args()
    model = load_model(args.checkpoint, args.scale, args.device)
    lr = load_image(args.input).to(next(model.parameters()).device)
    sr = reconstruct(model, lr)
    save_image(sr, args.output)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
