"""Evaluate the existing isotropic blur sweep on a directory of HR images."""
import argparse
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from inference import load_image, load_model, reconstruct


def degrade(hr, scale, sigma):
    """Apply reflection-padded Gaussian blur and antialiased bicubic downsampling."""
    if min(hr.shape[-2:]) < 2 * scale + 11:
        raise ValueError("HR image too small for cropped SSIM at this scale.")
    if sigma > 0:
        axis = torch.arange(-10, 11, device=hr.device, dtype=hr.dtype)
        gaussian = torch.exp(-0.5 * (axis / sigma).square())
        gaussian = gaussian / gaussian.sum()
        kernel = torch.outer(gaussian, gaussian).expand(3, 1, 21, 21)
        hr = F.conv2d(F.pad(hr, (10,) * 4, mode="reflect"), kernel, groups=3)
    h, w = hr.shape[-2:]
    lr = F.interpolate(hr, size=(h // scale, w // scale), mode="bicubic",
                       align_corners=False, antialias=True)
    return lr.clamp(0, 1).mul(255).round().div(255)


def scores(sr, hr, scale):
    """Compute per-image PSNR and valid-window SSIM on cropped 8-bit luminance."""
    if sr.shape != hr.shape or min(hr.shape[-2:]) < 2 * scale + 11:
        raise ValueError("Expected matching images with at least 11 pixels per side after cropping.")
    rgb = torch.cat([sr, hr]).clamp(0, 1).mul(255).round().double()
    weights = rgb.new_tensor([65.738, 129.057, 25.064]) / 256
    y = (rgb * weights.view(1, 3, 1, 1)).sum(1, keepdim=True) + 16
    x, ref = y[:, :, scale:-scale, scale:-scale].chunk(2)
    mse = (x - ref).square().mean()
    psnr = 10 * torch.log10(255 ** 2 / mse)

    axis = torch.arange(-5, 6, device=y.device, dtype=y.dtype)
    g = torch.softmax(-0.5 * (axis / 1.5).square(), dim=0)
    window = torch.outer(g, g).view(1, 1, 11, 11)
    moments = torch.cat([x, ref, x.square(), ref.square(), x * ref])
    mx, my, xx, yy, xy = F.conv2d(moments, window).chunk(5)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    luminance = (2 * mx * my + c1) / (mx.square() + my.square() + c1)
    contrast = (2 * (xy - mx * my) + c2) / (xx - mx.square() + yy - my.square() + c2)
    return psnr.item(), (luminance * contrast).mean().item()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--hr", type=Path, default=Path("datasets/Set5/HR"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--scale", type=int, choices=(2, 3, 4), default=4)
    parser.add_argument("--sigmas", nargs="+", type=float, default=[0, 1.2, 2.4, 3.6])
    args = parser.parse_args()
    if any(s < 0 or not math.isfinite(s) for s in args.sigmas):
        parser.error("blur widths must be finite and non-negative")
    paths = sorted(p for p in args.hr.glob("*") if p.is_file() and p.suffix.lower() in {".png", ".bmp", ".jpg", ".jpeg"})
    if not paths:
        parser.error(f"No HR images found in {args.hr}")
    model = load_model(args.checkpoint, args.scale, args.device)
    device = next(model.parameters()).device
    for sigma in args.sigmas:
        total_psnr = total_ssim = 0.0
        for path in paths:
            hr = load_image(path).to(device)
            h, w = hr.shape[-2:]
            hr = hr[..., :h - h % args.scale, :w - w % args.scale]
            lr = degrade(hr, args.scale, sigma)
            sr = reconstruct(model, lr)
            psnr, ssim = scores(sr, hr, args.scale)
            total_psnr += psnr
            total_ssim += ssim
        count = len(paths)
        print(f"sigma={sigma:g} images={count} PSNR={total_psnr / count:.4f} SSIM={total_ssim / count:.6f}")


if __name__ == "__main__":
    main()
