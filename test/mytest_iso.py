"""Evaluate isotropic SR or run the Urban100 assignment analysis."""
import argparse
import csv
from itertools import combinations
import re
import warnings
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps
import torch
import torch.nn.functional as F

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from inference import load_image, load_model, reconstruct


def degrade(hr, scale, sigma, noise=0, seed=0):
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
    if noise:
        rng = torch.Generator().manual_seed(seed)
        lr = lr + torch.randn(lr.shape, generator=rng).to(lr) * (noise / 255)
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


def assignment(model, lr):
    """Return a hard map plus the distribution and state vectors used for JSD."""
    tde = model.tde(lr, tau=model.assignment_temperature)
    labels = tde['group'][0].reshape(tde['hw']).cpu().numpy()
    states = F.normalize(tde['states'][0].double(), dim=-1).cpu().numpy()
    hist = np.bincount(labels.ravel(), minlength=len(states)) / labels.size
    return labels, (hist, states)


def aligned_jsd(left, right):
    from scipy.optimize import linear_sum_assignment
    from scipy.special import rel_entr

    p, a = left
    q, b = right
    rows, cols = linear_sum_assignment(a @ b.T, maximize=True)
    p, q = p[rows], q[cols]
    average = (p + q) / 2
    return float((rel_entr(p, average) + rel_entr(q, average)).sum() / (2 * math.log(2)))


def nmi(left, right):
    """Geometric normalization, independent of the numeric label IDs."""
    from scipy.special import xlogy

    def entropy(counts):
        p = counts / counts.sum()
        return -xlogy(p, p).sum()

    _, a = np.unique(left.ravel(), return_inverse=True)
    _, b = np.unique(right.ravel(), return_inverse=True)
    rows, cols = a.max() + 1, b.max() + 1
    joint = np.bincount(a * cols + b, minlength=rows * cols).reshape(rows, cols)
    hx, hy = entropy(joint.sum(1)), entropy(joint.sum(0))
    if hx == 0 or hy == 0:
        return 0.0
    return float((hx + hy - entropy(joint)) / math.sqrt(hx * hy))


def rgb(lr):
    return Image.fromarray(lr[0].clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).cpu().numpy())


def local_case(base, seed):
    """Four full-image LR variants, composed by quadrant for the assignment test."""
    image = rgb(base)
    w, h = image.size
    gt = (np.arange(h)[:, None] >= h//2) * 2 + (np.arange(w)[None, :] >= w//2)
    combined = np.empty((h, w, 3), dtype=np.uint8)
    for i, (radius, noise) in enumerate(((0.45, 0), (1.75, 0), (1.15, 8), (0, 10))):
        view = image.filter(ImageFilter.GaussianBlur(radius)) if radius else image
        pixels = np.array(view)
        if noise:
            generator = torch.Generator().manual_seed(seed + i)
            e = torch.randn((3, h, w), generator=generator).permute(1, 2, 0).numpy()
            pixels = np.clip(np.rint(pixels + noise * e), 0, 255).astype(np.uint8)
        combined[gt == i] = pixels[gt == i]
    edges = np.asarray(Image.fromarray(combined).convert('L').filter(ImageFilter.FIND_EDGES))
    edge_map = edges >= np.quantile(edges, .75, method='lower')
    lr = torch.from_numpy(combined).permute(2, 0, 1).unsqueeze(0).to(base) / 255
    return lr, gt, edge_map


def color_map(labels):
    palette = np.array([[78, 112, 170], [226, 137, 78], [73, 164, 111], [196, 76, 79],
                        [157, 103, 180], [126, 164, 230], [243, 191, 91], [100, 181, 187],
                        [209, 121, 158], [119, 110, 102], [96, 133, 56], [146, 142, 193],
                        [225, 85, 43], [57, 86, 115], [180, 182, 100], [124, 201, 155]], dtype=np.uint8)
    return Image.fromarray(palette[labels])


def render_panels(rows, output):
    canvas = Image.new('RGB', (4*324+28, 3*272), 'white')
    draw = ImageDraw.Draw(canvas)
    for row, panels in enumerate(rows):
        draw.text((4, row*272+112), 'abc'[row], fill='black')
        for col, (panel, label) in enumerate(panels):
            x, y = 26+324*col, row*272
            parts = panel if isinstance(panel, tuple) else (panel,)
            height = 240 // len(parts)
            for j, im in enumerate(parts):
                tile = ImageOps.contain(im, (320, height), Image.Resampling.NEAREST)
                canvas.paste(tile, (x+(320-tile.width)//2, y+j*height+(height-tile.height)//2))
            draw.text((x+160, y+252), label, fill='black', anchor='mm')
    canvas.save(output / 'controlled_assignment_analysis.png')
    canvas.save(output / 'controlled_assignment_analysis.pdf', resolution=150, quality=100)


@torch.inference_mode()
def controlled_analysis(model, paths, device, scale, output):
    """Section 4.5.2. One score per image, with all unordered content pairs."""
    by_id = {}
    for path in paths:
        match = re.search(r'(?:img|image)_?(\d+)', path.stem, re.I)
        if match:
            by_id[int(match[1])] = path
    if len(paths) != 100 or set(by_id) != set(range(1, 101)):
        raise ValueError('Expected exactly Urban100 images img_001 through img_100.')
    if model.training:
        raise ValueError('Assignment analysis requires model.eval().')
    fixed, results, examples = [], [], {}
    single_state_maps = 0
    for number, path in sorted(by_id.items()):
        hr = load_image(path).to(device)
        h, w = hr.shape[-2:]
        hr = hr[..., :h-h%scale, :w-w%scale]
        cases = [degrade(hr, scale, 1.2), degrade(hr, scale, 3.6),
                 degrade(hr, scale, 2.4, noise=10, seed=100+number)]
        maps, distributions = zip(*(assignment(model, lr) for lr in cases))
        d_deg = np.mean([aligned_jsd(a, b) for a, b in combinations(distributions, 2)])
        common = degrade(hr, scale, 2.4)
        labels, distribution = assignment(model, common)
        fixed.append(distribution)
        base = degrade(hr, scale, 0)
        local, gt, edges = local_case(base, 300+number)
        predicted, _ = assignment(model, local)
        single_state_maps += sum(int(a.min() == a.max()) for a in (*maps, labels, predicted))
        ng, ne = nmi(predicted, gt), nmi(predicted, edges)
        results.append([path.name, d_deg, 0., ng, ne])
        if number in (32, 80, 9, 28):
            examples[number] = ((rgb(common), color_map(labels)), f'image_{number:03d}, sigma=2.4')
        if number == 32:
            first = [(rgb(base), 'image_032')] + list(zip(
                map(color_map, maps), ['sigma=1.2', 'sigma=3.6', 'sigma=2.4, noise=10']))
            last = [(rgb(local), 'image_032'), (color_map(gt), 'GT map'),
                    (color_map(predicted), f'Assignments (NMI={ng:.4f})'),
                    (Image.fromarray(~edges), f'Edge map (NMI={ne:.4f})')]
    if single_state_maps:
        warnings.warn(f'{single_state_maps} of {5*len(paths)} assignment maps use only one '
                      'state. Check the weights. NMI for a constant map is set to zero.')
    for i, j in combinations(range(len(fixed)), 2):
        divergence = aligned_jsd(fixed[i], fixed[j])
        results[i][2] += divergence / 99
        results[j][2] += divergence / 99
    output.mkdir(parents=True, exist_ok=True)
    columns = ['D_deg', 'D_content', 'NMI_GT', 'NMI_edge']
    with (output / 'assignments.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['image'] + columns)
        writer.writerows(results)
    metrics = np.array([row[1:] for row in results])
    means = metrics.mean(0)
    for label, avg, sd in zip(columns, means, metrics.std(0, ddof=1)):
        print(f'{label}: mean={avg:.6f} SD={sd:.6f}')
    for i in (0, 2):
        ratio = means[i] / means[i+1] if means[i+1] > 0 else 'undefined'
        print(f'{columns[i]}/{columns[i+1]}: {ratio}')
    render_panels([first, [examples[i] for i in (32, 80, 9, 28)], last], output)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--hr", type=Path, default=Path("datasets/Set5/HR"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--scale", type=int, choices=(2, 3, 4), default=4)
    parser.add_argument("--sigmas", nargs="+", type=float, default=[0, 1.2, 2.4, 3.6])
    parser.add_argument('--controlled-output', type=Path, help='Run Fig. 8 / Table 7 on Urban100')
    args = parser.parse_args()
    if any(s < 0 or not math.isfinite(s) for s in args.sigmas):
        parser.error("blur widths must be finite and non-negative")
    paths = sorted(p for p in args.hr.glob("*") if p.is_file() and p.suffix.lower() in {".png", ".bmp", ".jpg", ".jpeg"})
    if not paths:
        parser.error(f"No HR images found in {args.hr}")
    model = load_model(args.checkpoint, args.scale, args.device)
    device = next(model.parameters()).device
    if args.controlled_output:
        controlled_analysis(model, paths, device, args.scale, args.controlled_output)
        return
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
