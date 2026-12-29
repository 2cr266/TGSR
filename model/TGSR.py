"""TGSR inference using deterministic hard state assignments."""
import math

import torch
from torch import nn
import torch.nn.functional as F
from torch.nn.init import trunc_normal_
from einops import rearrange


class TokenwiseDegradationEstimator(nn.Module):
    """Estimate descriptors, adaptive degradation states, and assignments once."""

    def __init__(self, in_chans=3, dim=96, num_states=16, hidden_dim=None):
        super().__init__()
        hidden_dim = dim if hidden_dim is None else hidden_dim
        self.num_states = num_states
        self.dim = dim

        def branch():
            return nn.Sequential(
                nn.Conv2d(in_chans, hidden_dim, 3, 1, 1),
                nn.GELU(),
                nn.Conv2d(hidden_dim, dim, 1, 1, 0),
            )

        self.lr_branch = branch()
        self.res2_branch = branch()
        self.res4_branch = branch()
        self.fuse = nn.Sequential(
            nn.Conv2d(dim * 3, dim, 1, 1, 0),
            nn.GELU(),
            nn.Conv2d(dim, dim, 3, 1, 1),
        )

        self.base_queries = nn.Parameter(torch.randn(num_states, dim) * 0.02)
        self.state_q = nn.Linear(dim, dim, bias=False)
        self.state_k = nn.Linear(dim, dim, bias=False)
        self.state_v = nn.Linear(dim, dim, bias=False)
        self.assignment_d = nn.Linear(dim, dim, bias=False)
        self.assignment_s = nn.Linear(dim, dim, bias=False)
        self.state_norm = nn.LayerNorm(dim)

    @staticmethod
    def residual_observation(x, scale):
        _, _, h, w = x.shape
        dh, dw = max(1, h // scale), max(1, w // scale)
        low = F.interpolate(x, size=(dh, dw), mode='bilinear', align_corners=False)
        up = F.interpolate(low, size=(h, w), mode='bilinear', align_corners=False)
        return x - up

    def extract_descriptors(self, lr):
        r2 = self.residual_observation(lr, 2)
        r4 = self.residual_observation(lr, 4)
        d_map = self.fuse(torch.cat([
            self.lr_branch(lr), self.res2_branch(r2), self.res4_branch(r4)
        ], dim=1))
        return rearrange(d_map, 'b c h w -> b (h w) c')

    def forward(self, lr, tau=1.0):
        if not math.isfinite(tau) or tau <= 0:
            raise ValueError("TDE temperature must be finite and positive.")
        h, w = lr.shape[-2:]
        descriptors = self.extract_descriptors(lr)
        queries = self.base_queries.unsqueeze(0).expand(lr.size(0), -1, -1)
        scores = self.state_q(queries) @ self.state_k(descriptors).transpose(1, 2)
        states = self.state_norm(
            queries + (scores / math.sqrt(self.dim)).softmax(-1) @ self.state_v(descriptors)
        )
        d = F.normalize(self.assignment_d(descriptors), dim=-1, eps=1e-6)
        p = F.normalize(self.assignment_s(states), dim=-1, eps=1e-6)
        logits = d @ p.transpose(1, 2)
        group = logits.argmax(-1)
        soft = (logits / tau).softmax(-1)  # Confidence for visualization only.
        assignments = F.one_hot(group, self.num_states).to(logits.dtype)
        return {
            'descriptors': descriptors, 'states': states,
            'descriptor_map': rearrange(descriptors, 'b (h w) c -> b c h w', h=h),
            'assignments': assignments, 'probabilities': soft,
            'assignment_logits': logits, 'group': group, 'hw': (h, w),
        }


@torch.no_grad()
def group_layout(group, num_states):
    """Pack nonempty (image, state) pairs once, sharing indices across DGABs."""
    batch = group.size(0)
    labels = group + torch.arange(batch, device=group.device)[:, None] * num_states
    order = labels.flatten().argsort()
    counts = torch.zeros(batch * num_states, device=group.device, dtype=torch.long)
    counts.scatter_add_(0, labels.flatten(), torch.ones_like(order))
    # Bucket similar lengths to avoid padding every group to the largest.
    buckets = {}
    offset = 0
    for count in counts.tolist():
        if count:
            buckets.setdefault((count - 1).bit_length(), []).append((offset, count))
            offset += count
    layout = []
    scatter_order = []
    for entries in buckets.values():
        width = max(count for _, count in entries)
        starts, lengths = group.new_tensor(entries).unbind(1)
        cols = torch.arange(width, device=group.device)[None, :]
        valid = cols < lengths[:, None]
        positions = starts[:, None] + cols
        indices = order[positions.masked_fill(~valid, 0)]
        keep = valid.flatten().nonzero(as_tuple=True)[0]
        scatter_order.append(indices.flatten().index_select(0, keep))
        layout.append((indices, valid[:, None, None, :], keep))
    return layout, torch.cat(scatter_order)


def multihead(q, k, v, heads, mask=None):
    q, k, v = (rearrange(t, 'b n (h d) -> b h n d', h=heads) for t in (q, k, v))
    # Limit temporary attention matrices on backends without fused SDPA.
    # Only split queries: every query still sees its entire valid group.
    limit = max(1, 16_777_216 // (q.size(0) * heads * k.size(2)))
    def attend(part):
        return F.scaled_dot_product_attention(part, k, v, attn_mask=mask)
    out = attend(q) if q.size(2) <= limit else torch.cat(
        [attend(part) for part in q.split(limit, dim=2)], dim=2)
    return rearrange(out, 'b h n d -> b n (h d)')


class IntraGroupSelfAttention(nn.Module):
    """Each attention row sees only keys of the same image and state."""
    def __init__(self, dim, qk_dim, heads):
        super().__init__()
        self.heads = heads
        self.to_q = nn.Linear(dim, qk_dim, bias=False)
        self.to_k = nn.Linear(dim, qk_dim, bias=False)
        self.to_v = nn.Linear(dim, dim, bias=False)

    def forward(self, x, layout):
        flat = x.flatten(0, 1)
        q, k, v = self.to_q(flat), self.to_k(flat), self.to_v(flat)
        buckets, scatter_order = layout
        pieces = []
        for indices, mask, keep in buckets:
            values = multihead(q[indices], k[indices], v[indices], self.heads, mask)
            pieces.append(values.flatten(0, 1).index_select(0, keep))
        out = torch.empty_like(v).index_copy_(0, scatter_order, torch.cat(pieces))
        return out.reshape_as(x)


class RestorationStateCrossAttention(nn.Module):
    def __init__(self, dim, qk_dim, heads):
        super().__init__()
        self.heads = heads
        self.to_q = nn.Linear(dim, qk_dim, bias=False)
        self.to_k = nn.Linear(dim, qk_dim, bias=False)
        self.to_v = nn.Linear(dim, dim, bias=False)

    def forward(self, x, states):
        return multihead(self.to_q(x), self.to_k(states), self.to_v(states), self.heads)


# Keep the previously exported class name for imports.
InterGroupCrossAttention = RestorationStateCrossAttention


class GroupedMultiAttention(nn.Module):
    def __init__(self, dim, qk_dim, mlp_dim, heads):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.igsa = IntraGroupSelfAttention(dim, qk_dim, heads)
        self.rsca = RestorationStateCrossAttention(dim, qk_dim, heads)
        self.state_weight = nn.Parameter(torch.ones(()))
        self.conv1x1 = nn.Conv2d(dim, dim, 1, bias=False)
        self.mlp = PreNorm(dim, ConvFFN(dim, mlp_dim))

    def forward(self, x, layout, states):
        h, w = x.shape[-2:]
        residual = x.flatten(2).transpose(1, 2)
        tokens = self.norm(residual)
        intra = self.igsa(tokens, layout)
        context = self.rsca(tokens, states)
        fused = (intra + self.state_weight * context).transpose(1, 2).reshape_as(x)
        tokens = residual + self.conv1x1(fused).flatten(2).transpose(1, 2)
        tokens = tokens + self.mlp(tokens, x_size=(h, w))
        return tokens.transpose(1, 2).reshape_as(x).contiguous()


def patch_divide(x, step, ps):
    """Crop image into patches.
    Args:
        x (Tensor): Input feature map of shape(b, c, h, w).
        step (int): Divide step.
        ps (int): Patch size.
    Returns:
        crop_x (Tensor): Cropped patches.
        nh (int): Number of patches along the horizontal direction.
        nw (int): Number of patches along the vertical direction.
    """
    b, c, h, w = x.size()
    if h == ps and w == ps:
        step = ps
    crop_x = []
    nh = 0
    for i in range(0, h + step - ps, step):
        top = i
        down = i + ps
        if down > h:
            top = h - ps
            down = h
        nh += 1
        for j in range(0, w + step - ps, step):
            left = j
            right = j + ps
            if right > w:
                left = w - ps
                right = w
            crop_x.append(x[:, :, top:down, left:right])
    nw = len(crop_x) // nh
    crop_x = torch.stack(crop_x, dim=0)  # (n, b, c, ps, ps)
    crop_x = crop_x.permute(1, 0, 2, 3, 4).contiguous()  # (b, n, c, ps, ps)
    return crop_x, nh, nw


def patch_reverse(crop_x, x, step, ps):
    """Reverse patches into image.
    Args:
        crop_x (Tensor): Cropped patches.
        x (Tensor): Feature map of shape(b, c, h, w).
        step (int): Divide step.
        ps (int): Patch size.
    Returns:
        output (Tensor): Reversed image.
    """
    b, c, h, w = x.size()
    output = torch.zeros_like(x)
    coverage = x.new_zeros((h, w))
    index = 0
    for i in range(0, h + step - ps, step):
        top = i
        down = i + ps
        if down > h:
            top = h - ps
            down = h
        for j in range(0, w + step - ps, step):
            left = j
            right = j + ps
            if right > w:
                left = w - ps
                right = w
            output[:, :, top:down, left:right] += crop_x[:, index]
            coverage[top:down, left:right] += 1
            index += 1
    return output / coverage


class PreNorm(nn.Module):
    """Normalization layer.
    Args:
        dim (int): Base channels.
        fn (Module): Module after normalization.
    """

    def __init__(self, dim, fn):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fn = fn

    def forward(self, x, **kwargs):
        return self.fn(self.norm(x), **kwargs)


class dwconv(nn.Module):
    def __init__(self, hidden_features, kernel_size=5):
        super(dwconv, self).__init__()
        self.depthwise_conv = nn.Sequential(
            nn.Conv2d(hidden_features, hidden_features, kernel_size=kernel_size, stride=1,
                      padding=(kernel_size - 1) // 2, dilation=1,
                      groups=hidden_features), nn.GELU())
        self.hidden_features = hidden_features

    def forward(self, x, x_size):
        x = x.transpose(1, 2).view(x.shape[0], self.hidden_features, x_size[0], x_size[1]).contiguous()  # b Ph*Pw c
        x = self.depthwise_conv(x)
        x = x.flatten(2).transpose(1, 2).contiguous()
        return x


class ConvFFN(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, kernel_size=5, act_layer=nn.GELU):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.dwconv = dwconv(hidden_features=hidden_features, kernel_size=kernel_size)
        self.fc2 = nn.Linear(hidden_features, out_features)

    def forward(self, x, x_size):
        x = self.fc1(x)
        x = self.act(x)
        x = x + self.dwconv(x, x_size)
        x = self.fc2(x)
        return x


class Attention(nn.Module):
    """Attention module.
    Args:
        dim (int): Base channels.
        heads (int): Head numbers.
        qk_dim (int): Channels of query and key.
    """

    def __init__(self, dim, heads, qk_dim):
        super().__init__()

        self.heads = heads
        self.dim = dim
        self.qk_dim = qk_dim

        self.to_q = nn.Linear(dim, qk_dim, bias=False)
        self.to_k = nn.Linear(dim, qk_dim, bias=False)
        self.to_v = nn.Linear(dim, dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x):
        q, k, v = self.to_q(x), self.to_k(x), self.to_v(x)

        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=self.heads), (q, k, v))

        out = F.scaled_dot_product_attention(q, k, v)
        out = rearrange(out, 'b h n d -> b n (h d)')
        return self.proj(out)


class LightweightWindowSelfAttention(nn.Module):
    """Attention module.
    Args:
        dim (int): Base channels.
        num (int): Number of blocks.
        qk_dim (int): Channels of query and key in Attention.
        mlp_dim (int): Channels of hidden mlp in Mlp.
        heads (int): Head numbers of Attention.
    """

    def __init__(self, dim, qk_dim, mlp_dim, heads=1):
        super().__init__()

        self.layer = nn.ModuleList([
            PreNorm(dim, Attention(dim, heads, qk_dim)),
            PreNorm(dim, ConvFFN(dim, mlp_dim))])

    def forward(self, x, ps):
        ps = min(ps, *x.shape[-2:])
        step = max(1, ps - 2)
        crop_x, nh, nw = patch_divide(x, step, ps)  # (b, n, c, ps, ps)
        b, n, c, ph, pw = crop_x.shape
        crop_x = rearrange(crop_x, 'b n c h w -> (b n) (h w) c')

        attn, ff = self.layer
        crop_x = attn(crop_x) + crop_x
        crop_x = rearrange(crop_x, '(b n) (h w) c  -> b n c h w', n=n, w=pw)

        x = patch_reverse(crop_x, x, step, ps)
        _, _, h, w = x.shape
        x = rearrange(x, 'b c h w-> b (h w) c')
        x = ff(x, x_size=(h, w)) + x
        x = rearrange(x, 'b (h w) c->b c h w', h=h)

        return x


class DegradationAwareGroupedAttentionBlock(nn.Module):
    def __init__(self, dim, qk_dim, mlp_dim, heads, patch_size):
        super().__init__()
        self.patch_size = patch_size
        self.grouped_attention = GroupedMultiAttention(dim, qk_dim, mlp_dim, heads)
        self.local_attention = LightweightWindowSelfAttention(dim, qk_dim, mlp_dim, heads)
        self.fusion = nn.Conv2d(dim, dim, 3, padding=1)

    def forward(self, x, layout, states):
        features = self.grouped_attention(x, layout, states)
        features = self.local_attention(features, self.patch_size)
        return x + self.fusion(features)


DGAB = DegradationAwareGroupedAttentionBlock


class DegradationAwareReconstruction(nn.Module):
    """Fig. 2. X is the shallow 3x3 feature. H_p projects the shared states."""
    def __init__(self, in_chans=3, upscale=4, dim=80, descriptor_dim=96,
                 qk_dim=64, heads=8, mlp_dim=240,
                 patch_sizes=(16, 20, 24, 28, 16, 20, 24, 28, 16, 20)):
        super().__init__()
        if upscale not in (1, 2, 3, 4):
            raise ValueError("upscale must be 1, 2, 3, or 4")
        if dim % heads or qk_dim % heads:
            raise ValueError("Feature and query widths must be divisible by heads.")
        self.first_conv = nn.Conv2d(in_chans, dim, 3, padding=1)
        self.state_proj = nn.Linear(descriptor_dim, dim)
        self.blocks = nn.ModuleList([
            DGAB(dim, qk_dim, mlp_dim, heads, size) for size in patch_sizes
        ])
        self.body_conv = nn.Conv2d(dim, dim, 3, padding=1)
        factors = (2, 2) if upscale == 4 else (() if upscale == 1 else (upscale,))
        layers = []
        for scale in factors:
            layers.extend([nn.Conv2d(dim, dim * scale ** 2, 3, padding=1),
                           nn.PixelShuffle(scale)])
        self.upsample = nn.Sequential(*layers)
        self.last_conv = nn.Conv2d(dim, in_chans, 3, padding=1)

    def forward(self, lr, tde):
        assignments, group = tde['assignments'], tde['group']
        layout = group_layout(group, assignments.size(-1))
        states = self.state_proj(tde['states'])
        shallow = self.first_conv(lr)
        x = shallow
        for block in self.blocks:
            x = block(x, layout, states)
        return self.last_conv(self.upsample(shallow + self.body_conv(x)))


class TGSR(nn.Module):
    def __init__(self, upscale=4, in_nc=3, num_states=16, assignment_temperature=1.0,
                 descriptor_dim=96, dim=80, qk_dim=64, heads=8, mlp_dim=240):
        super().__init__()
        if num_states < 1:
            raise ValueError("num_states must be positive")
        self.scale = upscale
        self.assignment_temperature = assignment_temperature
        self.tde = TokenwiseDegradationEstimator(in_nc, descriptor_dim, num_states)
        self.reconstruction = DegradationAwareReconstruction(
            in_nc, upscale, dim, descriptor_dim, qk_dim, heads, mlp_dim)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    @torch.inference_mode()
    def forward(self, lr, return_aux=False, return_vis=False):
        tde = self.tde(lr, tau=self.assignment_temperature)
        sr = self.reconstruction(lr, tde)
        if return_vis or return_aux:
            return sr, {'tde': tde}
        return sr

    @torch.inference_mode()
    def export_tde_visualization_inputs(self, lr, out_dir, prefix='tde', sample_idx=0):
        tde = self.tde(lr, tau=self.assignment_temperature)
        return save_tde_visualization_inputs(lr, tde, out_dir, prefix, sample_idx)


def _npy_shape_repr(shape):
    shape = tuple(int(v) for v in shape)
    if len(shape) == 1:
        return f"({shape[0]},)"
    return "(" + ", ".join(str(v) for v in shape) + ")"


def _write_npy_without_numpy(path, tensor, dtype='float32'):
    import struct
    from array import array

    tensor = tensor.detach().cpu().contiguous()
    if dtype == 'float32':
        tensor = tensor.float()
        descr = '<f4'
        values = array('f', tensor.reshape(-1).tolist())
    elif dtype == 'int64':
        tensor = tensor.long()
        descr = '<i8'
        values = array('q', tensor.reshape(-1).tolist())
    else:
        raise ValueError(f"Unsupported fallback npy dtype: {dtype}")

    header = "{'descr': '%s', 'fortran_order': False, 'shape': %s, }" % (
        descr,
        _npy_shape_repr(tensor.shape),
    )
    header_bytes = header.encode('latin1')
    padding = 16 - ((10 + len(header_bytes) + 1) % 16)
    header_bytes += b' ' * padding + b'\n'

    with open(path, 'wb') as f:
        f.write(b'\x93NUMPY')
        f.write(bytes([1, 0]))
        f.write(struct.pack('<H', len(header_bytes)))
        f.write(header_bytes)
        values.tofile(f)


def _save_tensor_npy(path, tensor, dtype='float32'):
    try:
        import numpy as np

        array = tensor.detach().cpu().contiguous()
        if dtype == 'float32':
            array = array.float().numpy().astype(np.float32, copy=False)
        elif dtype == 'int64':
            array = array.long().numpy().astype(np.int64, copy=False)
        else:
            raise ValueError(f"Unsupported npy dtype: {dtype}")
        np.save(str(path), array)
    except Exception:
        _write_npy_without_numpy(path, tensor, dtype)


def _save_lr_tensor_image(path, lr, sample_idx=0):
    from PIL import Image

    image = lr.detach().cpu()[sample_idx].clamp(0, 1)
    c, h, w = image.shape
    if c == 1:
        image = image.expand(3, -1, -1)
    elif c == 2:
        image = torch.cat([image, image[:1]], dim=0)
    elif c > 3:
        image = image[:3]

    pixels = []
    for y in range(h):
        for x in range(w):
            pixels.append(tuple(int(round(float(image[ch, y, x]) * 255)) for ch in range(3)))

    out = Image.new('RGB', (w, h))
    out.putdata(pixels)
    out.save(path)


def save_tde_visualization_inputs(lr, tde_vis, out_dir, prefix='tde', sample_idx=0):
    """Save LR image, TDE descriptors, and assignment matrix for visualization."""
    if tde_vis is None:
        raise ValueError("TDE visualization requires return_vis=True.")

    from pathlib import Path

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    h, w = tde_vis['hw']

    lr_path = out_dir / f'{prefix}_lr.png'
    descriptor_path = out_dir / f'{prefix}_descriptors.npy'
    assignment_path = out_dir / f'{prefix}_assignments.npy'
    group_path = out_dir / f'{prefix}_group.npy'

    descriptor = tde_vis['descriptors'][sample_idx].reshape(h, w, -1)
    assignments = tde_vis['assignments'][sample_idx].reshape(h, w, -1)
    group = tde_vis['group'][sample_idx].reshape(h, w)

    states_path = out_dir / f'{prefix}_states.npy'
    probability_path = out_dir / f'{prefix}_probabilities.npy'
    _save_tensor_npy(states_path, tde_vis['states'][sample_idx])
    _save_tensor_npy(probability_path, tde_vis['probabilities'][sample_idx].reshape(h, w, -1))
    _save_lr_tensor_image(lr_path, lr, sample_idx)
    _save_tensor_npy(descriptor_path, descriptor, 'float32')
    _save_tensor_npy(assignment_path, assignments, 'float32')
    _save_tensor_npy(group_path, group, 'int64')

    return {
        'lr': str(lr_path),
        'descriptor': str(descriptor_path),
        'assignment': str(assignment_path),
        'group': str(group_path),
        'states': str(states_path),
        'probabilities': str(probability_path),
        'height': h,
        'width': w,
    }

