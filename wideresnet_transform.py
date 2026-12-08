import torch as t
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init
import math


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def sn(module):
    """Spectral norm -- the key Lipschitz stabilizer for attention in an EBM."""
    return nn.utils.parametrizations.spectral_norm(module)


def icnr_(weight, scale=2, initializer=init.kaiming_normal_):
    """ICNR init for sub-pixel (PixelShuffle) conv -> avoids checkerboard."""
    oc_total, in_ch, kh, kw = weight.shape
    sub = t.zeros(oc_total // (scale ** 2), in_ch, kh, kw)
    initializer(sub)
    sub = sub.repeat_interleave(scale ** 2, dim=0)
    with t.no_grad():
        weight.copy_(sub)


# ---------------------------------------------------------------------------
# core blocks
# ---------------------------------------------------------------------------
class ConvBlock(nn.Module):
    """Pre-activation residual conv block. The ONLY residual unit in the net.
    Keep the residual: the identity path keeps df/dx well-conditioned for SGLD."""
    def __init__(self, in_ch, out_ch, leak=0.2):
        super().__init__()
        self.act = nn.LeakyReLU(leak)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=True)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=True)
        self.shortcut = (nn.Conv2d(in_ch, out_ch, 1, bias=True)
                         if in_ch != out_ch else nn.Identity())

    def forward(self, x):
        shortcut = self.shortcut(x)
        out = self.conv1(self.act(x))
        out = self.conv2(self.act(out))
        return shortcut + out



class TransformerBlock(nn.Module):
    def __init__(self, ch, n_heads=4, mlp_ratio=4, groups=8,
                 dropout=0.04, gate_init=1e-2):
        super().__init__()
        assert ch % n_heads == 0

        g = groups if ch % groups == 0 else 1
        self.n_heads = n_heads

        self.norm1 = nn.GroupNorm(g, ch)
        self.norm2 = nn.GroupNorm(g, ch)

        self.qkv = sn(nn.Conv2d(ch, 3 * ch, 1))
        self.proj = sn(nn.Conv2d(ch, ch, 1))
        self.attn_drop = nn.Dropout(dropout)
        self.proj_drop = nn.Dropout(dropout)

        self.mlp = nn.Sequential(
            sn(nn.Conv2d(ch, ch * mlp_ratio, 1)),
            nn.GELU(),
            nn.Dropout(dropout),
            sn(nn.Conv2d(ch * mlp_ratio, ch, 1)),
            nn.Dropout(dropout),
        )

        self.gamma = nn.Parameter(t.tensor(float(gate_init)))
        self.beta = nn.Parameter(t.tensor(float(gate_init)))

    def _attn(self, x):
        B, C, H, W = x.shape
        q, k, v = self.qkv(self.norm1(x)).reshape(
            B, 3, self.n_heads, C // self.n_heads, H * W
        ).unbind(1)

        scale = (C // self.n_heads) ** -0.5
        a = t.einsum("bhdn,bhdm->bhnm", q, k) * scale
        a = self.attn_drop(a.float().softmax(-1)).to(v.dtype)

        o = t.einsum("bhnm,bhdm->bhdn", a, v).reshape(B, C, H, W)
        return self.proj_drop(self.proj(o))

    def forward(self, x):
        x = x + self.gamma * self._attn(x)
        return x + self.beta * self.mlp(self.norm2(x))


class TransformerBlockorig(nn.Module):
    """Original-style pre-norm transformer on [B,N,C] tokens, with QK-LayerNorm
    and spectral norm on all projections, adapted to slot into the 4D
    [B,C,H,W] U-Net path. Signature matches the old block: (ch, n_heads).

    Note vs the previous GroupNorm/conv block:
      - LayerNorm (per-token over channels) instead of GroupNorm
      - QK-LayerNorm bounds attention logits
      - NO gamma/beta ease-in: full attention + MLP contribute from step 0
      - fp32 softmax retained for bf16-autocast stability
    """
    def __init__(self, ch, n_heads=4, mlp_ratio=2):
        super().__init__()
        assert ch % n_heads == 0
        self.n_heads, self.hd = n_heads, ch // n_heads
        self.norm1 = nn.LayerNorm(ch)
        self.norm2 = nn.LayerNorm(ch)
        self.qkv = sn(nn.Linear(ch, ch * 3))
        self.proj = sn(nn.Linear(ch, ch))
        self.q_norm = nn.LayerNorm(self.hd)        # QK-norm on q
        self.k_norm = nn.LayerNorm(self.hd)        # QK-norm on k
        self.mlp = nn.Sequential(
            sn(nn.Linear(ch, ch * mlp_ratio)),
            nn.GELU(),
            sn(nn.Linear(ch * mlp_ratio, ch)),
        )

    def _attn(self, x):
        B, N, C = x.shape
        q, k, v = self.qkv(self.norm1(x)).reshape(
            B, N, 3, self.n_heads, self.hd).permute(2, 0, 3, 1, 4).unbind(0)
        q, k = self.q_norm(q), self.k_norm(k)      # normalize over hd
        a = (q @ k.transpose(-2, -1)) * self.hd ** -0.5
        a = a.float().softmax(dim=-1).to(v.dtype)  # fp32 softmax for stability
        o = (a @ v).transpose(1, 2).reshape(B, N, C)
        return self.proj(o)

    def forward(self, x):
        B, C, H, W = x.shape
        x = x.flatten(2).transpose(1, 2)           # [B, N=H*W, C]
        x = x + self._attn(x)
        x = x + self.mlp(self.norm2(x))
        return x.transpose(1, 2).reshape(B, C, H, W)

# ---------------------------------------------------------------------------
# encoder blocks  (return TWO outputs: main path, conv skip)
# ---------------------------------------------------------------------------
class DownFirstBlock(nn.Module):
    def __init__(self, in_ch, out_ch, leak=0.2, n_blocks=2, dropout_rate=0.0,
                 use_attn=False, attn_heads=4, produce_skip=True):
        super().__init__()
        self.down = nn.Conv2d(in_ch, out_ch, 3, stride=2, padding=1, bias=True)
        self.blocks = nn.Sequential(*[ConvBlock(out_ch, out_ch, leak=leak)
                                      for _ in range(n_blocks)])
        self.dropout = nn.Dropout2d(p=dropout_rate) if dropout_rate > 0 else nn.Identity()
        # conv skip (NORMAL ConvBlock, no attention) -- high-res detail path
        self.skip_block = ConvBlock(out_ch, out_ch, leak=leak) if produce_skip else None
        # transformer on the MAIN down path (low-res only)
        self.attn = TransformerBlock(out_ch, attn_heads) if use_attn else nn.Identity()

    def forward(self, x):
        x = self.down(x)
        x = self.dropout(self.blocks(x))            # feature at this level
        skip = self.skip_block(x) if self.skip_block is not None else None
        x = self.attn(x)                            # transformer continues down
        return x, skip


class DownBlock(nn.Module):
    def __init__(self, in_ch, out_ch, leak=0.2, n_blocks=2, dropout_rate=0.0,
                 use_attn=False, attn_heads=4, produce_skip=True):
        super().__init__()
        blocks = [ConvBlock(in_ch, out_ch, leak=leak)]
        for _ in range(n_blocks - 1):
            blocks.append(ConvBlock(out_ch, out_ch, leak=leak))
        self.blocks = nn.Sequential(*blocks)
        self.dropout = nn.Dropout2d(p=dropout_rate) if dropout_rate > 0 else nn.Identity()
        self.down = nn.Conv2d(out_ch, out_ch, 3, stride=2, padding=1, bias=True)
        self.skip_block = ConvBlock(out_ch, out_ch, leak=leak) if produce_skip else None
        self.attn = TransformerBlock(out_ch, attn_heads) if use_attn else nn.Identity()

    def forward(self, x):
        x = self.dropout(self.blocks(x))
        x = self.down(x)                            # feature at this level
        skip = self.skip_block(x) if self.skip_block is not None else None
        x = self.attn(x)
        return x, skip


# ---------------------------------------------------------------------------
# decoder block  (skip is the conv-processed tensor from the encoder)
# ---------------------------------------------------------------------------
class UpBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch, leak=0.2, skip_scale=1.0,
                 scale=2, up_mode="bilinear"):
        super().__init__()
        assert up_mode in ("bilinear", "nearest", "pixelshuffle")
        self.skip_scale = nn.Parameter(t.full((1,), 0.0))
        self.scale = scale
        self.up_mode = up_mode

        if up_mode == "pixelshuffle":
            self.up_conv = nn.Conv2d(in_ch, out_ch * scale ** 2, 3, padding=1, bias=True)
            icnr_(self.up_conv.weight, scale)
            nn.init.zeros_(self.up_conv.bias)
            self.shuffle = nn.PixelShuffle(scale)
        else:  # resize-conv: smooth, EBM-friendly, no checkerboard
            self.up_conv = nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=True)

        self.skip_proj = nn.Conv2d(skip_ch, out_ch, 1, bias=True)
        self.block = ConvBlock(out_ch, out_ch, leak=leak)

    def _upsample(self, x):
        if self.up_mode == "pixelshuffle":
            return self.shuffle(self.up_conv(x))
        if self.up_mode == "bilinear":
            x = F.interpolate(x, scale_factor=self.scale, mode="bilinear",
                              align_corners=False)
        else:  # nearest
            x = F.interpolate(x, scale_factor=self.scale, mode="nearest")
        return self.up_conv(x)

    def forward(self, x, skip):
        x = self._upsample(x)
        skip = self.skip_proj(skip)
        x = x + self.skip_scale * skip      # U-Net skip add (NOT a residual)
        x = self.block(x)                   # residual lives inside this ConvBlock
        return x


# ---------------------------------------------------------------------------
# backbone
# ---------------------------------------------------------------------------
class UNetBackbone(nn.Module):
    """Depth-configurable shallow U-Net with transformers on the deep down path
    and plain ConvBlocks on the skips.

    Attention gating: a down block gets a TransformerBlock iff use_attn and its
    OUTPUT resolution <= attn_res. Skips stay convolutional everywhere.
    Upsampling: up_mode in {"bilinear" (default), "nearest", "pixelshuffle"}.
    """
    def __init__(self, input_channels=3, base=16, width=6, leak=0.2,
                 dropout_rate=0.0, use_bottleneck=True, latent_dim=None,
                 pool=8, n_downs=3, n_ups=2, input_size=128,
                 use_attn=True, attn_res=16, attn_heads=4, up_mode="bilinear"):
        super().__init__()
        assert n_ups <= n_downs, "n_ups cannot exceed n_downs"
        self.leak = leak
        self.pool = pool
        self.n_downs = n_downs
        self.n_ups = n_ups
        self.input_size = input_size

        chs = [base] + [base * width * (2 ** i) for i in range(n_downs)]
        self.chs = chs

        bottleneck_size = input_size // (2 ** n_downs)
        decoder_size = bottleneck_size * (2 ** n_ups)
        assert decoder_size % pool == 0, (
            f"decoder spatial size {decoder_size} not divisible by pool {pool}")
        pooled_grid = decoder_size // pool
        self.bottleneck_size = bottleneck_size
        self.decoder_size = decoder_size
        self.pooled_grid = pooled_grid

        # which encoder levels are consumed as skips by the decoder
        skip_levels = {n_downs - j - 1 for j in range(n_ups)}

        self.stem = nn.Conv2d(input_channels, chs[0], 3, padding=1, bias=True)
        self.stage0 = ConvBlock(chs[0], chs[0], leak=leak)
        self.stage0_skip = (ConvBlock(chs[0], chs[0], leak=leak)
                            if 0 in skip_levels else None)

        # encoder
        downs = []
        for d in range(n_downs):
            out_level = d + 1
            res = input_size // (2 ** out_level)
            attn_here = use_attn and (res <= attn_res)
            produce_skip = out_level in skip_levels
            in_ch, out_ch = chs[d], chs[d + 1]
            blk = DownFirstBlock if d == 0 else DownBlock
            downs.append(blk(in_ch, out_ch, leak=leak, dropout_rate=dropout_rate,
                             use_attn=attn_here, attn_heads=attn_heads,
                             produce_skip=produce_skip))
        self.downs = nn.ModuleList(downs)


        bottleneck_ch = chs[n_downs]
        if use_bottleneck:
            bn_attn = use_attn and (bottleneck_size <= attn_res)
            mods = [ConvBlock(bottleneck_ch, bottleneck_ch, leak=leak)]
            if bn_attn:
                mods.append(TransformerBlock(bottleneck_ch, attn_heads))
            mods.append(ConvBlock(bottleneck_ch, bottleneck_ch, leak=leak))
            self.bottleneck = nn.Sequential(*mods)
        else:
            self.bottleneck = nn.Identity()

        # decoder
        ups = []
        for j in range(n_ups):
            in_ch = chs[n_downs - j]
            skip_ch = chs[n_downs - j - 1]
            out_ch = chs[n_downs - j - 1]
            ups.append(UpBlock(in_ch, skip_ch, out_ch, leak=leak, up_mode=up_mode))
        self.ups = nn.ModuleList(ups)

        final_ch = chs[n_downs - n_ups]
        self.final_ch = final_ch
        self.out_dim = final_ch * pooled_grid * pooled_grid
        self.proj = nn.Linear(self.out_dim, latent_dim) if latent_dim else None
        self.last_dim = latent_dim if latent_dim else self.out_dim

        attn_levels = [d + 1 for d in range(n_downs)
                       if use_attn and (input_size // (2 ** (d + 1))) <= attn_res]
        print("UNetBackbone  channels:", tuple(chs),
              " n_downs:", n_downs, " n_ups:", n_ups,
              " spatial:", f"{input_size}->bn{bottleneck_size}->dec{decoder_size}->grid{pooled_grid}",
              " attn@levels:", attn_levels, " up_mode:", up_mode,
              " out_dim:", self.out_dim, " last_dim:", self.last_dim)

    def forward(self, x):
        h = self.stem(x)
        h = self.stage0(h)
        skips = {}
        if self.stage0_skip is not None:
            skips[0] = self.stage0_skip(h)
        for d, down in enumerate(self.downs):
            h, skip = down(h)
            if skip is not None:
                skips[d + 1] = skip

        h = self.bottleneck(h)

        out = h
        for j in range(self.n_ups):
            lvl = self.n_downs - j - 1
            out = self.ups[j](out, skips[lvl])

        out = F.leaky_relu(out, self.leak)
        out = F.avg_pool2d(out, self.pool)
        out = out.view(out.size(0), -1)
        if self.proj is not None:
            out = self.proj(out)
        return out
