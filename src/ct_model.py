"""U-Net, synthetic noise, no-reference quality score and the losses."""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision


def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, 1, 1), nn.LeakyReLU(0.1, True),
                         nn.Conv2d(o, o, 3, 1, 1), nn.LeakyReLU(0.1, True))


class UNet(nn.Module):
    """Small residual U-Net (Ronneberger et al., 2015)."""

    def __init__(self, c=32):
        super().__init__()
        ch = [c, c * 2, c * 4, c * 8]
        self.down = nn.ModuleList([block(1, ch[0]), block(ch[0], ch[1]), block(ch[1], ch[2])])
        self.mid = block(ch[2], ch[3])
        self.up = nn.ModuleList([nn.ConvTranspose2d(ch[i + 1], ch[i], 2, 2) for i in (2, 1, 0)])
        self.dec = nn.ModuleList([block(ch[i] * 2, ch[i]) for i in (2, 1, 0)])
        self.out = nn.Conv2d(ch[0], 1, 1)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, x):
        h, skips = x - 0.5, []
        for d in self.down:
            h = d(h); skips.append(h); h = F.max_pool2d(h, 2)
        h = self.mid(h)
        for up, dec, s in zip(self.up, self.dec, reversed(skips)):
            h = dec(torch.cat([up(h), s], 1))
        return x + self.out(h)


class LayerNorm2d(nn.LayerNorm):
    def forward(self, x):
        return super().forward(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class NAFBlock(nn.Module):
    """Nonlinear-activation-free block (Chen et al., ECCV 2022)."""

    def __init__(self, c):
        super().__init__()
        self.n1, self.n2 = LayerNorm2d(c), LayerNorm2d(c)
        self.a = nn.Conv2d(c, 2 * c, 1)
        self.dw = nn.Conv2d(2 * c, 2 * c, 3, 1, 1, groups=2 * c)
        self.sca = nn.Conv2d(c, c, 1)
        self.b = nn.Conv2d(c, c, 1)
        self.f1, self.f2 = nn.Conv2d(c, 2 * c, 1), nn.Conv2d(c, c, 1)
        self.beta = nn.Parameter(torch.zeros(1, c, 1, 1))
        self.gamma = nn.Parameter(torch.zeros(1, c, 1, 1))

    def forward(self, x):
        p, q = self.dw(self.a(self.n1(x))).chunk(2, 1)
        h = p * q
        x = x + self.beta * self.b(h * self.sca(h.mean((2, 3), keepdim=True)))
        p, q = self.f1(self.n2(x)).chunk(2, 1)
        return x + self.gamma * self.f2(p * q)


class NAFNet(nn.Module):
    """Small NAFNet restoration network, same input/output convention as the U-Net."""

    def __init__(self, c=32, enc=(1, 1, 2), mid=4, dec=(1, 1, 1)):
        super().__init__()
        self.intro, self.out = nn.Conv2d(1, c, 3, 1, 1), nn.Conv2d(c, 1, 3, 1, 1)
        self.enc, self.downs, self.ups, self.dec = [nn.ModuleList() for _ in range(4)]
        for n in enc:
            self.enc.append(nn.Sequential(*[NAFBlock(c) for _ in range(n)]))
            self.downs.append(nn.Conv2d(c, 2 * c, 2, 2)); c *= 2
        self.mid = nn.Sequential(*[NAFBlock(c) for _ in range(mid)])
        for n in dec:
            self.ups.append(nn.Sequential(nn.Conv2d(c, 2 * c, 1, bias=False), nn.PixelShuffle(2))); c //= 2
            self.dec.append(nn.Sequential(*[NAFBlock(c) for _ in range(n)]))
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, x):
        h, skips = self.intro(x - 0.5), []
        for e, d in zip(self.enc, self.downs):
            h = e(h); skips.append(h); h = d(h)
        h = self.mid(h)
        for u, d, s in zip(self.ups, self.dec, reversed(skips)):
            h = d(u(h) + s)
        return x + self.out(h)


ARCHS = {"unet": UNet, "nafnet": NAFNet}


def synthetic_noise(clean, gen):
    """Image-domain Poisson-Gaussian noise (Gaussian approximation of the Poisson part), white and
    deliberately different from the projection-domain noise of the real low-dose images."""
    n = clean.shape[0]
    sg = 0.02 + 0.06 * torch.rand(n, 1, 1, 1, device=clean.device, generator=gen)
    a = 0.001 + 0.007 * torch.rand(n, 1, 1, 1, device=clean.device, generator=gen)
    std = torch.sqrt(sg ** 2 + a * clean.clamp(0, 1))
    noise = torch.randn(clean.shape, device=clean.device, generator=gen) * std
    return (clean + noise).clamp(0, 1)


# ---------------------------------------------------------------- no-reference quality score
def _filters(device):
    sob = torch.tensor([[-1., 0, 1], [-2, 0, 2], [-1, 0, 1]], device=device) / 8
    g = torch.exp(-torch.arange(-3, 4, device=device).float() ** 2 / 2)
    g = g / g.sum()
    return torch.stack([sob, sob.t()])[:, None], torch.outer(g, g)[None, None]


def _grad_mag(x):
    sob, g = _filters(x.device)
    x = F.conv2d(F.pad(x, (3, 3, 3, 3), mode="reflect"), g)
    return F.conv2d(F.pad(x, (1, 1, 1, 1), mode="reflect"), sob).pow(2).sum(1, keepdim=True).sqrt()


@torch.no_grad()
def quality_score(out, inp):
    """Positive score in (0, 1]: low wavelet noise and preserved edges give a high score.

    noise: median absolute deviation of the finest diagonal Haar coefficients (Donoho & Johnstone)
    edge : correlation of smoothed gradient magnitude between output and input
    """
    a, b, c, d = inp[..., 0::2, 0::2], inp[..., 0::2, 1::2], inp[..., 1::2, 0::2], inp[..., 1::2, 1::2]
    mask = ((a + b + c + d) / 4 > 0.05) & ((a + b + c + d) / 4 < 0.95)
    oa, ob, oc, od = out[..., 0::2, 0::2], out[..., 0::2, 1::2], out[..., 1::2, 0::2], out[..., 1::2, 1::2]
    hh = ((oa - ob - oc + od) / 2).abs()
    gi, go = _grad_mag(inp), _grad_mag(out)
    full_mask = F.interpolate(mask.float(), scale_factor=2, mode="nearest")
    scores = []
    for i in range(out.shape[0]):
        m = mask[i]
        if m.sum() < 100:
            scores.append(out.new_tensor(1e-3)); continue
        sigma = hh[i][m].median() / 0.6745
        w = full_mask[i].bool()
        u, v = gi[i][w], go[i][w]
        u, v = u - u.mean(), v - v.mean()
        edge = (u @ v / (u.norm() * v.norm() + 1e-8)).clamp(min=0)
        scores.append(edge * torch.exp(-sigma / 0.05))
    return torch.stack(scores).clamp(min=1e-3)


# ---------------------------------------------------------------- losses
class VGGFeatures(nn.Module):
    """Five relu layers of a frozen ImageNet VGG-19."""
    WEIGHTS = (1 / 32, 1 / 16, 1 / 8, 1 / 4, 1.0)
    CUTS = (2, 7, 12, 21, 30)

    def __init__(self):
        super().__init__()
        v = torchvision.models.vgg19(weights=torchvision.models.VGG19_Weights.IMAGENET1K_V1).features.eval()
        self.parts = nn.ModuleList([v[a:b] for a, b in zip((0,) + self.CUTS[:-1], self.CUTS)])
        for p in self.parameters():
            p.requires_grad_(False)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None])

    def forward(self, x):
        h, out = (x.repeat(1, 3, 1, 1) - self.mean) / self.std, []
        for p in self.parts:
            h = p(h); out.append(h)
        return out


def contrastive_loss(vgg, student, positive, unreliable, noisy, has_unreliable):
    """Eq. 4 of Cap & Cham: exp(D_pos) / (exp(D_pos) + exp(D_unreliable) + exp(D_input))."""
    fs = vgg(student)
    with torch.no_grad():
        fp, fu, fx = vgg(positive), vgg(unreliable), vgg(noisy)
    total = 0
    for w, s, p, u, x in zip(vgg.WEIGHTS, fs, fp, fu, fx):
        dp, du, dx = [(s - t).abs().mean((1, 2, 3)) for t in (p, u, x)]
        du = torch.where(has_unreliable, du, torch.full_like(du, -float("inf")))
        total = total + w * torch.softmax(torch.stack([dp, du, dx], 1), 1)[:, 0]
    return total


def phase_distance(a, b):
    """Mean distance between unit-magnitude Fourier spectra (stable version of the phase difference)."""
    def unit(x):
        f = torch.fft.rfft2(x.float(), norm="ortho")
        return f / torch.sqrt(f.real ** 2 + f.imag ** 2 + 1e-6)
    return (unit(a) - unit(b)).abs().mean((1, 2, 3))
