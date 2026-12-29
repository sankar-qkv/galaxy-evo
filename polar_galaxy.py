"""Tilt-corrected polar views for galaxy images. Needs torch, torchvision, numpy.

Images are (B, 3, 128, 128) with values 0 to 1, centre-cropped from Galaxy Zoo 2 so that R90 is about 25 px.
The model applies the ImageNet normalisation itself, so empty areas are filled with black sky and not grey.
Run `python polar_galaxy.py` to check everything on simulated spirals.
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SIZE = 128
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)      # ImageNet


def shape_from_image(img, steps=8, r_max=55.0, r_centre=12.0):
    """Estimate centre (px from the middle), axis ratio q and angle from light moments.
    img: (H, W) float array. Returns cx, cy, q, pa.
    Stars and neighbours are removed by keeping only light that is also there after a half turn."""
    n = img.shape[0]
    y, x = np.mgrid[:n, :n] - (n - 1) / 2.0
    edge = np.concatenate([img[:6].ravel(), img[-6:].ravel(), img[:, :6].ravel(), img[:, -6:].ravel()])
    sky = np.median(edge)
    sigma = 1.4826 * np.median(np.abs(edge - sky)) + 1e-6
    w0 = np.clip(img - sky, 0, None) * (img > sky + 2 * sigma)
    cx = cy = pa = 0.0
    q = 1.0
    for _ in range(steps):                         # centre: from the bright middle only
        w = w0 * (np.hypot(x - cx, y - cy) < r_centre)
        s = w.sum()
        if s <= 0:
            return 0.0, 0.0, 1.0, 0.0
        cx, cy = (w * x).sum() / s, (w * y).sum() / s
    mid = (n - 1) / 2.0
    i, j = np.rint(2 * cy - y + mid).astype(int), np.rint(2 * cx - x + mid).astype(int)     # half turn
    inside = (i >= 0) & (i < n) & (j >= 0) & (j < n)
    w0 = np.where(inside, np.minimum(w0, w0[i.clip(0, n - 1), j.clip(0, n - 1)]), 0)
    dx, dy = x - cx, y - cy
    for _ in range(steps):                         # tilt and angle
        u = dx * np.cos(pa) + dy * np.sin(pa)
        v = (-dx * np.sin(pa) + dy * np.cos(pa)) / q
        w = w0 * (np.hypot(u, v) < r_max)          # aperture follows the galaxy's own shape
        s = w.sum()
        if s <= 0:
            return 0.0, 0.0, 1.0, 0.0
        xx, yy, xy = (w * dx * dx).sum() / s, (w * dy * dy).sum() / s, (w * dx * dy).sum() / s
        pa = 0.5 * math.atan2(2 * xy, xx - yy)
        d = math.hypot(xx - yy, 2 * xy)
        q = math.sqrt(max((xx + yy - d) / (xx + yy + d), 0.04))
    return cx, cy, q, pa


def sample(img, a, b, shape):
    """Read img at positions (a, b) of the face-on galaxy, after applying centre and tilt.
    The galaxy keeps its direction in the image, so a face-on, centred galaxy is left unchanged
    and the random rotation in training reaches every view."""
    cx, cy, q, pa = [shape[:, i, None, None] for i in range(4)]
    u = a * torch.cos(pa) + b * torch.sin(pa)              # along the long axis
    v = (-a * torch.sin(pa) + b * torch.cos(pa)) * q       # across it, squeezed by the tilt
    x = cx + u * torch.cos(pa) - v * torch.sin(pa)
    y = cy + u * torch.sin(pa) + v * torch.cos(pa)
    grid = torch.stack([x, y], -1) / (SIZE / 2)
    return F.grid_sample(img, grid, mode="bilinear", padding_mode="zeros", align_corners=False)


def polar_view(img, shape, n_r=64, n_t=128, r_in=3.0, r_out=60.0, wrap=16):
    """Log-polar picture: rows are radius, columns are angle. Arms become slanted stripes."""
    r = torch.exp(torch.linspace(math.log(r_in), math.log(r_out), n_r, device=img.device))
    t = torch.arange(-wrap, n_t + wrap, device=img.device) * (2 * math.pi / n_t)
    r, t = r[:, None], t[None, :]
    return sample(img, (r * torch.cos(t))[None], (r * torch.sin(t))[None], shape)


def deprojected_view(img, shape):
    """Ordinary picture of the galaxy, stretched to look face-on."""
    a = torch.arange(SIZE, device=img.device) - (SIZE - 1) / 2.0
    return sample(img, a[None, None, :].expand(1, SIZE, SIZE), a[None, :, None].expand(1, SIZE, SIZE), shape)


def normalise(x):
    m, s = [torch.tensor(v, device=x.device)[:, None, None] for v in (MEAN, STD)]
    return (x - m) / s


class TwoBranch(nn.Module):
    """Branch 1 always sees the normal picture. Branch 2 sees the view named by `kind`."""
    KINDS = ("cartesian", "deprojected", "polar", "polar_corrected", "polar_learned")

    def __init__(self, kind, make_backbone, dim, n_out=9):
        super().__init__()
        assert kind in self.KINDS
        self.kind, self.a, self.b = kind, make_backbone(), make_backbone()
        self.head = nn.Sequential(nn.LayerNorm(2 * dim), nn.Linear(2 * dim, n_out))
        if kind == "polar_learned":                # small corrections on top of the measured shape
            self.fix = nn.Linear(dim, 4)
            nn.init.zeros_(self.fix.weight)
            nn.init.zeros_(self.fix.bias)

    def second_view(self, img, shape, fa):
        if self.kind == "cartesian":
            return img
        if self.kind == "deprojected":
            return deprojected_view(img, shape)
        if self.kind == "polar":                   # image middle, no tilt correction
            shape = torch.tensor([0.0, 0.0, 1.0, 0.0], device=img.device).repeat(len(img), 1)
        elif self.kind == "polar_learned":
            d = torch.tanh(self.fix(fa))
            shape = torch.stack([shape[:, 0] + 5 * d[:, 0], shape[:, 1] + 5 * d[:, 1],
                                 (shape[:, 2] * torch.exp(0.25 * d[:, 2])).clamp(0.2, 1.0),
                                 shape[:, 3] + 0.3 * d[:, 3]], 1)
        return polar_view(img, shape)

    def forward(self, img, shape):
        fa = self.a(normalise(img))
        fb = self.b(normalise(self.second_view(img, shape, fa)))
        return self.head(torch.cat([fa, fb], 1))


def vote_loss(logits, votes, groups=((0, 6), (6, 9))):
    """Multinomial loss per vote. Groups: 6 arm-count answers, then 3 winding answers."""
    total = 0.0
    for a, b in groups:
        k = votes[:, a:b]
        total = total - (k * F.log_softmax(logits[:, a:b], 1)).sum() / k.sum().clamp(min=1)
    return total


def augment(img, shape):
    """Random rotation and flip, applied to the picture and its measured shape together."""
    b, dev = len(img), img.device
    t = torch.rand(b, device=dev) * 2 * math.pi
    f = torch.where(torch.rand(b, device=dev) < 0.5, -1.0, 1.0)
    c, s, z = torch.cos(t), torch.sin(t), torch.zeros(b, device=dev)
    m = torch.stack([torch.stack([f * c, f * s, z], 1), torch.stack([-s, c, z], 1)], 1)  # output -> input
    img = F.grid_sample(img, F.affine_grid(m, img.shape, align_corners=False), align_corners=False)
    x, y = f * shape[:, 0], shape[:, 1]
    cx, cy = c * x - s * y, s * x + c * y
    return img, torch.stack([cx, cy, shape[:, 2], f * shape[:, 3] + t], 1)


def simulate(n, rng, q_range=(0.35, 1.0), offset=2.0, noise=0.03):
    """Fake spirals with 1 to 4 arms. Returns images, true shapes, arm number - 1."""
    y, x = np.mgrid[:SIZE, :SIZE] - (SIZE - 1) / 2.0
    imgs, shapes, arms = [], [], []
    for _ in range(n):
        m, q, pa = rng.integers(1, 5), rng.uniform(*q_range), rng.uniform(0, np.pi)
        cx, cy = rng.normal(0, offset / 1.414, 2)
        u = (x - cx) * np.cos(pa) + (y - cy) * np.sin(pa)
        v = (-(x - cx) * np.sin(pa) + (y - cy) * np.cos(pa)) / q
        r, t = np.hypot(u, v) + 1e-3, np.arctan2(v, u)
        k = rng.choice([-1, 1]) / np.tan(np.radians(rng.uniform(12, 30)))
        g = np.exp(-r / 14) * (1 + 0.6 * np.cos(m * (t - k * np.log(r)) + rng.uniform(0, 6.28))) + 0.8 * np.exp(-r**2 / 30)
        imgs.append(g + rng.normal(0, noise, g.shape))
        shapes.append([cx, cy, q, pa])
        arms.append(m - 1)
    im = torch.tensor(np.array(imgs), dtype=torch.float32)[:, None].repeat(1, 3, 1, 1)
    return im, torch.tensor(np.array(shapes), dtype=torch.float32), torch.tensor(arms)


def check():
    rng = np.random.default_rng(0)
    img, true, _ = simulate(200, rng)
    est = torch.tensor(np.array([shape_from_image(i[0].numpy()) for i in img]), dtype=torch.float32)
    print("median centre error, px :", round(float((est[:, :2] - true[:, :2]).norm(dim=1).median()), 2))
    print("median axis-ratio error :", round(float((est[:, 2] - true[:, 2]).abs().median()), 3))
    # a nearby star must not move the measured shape
    y, x = np.mgrid[:SIZE, :SIZE] - (SIZE - 1) / 2.0
    star = np.exp(-((x - 24) ** 2 + (y + 12) ** 2) / 8)
    est_s = torch.tensor(np.array([shape_from_image(i[0].numpy() + star) for i in img]), dtype=torch.float32)
    print("star added: centre moves px", round(float((est_s - est)[:, :2].norm(dim=1).median()), 2),
          "| axis ratio changes", round(float((est_s - est)[:, 2].abs().median()), 3))
    # turning the galaxy must only slide the polar picture sideways
    clean, sh, _ = simulate(8, rng, q_range=(1.0, 1.0), offset=0.0, noise=0.0)
    turned = torch.rot90(clean, 1, (2, 3))
    a, b = polar_view(clean, sh * 0 + torch.tensor([0, 0, 1.0, 0]), wrap=0), polar_view(turned, sh * 0 + torch.tensor([0, 0, 1.0, 0]), wrap=0)
    best = min(float((a - torch.roll(b, k, 3)).abs().mean()) for k in (32, -32))
    print("rotation = sideways shift, error:", round(best, 5), "of", round(float(a.abs().mean()), 3))
    # a face-on, centred galaxy must look the same with and without tilt correction, whatever its angle
    flat = torch.tensor([0, 0, 1.0, 0]).repeat(len(clean), 1)
    angled = flat + torch.tensor([0, 0, 0, 0.7])
    print("face-on galaxy unchanged, error: normal", round(float((deprojected_view(clean, angled) - clean).abs().max()), 5),
          "| polar", round(float((polar_view(clean, angled) - polar_view(clean, flat)).abs().max()), 5))
    # turning a tilted galaxy must turn its corrected view by the same amount
    im, sh, _ = simulate(8, rng, noise=0.0)
    x, y = sh[:, 0], sh[:, 1]
    sh90 = torch.stack([y, -x, sh[:, 2], sh[:, 3] - math.pi / 2], 1)
    gap = deprojected_view(torch.rot90(im, 1, (2, 3)), sh90) - torch.rot90(deprojected_view(im, sh), 1, (2, 3))
    print("tilted galaxy turned = corrected view turned, error:", round(float(gap.abs().max()), 5))
    # augmentation must move the shape with the picture
    im2, sh2 = augment(clean_t := simulate(100, rng, noise=0.0)[0], est_t := torch.tensor(np.array([shape_from_image(i[0].numpy()) for i in clean_t]), dtype=torch.float32))
    re = torch.tensor(np.array([shape_from_image(i[0].numpy()) for i in im2]), dtype=torch.float32)
    dpa = torch.sin(re[:, 3] - sh2[:, 3]).abs()[sh2[:, 2] < 0.8]
    print("augmentation: centre gap px", round(float((re[:, :2] - sh2[:, :2]).norm(dim=1).median()), 2), "| angle gap", round(float(dpa.median()), 3))


if __name__ == "__main__":
    check()
