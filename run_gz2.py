"""Run the Galaxy Zoo 2 experiment.
  python run_gz2.py prep  --config tiny        # or default
  python run_gz2.py train --kind polar_corrected --seed 0 [--limit 3000 --epochs 5]
  python run_gz2.py compare
"""
import argparse, glob, os, time
import numpy as np
import torch
from polar_galaxy import TwoBranch, augment, shape_from_image, vote_loss

ARMS = ["1", "2", "3", "4", "more-than-4", "cant-tell"]
WIND = ["tight", "medium", "loose"]
COLS = [f"spiral-arm-count-gz2_{a}" for a in ARMS] + [f"spiral-winding-gz2_{w}" for w in WIND]
TOTAL = "spiral-arm-count-gz2_total-votes"


def device():
    return "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"


def prep(args):
    from datasets import load_dataset
    from PIL import Image
    os.makedirs("data", exist_ok=True)
    for split in ("train", "test"):
        ds = load_dataset("mwalmsley/gz2", args.config, split=split)
        votes_n = np.array(ds.with_format(None).select_columns([TOTAL])[:][TOTAL], dtype=float)
        ds = ds.select(np.flatnonzero(np.nan_to_num(votes_n) >= args.min_votes))
        x, s, v, ids = [], [], [], []
        for row in ds:
            im = row["image"].convert("RGB")
            w, h = im.size
            k = round(w * 256 / 424 / 2)
            im = im.crop((w // 2 - k, h // 2 - k, w // 2 + k, h // 2 + k)).resize((128, 128), Image.BILINEAR)
            a = np.asarray(im)
            shape = shape_from_image(a.mean(2).astype(float))
            if shape[2] < args.min_q:
                continue
            x.append(a.transpose(2, 0, 1)); s.append(shape); ids.append(row["id_str"])
            v.append([row[c] or 0 for c in COLS])
        s = np.array(s, dtype=np.float32)
        np.savez(f"data/{split}.npz", x=np.array(x, dtype=np.uint8), shape=s, votes=np.array(v, dtype=np.float32), ids=np.array(ids))
        print(f"{split}: kept {len(x)} spirals | axis ratio below 0.6: {(s[:, 2] < .6).sum()}, 0.8 and up: {(s[:, 2] >= .8).sum()}"
              f" | median centre offset {np.median(np.hypot(s[:, 0], s[:, 1])):.2f} px")


def load(split):
    d = np.load(f"data/{split}.npz")
    return torch.from_numpy(d["x"]), torch.from_numpy(d["shape"]), torch.from_numpy(d["votes"])


def predict(model, x, s, dev, bs=128):
    model.eval()
    with torch.no_grad():
        return torch.cat([model((x[i:i + bs].float() / 255).to(dev), s[i:i + bs].to(dev)).float().cpu()
                          for i in range(0, len(x), bs)])


def train(args):
    from torchvision.models import resnet18

    def backbone():
        m = resnet18(weights=None if args.scratch else "IMAGENET1K_V1")
        m.fc = torch.nn.Identity()
        return m

    x, s, v = load("train")
    order = torch.from_numpy(np.random.default_rng(0).permutation(len(x)))     # same split for every run
    cut = max(1, len(x) // 10)
    val, tr = order[:cut], order[cut:]
    if args.limit:
        tr = tr[:args.limit]
    torch.manual_seed(args.seed)
    dev = device()
    model = TwoBranch(args.kind, backbone, 512).to(dev)
    opt = torch.optim.AdamW(model.parameters(), args.lr, weight_decay=0.05)
    steps = args.epochs * max(1, len(tr) // args.bs)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=steps)
    best, state = 1e9, None
    for ep in range(args.epochs):
        model.train(); t0 = time.time(); p = tr[torch.randperm(len(tr))]
        for i in range(max(1, len(tr) // args.bs)):
            j = p[i * args.bs:(i + 1) * args.bs]
            im, sh = (x[j].float() / 255).to(dev), s[j].to(dev)
            im, sh = augment(im, sh)
            loss = vote_loss(model(im, sh), v[j].to(dev))
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        vl = vote_loss(predict(model, x[val], s[val], dev), v[val]).item()
        print(f"{args.kind} seed {args.seed} epoch {ep}: val loss {vl:.4f}, {time.time() - t0:.0f}s", flush=True)
        if vl < best:
            best, state = vl, {k: w.detach().cpu().clone() for k, w in model.state_dict().items()}
    model.load_state_dict(state)
    split = "test" if args.final else "val"                                   # test set only with --final
    xx, ss, vv = load("test") if args.final else (x[val], s[val], v[val])
    os.makedirs(f"runs_{split}", exist_ok=True)
    np.savez(f"runs_{split}/{args.kind}_{args.seed}.npz", logits=predict(model, xx, ss, dev).numpy(), votes=vv.numpy(), q=ss[:, 2].numpy())


def per_galaxy_loss(path):
    d = np.load(path); out = 0.0
    for a, b in ((0, 6), (6, 9)):
        l = d["logits"][:, a:b]; k = d["votes"][:, a:b]
        lp = l - np.log(np.exp(l - l.max(1, keepdims=True)).sum(1, keepdims=True)) - l.max(1, keepdims=True)
        out = out - (k * lp).sum(1) / np.maximum(k.sum(1), 1)
    return out, d["q"]


def compare(args):
    folder = "runs_test" if args.final else "runs_val"
    L = {}
    for kind in TwoBranch.KINDS:
        f = sorted(glob.glob(f"{folder}/{kind}_[0-9]*.npz"))
        if f:
            r = [per_galaxy_loss(p) for p in f]
            L[kind], q = np.array([a for a, _ in r]), r[0][1]
            print(f"{kind:16s} loss {L[kind].mean():.4f}  per seed {np.round(L[kind].mean(1), 4)}")
    rng = np.random.default_rng(0)

    def ci(d, keep=None):
        d = d if keep is None else d[keep]
        b = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
        return f"{d.mean():+.4f}  95% [{np.quantile(b, .025):+.4f}, {np.quantile(b, .975):+.4f}]  n={len(d)}"

    D = "polar_corrected"
    print("Gain of corrected polar (positive = better):")
    for other in ("cartesian", "deprojected", "polar"):
        if D in L and other in L:
            g = L[other].mean(0) - L[D].mean(0)
            print(f"  over {other:12s} all      {ci(g)}")
            print(f"  {'':17s} tilted   {ci(g, q < .6)}")
            print(f"  {'':17s} face-on  {ci(g, q >= .8)}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("job", choices=["prep", "train", "compare"])
    p.add_argument("--config", default="tiny"); p.add_argument("--min_votes", type=int, default=10); p.add_argument("--min_q", type=float, default=0.3)
    p.add_argument("--kind", default="cartesian", choices=TwoBranch.KINDS); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=15); p.add_argument("--bs", type=int, default=64); p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--limit", type=int, default=0); p.add_argument("--scratch", action="store_true"); p.add_argument("--final", action="store_true")
    a = p.parse_args()
    {"prep": prep, "train": train, "compare": compare}[a.job](a)
