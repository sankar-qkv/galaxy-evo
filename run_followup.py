"""Follow-up to the main runs: correct only the tilt, or only the centre, before the polar view.
  python run_followup.py train --kind polar_tilt_only --seed 0 --final
Same training as run_gz2.py. The locked files are not changed.
"""
import torch
import polar_galaxy
import run_gz2


class TwoBranch(polar_galaxy.TwoBranch):
    KINDS = polar_galaxy.TwoBranch.KINDS + ("polar_tilt_only", "polar_centre_only")

    def second_view(self, img, shape, fa):
        cx, cy, q, pa = shape.unbind(1)
        zero, one = torch.zeros_like(q), torch.ones_like(q)
        if self.kind == "polar_tilt_only":         # turn and stretch around the image middle
            return polar_galaxy.polar_view(img, torch.stack([zero, zero, q, pa], 1))
        if self.kind == "polar_centre_only":       # move to the measured centre, no stretch
            return polar_galaxy.polar_view(img, torch.stack([cx, cy, one, zero], 1))
        return super().second_view(img, shape, fa)


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("job", choices=["train"])
    p.add_argument("--kind", required=True, choices=TwoBranch.KINDS); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=15); p.add_argument("--bs", type=int, default=64); p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--limit", type=int, default=0); p.add_argument("--scratch", action="store_true"); p.add_argument("--final", action="store_true")
    run_gz2.TwoBranch = TwoBranch
    run_gz2.train(p.parse_args())
