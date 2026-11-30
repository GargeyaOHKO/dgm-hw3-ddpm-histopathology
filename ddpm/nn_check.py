import argparse
import json
import os

import torch
from torchvision.utils import save_image

from .data import load_cached


def dihedral(x):
    return [torch.rot90(v, r, dims=(2, 3)) for v in (x, x.flip(3)) for r in range(4)]


def nn_dist(q, ref, exclude_self=False, chunk=512):
    q = q.float().flatten(1) / 255
    best_d = torch.full((len(q),), float("inf"), device=q.device)
    best_i = torch.zeros(len(q), dtype=torch.long, device=q.device)
    for refv in dihedral(ref):
        refv = refv.float().flatten(1) / 255
        for s in range(0, len(q), chunk):
            d = torch.cdist(q[s:s + chunk], refv)
            if exclude_self:
                d[torch.arange(d.shape[0]), torch.arange(s, s + d.shape[0])] = float("inf")
            m, i = d.min(1)
            upd = m < best_d[s:s + chunk]
            best_d[s:s + chunk] = torch.where(upd, m, best_d[s:s + chunk])
            best_i[s:s + chunk] = torch.where(upd, i, best_i[s:s + chunk])
    return best_d, best_i


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fake", default="runs/ddpm64/samples_ddpm1000/samples.pt")
    p.add_argument("--out_fig", default="report/figures/nn.png")
    p.add_argument("--show", type=int, default=10)
    a = p.parse_args()
    real = load_cached(size=64).cuda()
    fake = torch.load(a.fake).cuda()
    dg, ig = nn_dist(fake, real)
    dr, _ = nn_dist(real, real, exclude_self=True)
    q = torch.tensor([0.01, 0.1, 0.5])
    sr, sf = real.float().std(dim=(1, 2, 3)), fake.float().std(dim=(1, 2, 3))
    dgt, _ = nn_dist(fake[sf >= 5], real[sr >= 5])
    drt, _ = nn_dist(real[sr >= 5], real[sr >= 5], exclude_self=True)
    res = {
        "gen_to_train_nn_l2_quantiles(1%,10%,50%)": torch.quantile(dg.cpu(), q).tolist(),
        "train_to_train_nn_l2_quantiles(1%,10%,50%)": torch.quantile(dr.cpu(), q).tolist(),
        "frac_gen_closer_than_train_1pct": float((dg < torch.quantile(dr, 0.01)).float().mean()),
        "frac_blank_real": float((sr < 5).float().mean()),
        "frac_blank_gen": float((sf < 5).float().mean()),
        "textured_gen_to_train_quantiles": torch.quantile(dgt.cpu(), q).tolist(),
        "textured_train_to_train_quantiles": torch.quantile(drt.cpu(), q).tolist(),
        "textured_frac_gen_closer_than_train_1pct": float((dgt < torch.quantile(drt, 0.01)).float().mean()),
    }
    print(json.dumps(res, indent=2))
    with open(os.path.join(os.path.dirname(a.fake), "nn_check.json"), "w") as f:
        json.dump(res, f, indent=2)
    sel = torch.arange(a.show)
    grid = torch.cat([fake[sel], real[ig[sel]]]).float() / 255
    save_image(grid, a.out_fig, nrow=a.show, padding=2, pad_value=1.0)


if __name__ == "__main__":
    main()
