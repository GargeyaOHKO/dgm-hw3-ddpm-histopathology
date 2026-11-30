import argparse
import os
import time

import torch
from torchvision.utils import save_image

from .diffusion import GaussianDiffusion
from .train import build_model


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="runs/ddpm64/ema_final.pt")
    p.add_argument("--sampler", choices=["ddpm", "ddim"], default="ddim")
    p.add_argument("--steps", type=int, default=100, help="DDIM steps (ignored for ddpm)")
    p.add_argument("--n", type=int, default=5179)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None)
    a = p.parse_args()

    ck = torch.load(a.ckpt, map_location="cuda")
    cfg = ck["cfg"]
    model = build_model(cfg).cuda().eval()
    model.load_state_dict(ck["ema"])
    model = torch.compile(model)
    diff = GaussianDiffusion(cfg["T"], cfg["beta_start"], cfg["beta_end"], "cuda")
    name = a.out or f"samples_{a.sampler}{a.steps if a.sampler == 'ddim' else cfg['T']}"
    out_dir = os.path.join(os.path.dirname(a.ckpt), name)
    os.makedirs(out_dir, exist_ok=True)

    torch.manual_seed(a.seed)
    imgs, t0 = [], time.time()
    shape = (cfg["size"], cfg["size"])
    while sum(x.shape[0] for x in imgs) < a.n:
        b = min(a.batch, a.n - sum(x.shape[0] for x in imgs))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if a.sampler == "ddpm":
                x = diff.ddpm_sample(model, (b, 3, *shape))
            else:
                x = diff.ddim_sample(model, (b, 3, *shape), steps=a.steps)
        imgs.append(((x + 1) * 127.5).round().clamp(0, 255).to(torch.uint8).cpu())
        print(f"{sum(x.shape[0] for x in imgs)}/{a.n}  {time.time() - t0:.0f}s", flush=True)
    imgs = torch.cat(imgs)
    torch.save(imgs, os.path.join(out_dir, "samples.pt"))
    save_image(imgs[:64].float() / 255, os.path.join(out_dir, "grid.png"), nrow=8)
    with open(os.path.join(out_dir, "time.txt"), "w") as f:
        f.write(f"{a.n} images in {time.time() - t0:.1f}s\n")
    print("saved", out_dir)


if __name__ == "__main__":
    main()
