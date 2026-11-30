import os

import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torchvision.utils import make_grid, save_image

from .data import load_cached

RUN = "runs/ddpm64"
OUT = "report/figures"


def grid(x_uint8, nrow):
    return make_grid(x_uint8.float() / 255, nrow=nrow, padding=1, pad_value=1.0)


def main():
    os.makedirs(OUT, exist_ok=True)
    g = torch.Generator().manual_seed(3)
    real = load_cached(size=64)
    real = real[torch.randperm(len(real), generator=g)[:24]]
    panels = [grid(real, 6)]
    for name in ("samples_ddpm1000", "samples_ddim100"):
        s = torch.load(os.path.join(RUN, name, "samples.pt"))
        panels.append(grid(s[100:124], 6))
    gap = torch.ones(3, panels[0].shape[1], 12)
    save_image(torch.cat([panels[0], gap, panels[1], gap, panels[2]], dim=2), os.path.join(OUT, "samples.png"))

    rows = []
    for st in (5000, 10000, 20000, 60000):
        im = TF.to_tensor(Image.open(os.path.join(RUN, "samples", f"step{st:06d}.png")).convert("RGB"))
        rows.append(torch.stack([im[:, 2:66, 2 + 66 * j:66 + 66 * j] for j in range(8)]))
    save_image(torch.cat(rows), os.path.join(OUT, "progression.png"), nrow=8, padding=1, pad_value=1.0)
    print("figures written to", OUT)


if __name__ == "__main__":
    main()
