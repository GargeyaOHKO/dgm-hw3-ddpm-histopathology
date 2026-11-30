import glob
import os

import numpy as np
import torch
from PIL import Image

DEFAULT_ROOT = os.path.expanduser(
    r"~\.cache\kagglehub\datasets\rushilprajapati\data-final\versions\1\data\Histopathology"
)


def load_cached(root=DEFAULT_ROOT, size=64, cache_dir="cache"):
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, f"histo_{size}.pt")
    if os.path.exists(path):
        return torch.load(path)
    files = sorted(glob.glob(os.path.join(root, "*.png")))
    assert len(files) > 0, f"no images found in {root}"
    arr = np.stack([
        np.asarray(Image.open(f).convert("RGB").resize((size, size), Image.BICUBIC)) for f in files
    ])
    data = torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous()
    torch.save(data, path)
    return data


def to_model_range(x_uint8):
    return x_uint8.float() / 127.5 - 1.0


def augment(x):
    B = x.shape[0]
    flip = torch.rand(B, device=x.device) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(3), x)
    k = torch.randint(0, 4, (B,), device=x.device)
    out = x.clone()
    for r in (1, 2, 3):
        m = k == r
        if m.any():
            out[m] = torch.rot90(x[m], r, dims=(2, 3))
    return out
