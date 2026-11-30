import argparse
import json
import os

import torch
import torchvision.transforms as transforms
from ignite.engine import Engine
from ignite.metrics import FID, InceptionScore
from ignite.metrics.gan.utils import InceptionModel
from PIL import Image

from .data import load_cached


def interpolate(batch_uint8):
    arr = []
    for img in batch_uint8:
        pil_img = transforms.ToPILImage()(img)
        arr.append(transforms.ToTensor()(pil_img.resize((299, 299), Image.BILINEAR)))
    return torch.stack(arr)


def compute(fake, real, batch=100, device="cuda"):
    n = min(len(fake), len(real))
    fake, real = fake[:n], real[:n]
    fid_metric = FID(num_features=2048, feature_extractor=InceptionModel(return_features=True, device=device),
                     device=device)
    fid_softmax_metric = FID(device=device)
    is_metric = InceptionScore(device=device, output_transform=lambda x: x[0])

    def evaluation_step(engine, idx):
        with torch.no_grad():
            return interpolate(fake[idx]).to(device), interpolate(real[idx]).to(device)

    evaluator = Engine(evaluation_step)
    fid_metric.attach(evaluator, "fid")
    fid_softmax_metric.attach(evaluator, "fid_softmax1000")
    is_metric.attach(evaluator, "is")
    batches = [torch.arange(i, min(i + batch, n)) for i in range(0, n, batch)]
    state = evaluator.run(batches, max_epochs=1)
    return {"n": n, **{k: float(v) for k, v in state.metrics.items()}}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fake", help="path to uint8 samples.pt")
    p.add_argument("--size", type=int, default=64)
    p.add_argument("--reference", action="store_true",
                   help="real-vs-real baseline: FID between two disjoint halves of the real set, IS of real set")
    a = p.parse_args()
    real = load_cached(size=a.size)

    if a.reference:
        g = torch.Generator().manual_seed(0)
        perm = torch.randperm(len(real), generator=g)
        h = len(real) // 2
        half = compute(real[perm[:h]], real[perm[h:2 * h]])
        full_is = compute(real, real)["is"]
        res = {"real_half_vs_half_fid": half["fid"], "real_half_vs_half_fid_softmax1000": half["fid_softmax1000"],
               "n_per_half": h, "real_is": full_is}
        out = os.path.join("runs", "reference_metrics.json")
    else:
        fake = torch.load(a.fake)
        res = compute(fake, real)
        g = torch.Generator().manual_seed(0)
        perm = torch.randperm(len(real), generator=g)
        h = len(real) // 2
        matched = compute(fake[:h], real[perm[h:2 * h]])
        res["matched_fid_vs_real_half"] = matched["fid"]
        res["matched_n"] = h
        out = os.path.join(os.path.dirname(a.fake), "metrics.json")
    print(json.dumps(res, indent=2))
    with open(out, "w") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
