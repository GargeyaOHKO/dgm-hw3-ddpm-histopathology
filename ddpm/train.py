import argparse
import copy
import csv
import json
import os
import time

import torch
from torchvision.utils import save_image

from .data import augment, load_cached, to_model_range
from .diffusion import GaussianDiffusion
from .model import UNet


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--size", type=int, default=64)
    p.add_argument("--ch", type=int, default=64)
    p.add_argument("--ch_mult", type=str, default="1,2,3,4")
    p.add_argument("--num_res_blocks", type=int, default=2)
    p.add_argument("--attn_res", type=str, default="16")
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--T", type=int, default=1000)
    p.add_argument("--beta_start", type=float, default=1e-4)
    p.add_argument("--beta_end", type=float, default=0.02)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--warmup", type=int, default=1000)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--ema", type=float, default=0.9995)
    p.add_argument("--steps", type=int, default=60000)
    p.add_argument("--log_every", type=int, default=100)
    p.add_argument("--sample_every", type=int, default=5000)
    p.add_argument("--ckpt_every", type=int, default=2500)
    p.add_argument("--out", type=str, default="runs/ddpm64")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def build_model(cfg):
    return UNet(ch=cfg["ch"], ch_mult=tuple(int(c) for c in str(cfg["ch_mult"]).split(",")),
                num_res_blocks=cfg["num_res_blocks"],
                attn_resolutions=tuple(int(r) for r in str(cfg["attn_res"]).split(",")),
                dropout=cfg["dropout"], resolution=cfg["size"])


def main():
    args = get_args()
    cfg = vars(args)
    os.makedirs(args.out, exist_ok=True)
    os.makedirs(os.path.join(args.out, "samples"), exist_ok=True)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    dev = "cuda"

    data = load_cached(size=args.size).to(dev)
    N = data.shape[0]
    print(f"dataset: {N} images at {args.size}x{args.size}")

    model = build_model(cfg).to(dev)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"params: {n_params / 1e6:.2f}M")
    cfg["n_params"] = n_params
    diff = GaussianDiffusion(args.T, args.beta_start, args.beta_end, dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)

    step, ckpt_path = 0, os.path.join(args.out, "ckpt.pt")
    if os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=dev)
        model.load_state_dict(ck["model"]); ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"]); step = ck["step"]
        print(f"resumed from step {step}")
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)

    log_path = os.path.join(args.out, "loss.csv")
    new_log = not os.path.exists(log_path) or step == 0
    logf = open(log_path, "w" if new_log else "a", newline="")
    logger = csv.writer(logf)
    if new_log:
        logger.writerow(["step", "loss", "lr", "elapsed_s"])

    cmodel = torch.compile(model)
    fixed_noise_seed = 1234
    perm, pi = torch.randperm(N, device=dev), 0
    run_loss, t0 = 0.0, time.time()
    model.train()
    while step < args.steps:
        if pi + args.batch > N:
            perm, pi = torch.randperm(N, device=dev), 0
        idx = perm[pi:pi + args.batch]; pi += args.batch
        x0 = to_model_range(augment(data[idx]))

        lr = args.lr * min(1.0, (step + 1) / args.warmup)
        for g in opt.param_groups:
            g["lr"] = lr
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = diff.loss(cmodel, x0)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        opt.step()
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.lerp_(pm, 1 - args.ema)
        step += 1
        run_loss += loss.item() if step % 10 == 0 else 0.0

        if step % args.log_every == 0:
            avg = run_loss / (args.log_every // 10)
            el = time.time() - t0
            logger.writerow([step, f"{avg:.6f}", f"{lr:.2e}", f"{el:.1f}"]); logf.flush()
            print(f"step {step:6d}  loss {avg:.4f}  lr {lr:.1e}  {el / 60:.1f} min", flush=True)
            run_loss = 0.0
        if step % args.ckpt_every == 0 or step == args.steps:
            torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                        "step": step, "cfg": cfg}, ckpt_path + ".tmp")
            os.replace(ckpt_path + ".tmp", ckpt_path)
        if step % args.sample_every == 0 or step == args.steps:
            torch.cuda.manual_seed(fixed_noise_seed)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                s = diff.ddim_sample(ema, (64, 3, args.size, args.size), steps=100)
            save_image((s + 1) / 2, os.path.join(args.out, "samples", f"step{step:06d}.png"), nrow=8)
            model.train()
    logf.close()
    torch.save({"ema": ema.state_dict(), "cfg": cfg, "step": step}, os.path.join(args.out, "ema_final.pt"))
    print("done")


if __name__ == "__main__":
    main()
