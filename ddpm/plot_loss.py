import argparse
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default="runs/ddpm64/loss.csv")
    p.add_argument("--out", default="report/figures/loss.pdf")
    a = p.parse_args()
    rows = list(csv.DictReader(open(a.csv)))
    step = np.array([int(r["step"]) for r in rows])
    loss = np.array([float(r["loss"]) for r in rows])
    k = max(1, min(20, len(loss) // 2))
    c = np.cumsum(np.insert(loss, 0, 0.0))
    lo = np.maximum(np.arange(len(loss)) + 1 - k, 0)
    smooth = (c[np.arange(len(loss)) + 1] - c[lo]) / (np.arange(len(loss)) + 1 - lo)
    s0 = np.searchsorted(step, 1000 + k * 100)

    plt.rcParams.update({"font.size": 7, "font.family": "serif"})
    fig, ax = plt.subplots(figsize=(2.6, 1.75))
    ax.plot(step, loss, color="#9ab", lw=0.6, label="every 100 steps")
    ax.plot(step[s0:], smooth[s0:], color="#1f4e79", lw=1.2, label=f"moving avg ({k * 100} steps)")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("training step"); ax.set_ylabel(r"$L_{\mathrm{simple}}$")
    ax.grid(alpha=0.3, lw=0.4, which="both")
    ax.legend(frameon=False, fontsize=6)
    fig.tight_layout(pad=0.2)
    fig.savefig(a.out, bbox_inches="tight")
    fig.savefig(a.out.rsplit(".", 1)[0] + ".png", dpi=200, bbox_inches="tight")
    print(f"final 2k-step avg loss: {loss[-20:].mean():.4f}; min smoothed {smooth[s0:].min():.4f}")


if __name__ == "__main__":
    main()
