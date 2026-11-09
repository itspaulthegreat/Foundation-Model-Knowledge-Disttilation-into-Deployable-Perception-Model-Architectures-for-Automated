"""Plot loss and grad_norm vs iteration from a plain-text mmdet training log.

Parses lines like:
    2023-09-13 10:36:15,165 - mmdet - INFO - Epoch [1][50/1759]	lr: 2.458e-05, \
        eta: 8:02:00, time: 0.686, data_time: 0.094, memory: 7024, \
        loss_occ: 2.7992, loss: 2.7992, grad_norm: 3.8960

Usage:
    python tools/plot_text_log.py path/to/file.log
    python tools/plot_text_log.py path/to/file.log --output-dir plots/ --smooth 20
"""

import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


EPOCH_RE = re.compile(r"Epoch \[(\d+)\]\[(\d+)/(\d+)\]")
NUM = r"([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)"
FIELD_RES = {
    "loss": re.compile(rf"\bloss:\s*{NUM}"),
    "loss_occ": re.compile(rf"\bloss_occ:\s*{NUM}"),
    "loss_distill": re.compile(rf"\bloss_distill:\s*{NUM}"),
    "grad_norm": re.compile(rf"\bgrad_norm:\s*{NUM}"),
}


def _extract(line, key):
    m = FIELD_RES[key].search(line)
    return float(m.group(1)) if m else np.nan


def parse_log(log_path):
    epochs, iters_in_epoch, max_iters = [], [], []
    losses, loss_occs, loss_distills, grad_norms = [], [], [], []

    with open(log_path, "r") as f:
        for line in f:
            m = EPOCH_RE.search(line)
            if not m or "grad_norm" not in line:
                continue
            epochs.append(int(m.group(1)))
            iters_in_epoch.append(int(m.group(2)))
            max_iters.append(int(m.group(3)))
            losses.append(_extract(line, "loss"))
            loss_occs.append(_extract(line, "loss_occ"))
            loss_distills.append(_extract(line, "loss_distill"))
            grad_norms.append(_extract(line, "grad_norm"))

    if not epochs:
        raise RuntimeError(f"No training lines parsed from {log_path}")

    epochs = np.array(epochs)
    iters_in_epoch = np.array(iters_in_epoch)
    max_iters = np.array(max_iters)
    # global iter = (epoch - 1) * iters_per_epoch + iter_in_epoch
    iters_per_epoch = int(max_iters.max())
    global_iters = (epochs - 1) * iters_per_epoch + iters_in_epoch

    return {
        "epoch": epochs,
        "global_iter": global_iters,
        "iters_per_epoch": iters_per_epoch,
        "loss": np.array(losses),
        "loss_occ": np.array(loss_occs),
        "loss_distill": np.array(loss_distills),
        "grad_norm": np.array(grad_norms),
    }


def moving_avg(x, w):
    if w <= 1:
        return x
    x = np.asarray(x, dtype=float)
    # pad to keep length
    kernel = np.ones(w) / w
    # ignore NaNs by replacing with local mean-ish (simple: replace with nanmean)
    mask = ~np.isnan(x)
    if not mask.any():
        return x
    x_filled = np.where(mask, x, np.nanmean(x))
    return np.convolve(x_filled, kernel, mode="same")


def _add_epoch_markers(ax, epochs, global_iters):
    changes = np.where(np.diff(epochs) != 0)[0] + 1
    for idx in changes:
        ax.axvline(global_iters[idx], color="gray", ls="--", lw=0.6, alpha=0.4)


def plot(data, output_path, title, smooth):
    iters = data["global_iter"]
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    # --- Loss ---
    ax = axes[0]
    ax.plot(iters, data["loss"], color="#2E86AB", lw=0.6, alpha=0.4,
            label="loss (raw)")
    if smooth > 1:
        ax.plot(iters, moving_avg(data["loss"], smooth),
                color="#1B4965", lw=1.6, label=f"loss (MA{smooth})")
    if not np.all(np.isnan(data["loss_distill"])):
        ax.plot(iters, data["loss_distill"], color="#F18F01", lw=0.6,
                alpha=0.4, label="loss_distill (raw)")
        if smooth > 1:
            ax.plot(iters, moving_avg(data["loss_distill"], smooth),
                    color="#B8690E", lw=1.4, label=f"loss_distill (MA{smooth})")
    _add_epoch_markers(ax, data["epoch"], iters)
    ax.set_ylabel("Loss")
    ax.set_title(f"{title} — Loss vs Iteration")
    ax.grid(True, alpha=0.3, ls=":")
    ax.legend(loc="upper right")

    # --- Grad norm ---
    ax = axes[1]
    ax.plot(iters, data["grad_norm"], color="#C73E1D", lw=0.6, alpha=0.4,
            label="grad_norm (raw)")
    if smooth > 1:
        ax.plot(iters, moving_avg(data["grad_norm"], smooth),
                color="#7A1F0F", lw=1.6, label=f"grad_norm (MA{smooth})")
    # Clip line at 5 (grad_clip max_norm in your configs)
    ax.axhline(5.0, color="black", ls=":", lw=1, alpha=0.6,
               label="grad_clip max_norm=5")
    _add_epoch_markers(ax, data["epoch"], iters)
    ax.set_xlabel("Global Iteration")
    ax.set_ylabel("Gradient Norm")
    ax.set_title(f"{title} — Grad Norm vs Iteration")
    ax.grid(True, alpha=0.3, ls=":")
    ax.legend(loc="upper right")

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {output_path}")


def print_stats(data):
    print("\n=== Summary ===")
    print(f"Total logged iterations: {len(data['global_iter'])}")
    print(f"Iters per epoch: {data['iters_per_epoch']}")
    print(f"Epochs seen: {int(data['epoch'].min())}..{int(data['epoch'].max())}")
    for name in ("loss", "loss_occ", "loss_distill", "grad_norm"):
        x = data[name]
        if np.all(np.isnan(x)):
            continue
        print(f"{name:13s}  min={np.nanmin(x):.4f}  "
              f"max={np.nanmax(x):.4f}  "
              f"mean={np.nanmean(x):.4f}  "
              f"last={x[~np.isnan(x)][-1]:.4f}")
    # Top 5 spikes in grad_norm
    gn = data["grad_norm"]
    if not np.all(np.isnan(gn)):
        idx = np.argsort(-gn)[:5]
        print("\nTop-5 grad_norm spikes:")
        for i in idx:
            print(f"  iter={int(data['global_iter'][i]):>6d}  "
                  f"epoch={int(data['epoch'][i])}  "
                  f"grad_norm={gn[i]:.3f}  "
                  f"loss={data['loss'][i]:.3f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("log_file", type=str)
    p.add_argument("--output-dir", type=str, default=None)
    p.add_argument("--title", type=str, default=None)
    p.add_argument("--smooth", type=int, default=10,
                   help="Moving-average window for overlay (1 = off)")
    p.add_argument("--format", type=str, default="png",
                   choices=["png", "pdf", "svg"])
    args = p.parse_args()

    log_path = Path(args.log_file)
    if not log_path.exists():
        raise FileNotFoundError(log_path)

    out_dir = Path(args.output_dir) if args.output_dir else log_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    title = args.title or log_path.stem

    print(f"Parsing: {log_path}")
    data = parse_log(log_path)
    print_stats(data)

    out = out_dir / f"{log_path.stem}_loss_grad.{args.format}"
    plot(data, out, title, smooth=args.smooth)


if __name__ == "__main__":
    main()
