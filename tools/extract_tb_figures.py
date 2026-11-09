#!/usr/bin/env python3
"""
extract_tb_figures.py — pull images logged by the custom hooks
(FeatureMapVisHook, DepthBEVVisHook, ...) out of TensorBoard event files and
save them as PNGs for the thesis `figures/` folder.

This script is READ-ONLY with respect to your training data: it only reads
`*.tfevents.*` files and writes new `.png` files into --outdir. It never
modifies or deletes anything in work_dirs.

For each discovered run/config, it creates a subfolder under --outdir (for
example `figures/full_15/`) and stores the exported images there.

The hook images were already written during training via
`writer.add_image(...)`, so no GPU, no checkpoint, and no retraining is
required — the pixels are already inside the event files.

--------------------------------------------------------------------------
LIST what image panels are available in a run (do this first):

    python tools/extract_tb_figures.py \
        --logdir work_dirs_full/allepochs_4_BS_LATEST/ImageNet/full_15/tf_logs \
        --list

EXTRACT the first and last epoch of every panel of a run:

    python tools/extract_tb_figures.py \
        --logdir work_dirs_full/allepochs_4_BS_LATEST/ImageNet/full_15/tf_logs \
        --outdir figures/full_15 --which first_last

EXTRACT only depth-BEV panels, all epochs:

    python tools/extract_tb_figures.py \
        --logdir work_dirs_full/allepochs_4_BS_LATEST/ImageNet/full_15/tf_logs \
        --outdir figures/full_15 --tag depth_bev --which all

Point --logdir at a PARENT folder and it will auto-discover every run
(every sub-folder that contains event files) and prefix outputs with the
run folder name (e.g. full_15__depth_bev_...png):

    python tools/extract_tb_figures.py \
        --logdir work_dirs_full/allepochs_4_BS_LATEST/ImageNet \
        --outdir figures --which first_last --tag depth_bev distill
--------------------------------------------------------------------------
"""

import argparse
import os
import re

try:
    from tensorboard.backend.event_processing.event_accumulator import (
        EventAccumulator,
        IMAGES,
    )
except Exception as exc:  # pragma: no cover - clear message if TB missing
    raise SystemExit(
        "Could not import tensorboard's EventAccumulator. "
        "Activate the env you run `tensorboard` from, or `pip install tensorboard`.\n"
        f"Original error: {type(exc).__name__}: {exc}"
    )


def _sanitize(name: str) -> str:
    """Make a TensorBoard tag safe for a filename."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_")


def _find_runs(logdir: str):
    """Return a list of (run_label, run_dir) for every dir holding event files.

    If `logdir` itself contains event files, it is returned as a single run.
    Otherwise we walk sub-directories.
    """
    runs = []

    def _has_events(d):
        try:
            return any("tfevents" in f for f in os.listdir(d))
        except OSError:
            return False

    if _has_events(logdir):
        # Label a single run by its parent folder name (e.g. full_15) when the
        # event files live in a tf_logs/ sub-folder, else by its own name.
        base = os.path.basename(os.path.normpath(logdir))
        if base in ("tf_logs", "tf_logs_ema"):
            base = os.path.basename(os.path.dirname(os.path.normpath(logdir)))
        return [(base, logdir)]

    for root, _dirs, files in os.walk(logdir):
        if any("tfevents" in f for f in files):
            label = os.path.relpath(root, logdir).replace(os.sep, "__")
            # Collapse the trailing /tf_logs so labels read like full_15 not full_15__tf_logs
            label = re.sub(r"__tf_logs(_ema)?$", "", label)
            runs.append((label, root))
    return sorted(runs)


def _select_steps(events, which: str, steps=None):
    """Pick which image events to export."""
    if not events:
        return []
    if steps:
        step_set = {int(s) for s in steps}
        return [ev for ev in events if int(ev.step) in step_set]
    if which == "all":
        return events
    if which == "first":
        return [events[0]]
    if which == "last":
        return [events[-1]]
    # first_last (default)
    if len(events) == 1:
        return [events[0]]
    return [events[0], events[-1]]


def extract_run(run_label, run_dir, outdir, tag_filters, which, steps, dry_run):
    ea = EventAccumulator(run_dir, size_guidance={IMAGES: 0})  # 0 => keep all
    ea.Reload()

    run_outdir = os.path.join(outdir, _sanitize(run_label))
    os.makedirs(run_outdir, exist_ok=True)

    tags = ea.Tags().get("images", [])
    if tag_filters:
        tags = [t for t in tags if any(f.lower() in t.lower() for f in tag_filters)]

    if not tags:
        print(f"  [{run_label}] no matching image tags.")
        return 0

    written = 0
    for tag in sorted(tags):
        events = ea.Images(tag)
        chosen = _select_steps(events, which, steps)
        for ev in chosen:
            fname = f"{run_label}__{_sanitize(tag)}__step{ev.step:04d}.png"
            fpath = os.path.join(run_outdir, fname)
            if dry_run:
                print(f"  [dry-run] would write {fpath}")
            else:
                # encoded_image_string is already PNG-encoded bytes.
                with open(fpath, "wb") as fh:
                    fh.write(ev.encoded_image_string)
                print(f"  wrote {fpath}")
            written += 1
    return written


def list_run(run_label, run_dir):
    ea = EventAccumulator(run_dir, size_guidance={IMAGES: 0})
    ea.Reload()
    tags = ea.Tags().get("images", [])
    print(f"\n[{run_label}]  ({run_dir})")
    if not tags:
        print("  (no image panels)")
        return
    for tag in sorted(tags):
        events = ea.Images(tag)
        steps = [e.step for e in events]
        rng = f"{steps[0]}..{steps[-1]}" if steps else "-"
        print(f"  {tag:<70} {len(steps):>4} imgs  steps[{rng}]")


def main():
    ap = argparse.ArgumentParser(
        description="Extract hook images from TensorBoard event files into PNGs.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    ap.add_argument("--logdir", required=True,
                    help="A run's tf_logs dir, or a parent folder to auto-discover runs.")
    ap.add_argument("--outdir", default="figures",
                    help="Where to write PNGs (created if missing). Default: figures/")
    ap.add_argument("--tag", nargs="*", default=None, dest="tag_filters",
                    help="Only export tags containing any of these substrings "
                         "(e.g. --tag depth_bev distill_pca). Default: all image tags.")
    ap.add_argument("--which", default="first_last",
                    choices=["first_last", "first", "last", "all"],
                    help="Which epochs/steps per panel to export. Default: first_last.")
    ap.add_argument("--steps", nargs="*", default=None,
                    help="Explicit step/epoch numbers to export (e.g. --steps 21 24).")
    ap.add_argument("--list", action="store_true",
                    help="Only list available image panels; do not write anything.")
    ap.add_argument("--dry-run", action="store_true",
                    help="Show what would be written without writing files.")
    args = ap.parse_args()

    runs = _find_runs(args.logdir)
    if not runs:
        raise SystemExit(f"No TensorBoard event files found under: {args.logdir}")

    if args.list:
        for label, rdir in runs:
            list_run(label, rdir)
        return

    os.makedirs(args.outdir, exist_ok=True)
    total = 0
    for label, rdir in runs:
        print(f"Run: {label}")
        total += extract_run(
            label, rdir, args.outdir, args.tag_filters, args.which, args.steps, args.dry_run
        )
    verb = "would write" if args.dry_run else "wrote"
    print(f"\nDone. {verb} {total} image(s) under {args.outdir}/<run_name>/")


if __name__ == "__main__":
    main()
