"""Train a 128x128 sinogram-conditional Flow Matching PET prior.

Training conditions are synthetic Poisson sinograms generated from the paired
BrainWeb PET slices, with 25k/100k/500k total expected counts matching the
existing 5%/20%/full reconstruction study. The conditional
image is a filtered backprojection plus a constant count-level channel.
"""
from __future__ import annotations

import argparse
import csv
import time
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from skimage.transform import iradon, radon
from torch.utils.data import DataLoader, Dataset

from .reconstruction import ROOT as PROJECT_ROOT, ConditionalTimeUNet
from .train_fm import synchronize


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

SIZE, ANGLES, BINS = 128, 60, 192
PIXEL_CM = 0.20048
COUNT_LEVELS = (25_000, 100_000, 500_000)


class PairedSinogramDataset(Dataset):
    """PET targets paired with noisy synthetic measurements; no test split."""
    def __init__(self, root: Path, split: str, seed: int, fixed_count: int | None = None,
                 limit: int | None = None):
        manifest = json.loads((root / "manifest.json").read_text())
        if manifest.get("image_size") != SIZE:
            raise ValueError(f"Expected {SIZE}x{SIZE} data, got {manifest.get('image_size')}")
        self.items = [e for e in manifest["slices"] if e["split"] == split and 40 <= e["slice_index"] <= 80]
        if limit is not None:
            self.items = self.items[:limit]
        if not self.items:
            raise ValueError(f"No z=40..80 {split} slices in {root}")
        self.root, self.seed, self.fixed_count = root, int(seed), fixed_count
        self.condition_cache = {}
        self.theta = np.linspace(0.0, 180.0, ANGLES, endpoint=False)
        self.targets, self.projections = [], []
        print(f"Preparing {split} sinograms for {len(self.items)} paired slices...", flush=True)
        for entry in self.items:
            with np.load(root / entry["file"]) as data:
                pet = data["pet"].astype(np.float32)
            activity = np.maximum(pet * 128.0, 0.0)
            sino = radon(activity, theta=self.theta, circle=False, preserve_range=True)
            left = (BINS - sino.shape[0]) // 2
            sino = np.pad(sino, ((left, BINS - sino.shape[0] - left), (0, 0)))
            self.targets.append(torch.from_numpy(2.0 * pet[None] - 1.0))
            self.projections.append(sino.astype(np.float32))

    def __len__(self):
        return len(self.items)

    def condition_at_count(self, index, level):
        cache_key = (int(index), int(level))
        if self.fixed_count is not None and cache_key in self.condition_cache:
            return self.targets[index], self.condition_cache[cache_key]
        target = self.targets[index]
        projection = self.projections[index]
        total = float(projection.sum())
        expected = projection * (float(level) / max(total, 1e-12))
        # Validation/inference conditions are reproducible for each slice/count;
        # training conditions redraw independent Poisson noise on every access.
        rng_seed = self.seed + index * 100_003 + int(level) if self.fixed_count is not None else None
        rng = np.random.default_rng(rng_seed)
        counts = rng.poisson(expected).astype(np.float32)
        normalized_sino = counts * (total / max(float(level), 1.0))
        fbp = iradon(normalized_sino, theta=self.theta, output_size=SIZE,
                     filter_name="ramp", circle=False, preserve_range=True)
        # Keep the condition in the PET model range and expose count level
        # separately so normalization does not erase noise-strength information.
        fbp = np.clip(fbp / 128.0, 0.0, 1.0).astype(np.float32) * 2.0 - 1.0
        count_channel = np.full((SIZE, SIZE), math.log1p(level) / math.log1p(max(COUNT_LEVELS)), dtype=np.float32) * 2 - 1
        condition = torch.from_numpy(np.stack((fbp, count_channel), axis=0))
        if self.fixed_count is not None:
            self.condition_cache[cache_key] = condition
        return target, condition

    def __getitem__(self, index):
        level = self.fixed_count or COUNT_LEVELS[np.random.randint(len(COUNT_LEVELS))]
        return self.condition_at_count(index, level)


def flow_matching_loss(model, x1, condition):
    x0 = torch.randn_like(x1)
    t = torch.rand(x1.shape[0], device=x1.device, dtype=x1.dtype)
    t_img = t[:, None, None, None]
    xt = (1 - t_img) * x0 + t_img * x1
    return F.mse_loss(model(xt, t, condition), x1 - x0)


@torch.no_grad()
def validation_loss(model, dataset, device, batch_size):
    model.eval()
    total, seen = 0.0, 0
    for level in COUNT_LEVELS:
        rng = torch.Generator(device=device).manual_seed(91473)
        for start in range(0, len(dataset), batch_size):
            pairs = [dataset.condition_at_count(i, level) for i in range(start, min(start + batch_size, len(dataset)))]
            x1 = torch.stack([pair[0] for pair in pairs]).to(device)
            condition = torch.stack([pair[1] for pair in pairs]).to(device)
            x0 = torch.randn(x1.shape, device=device, generator=rng)
            t = torch.full((x1.shape[0],), 0.5, device=device)
            loss = F.mse_loss(model((x0 + x1) / 2, t, condition), x1 - x0, reduction="sum")
            total += float(loss)
            seen += x1.numel()
    return total / max(seen, 1)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-root", type=Path, default=PROJECT_ROOT / "data/prepared")
    p.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "runs/train_cfm")
    p.add_argument("--init-checkpoint", type=Path,
                   default=PROJECT_ROOT / "runs/train_fm/best.pt",
                   help="initialize from an unconditional training checkpoint or a bundled inference checkpoint")
    p.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    p.add_argument("--steps", type=int, default=15000)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--base-channels", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=2028)
    p.add_argument("--validate-every", type=int, default=500)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--train-limit", type=int, help="Limit cached training slices for a quick check.")
    p.add_argument("--validation-limit", type=int, help="Limit validation slices for a quick check.")
    p.add_argument("--from-scratch", action="store_true")
    p.add_argument("--resume", action="store_true", help="resume from output-dir/latest.pt")
    args = p.parse_args(argv)
    if min(args.steps, args.batch_size, args.validate_every, args.threads) <= 0:
        p.error("steps, batch-size and validate-every must be positive")
    if args.train_limit is not None and args.train_limit < args.batch_size:
        p.error("--train-limit must be at least --batch-size.")
    if args.validation_limit is not None and args.validation_limit < 1:
        p.error("--validation-limit must be positive.")
    if not (args.dataset_root / "manifest.json").exists():
        p.error("Training data are missing. Run prepare_training_data.py first.")
    if not args.resume and args.output_dir.exists() and any(args.output_dir.iterdir()):
        p.error("Output directory is not empty. Choose another --output-dir or use --resume.")
    if not args.resume and not args.from_scratch and not args.init_checkpoint.is_file():
        p.error(f"FM initialization checkpoint missing: {args.init_checkpoint}")
    torch.set_num_threads(args.threads)
    set_seed(args.seed)
    setup_started = time.perf_counter()
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else "cpu" if args.device == "auto" else args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        p.error("CUDA is unavailable")
    train = PairedSinogramDataset(args.dataset_root, "train", args.seed, limit=args.train_limit)
    valid = PairedSinogramDataset(args.dataset_root, "validation", args.seed + 1,
                                  fixed_count=COUNT_LEVELS[0], limit=args.validation_limit)
    if len(train) < args.batch_size:
        p.error("--batch-size cannot exceed the number of training slices.")
    train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=True, num_workers=0,
                              pin_memory=device.type == "cuda", drop_last=True)
    model = ConditionalTimeUNet(args.base_channels).to(device)
    start_step = 0
    if args.resume:
        saved = torch.load(args.output_dir / "latest.pt", map_location=device, weights_only=False)
        model.load_state_dict(saved["model"])
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
        optimizer.load_state_dict(saved["optimizer"])
        start_step = int(saved["step"])
        history = saved.get("history", [])
        best = min((row["validation_velocity_mse"] for row in history), default=float("inf"))
        if start_step >= args.steps:
            raise ValueError("checkpoint already reached --steps")
        print(f"Resuming from step {start_step}", flush=True)
    elif not args.from_scratch:
        init_path = args.init_checkpoint.expanduser()
        if not init_path.is_absolute():
            init_path = PROJECT_ROOT / init_path
        initial = torch.load(init_path, map_location=device, weights_only=False)
        old = initial.get("ema_model", initial.get("ema", initial.get("state_dict", initial.get("model"))))
        if not isinstance(old, dict):
            raise KeyError(f"No model weights found in {init_path}")
        transferred = {f"net.{k}": v for k, v in old.items() if k != "stem.weight"}
        old_stem = old.get("stem.weight")
        if old_stem is not None and tuple(old_stem.shape) == (args.base_channels, 1, 3, 3):
            new_stem = model.net.stem.weight.detach().clone()
            new_stem[:, :1] = old_stem
            new_stem[:, 1:] = 0
            transferred["net.stem.weight"] = new_stem
        incompatible = model.load_state_dict(transferred, strict=False)
        if incompatible.missing_keys:
            raise ValueError(f"Unexpected missing initializer weights: {incompatible.missing_keys}")
        if incompatible.unexpected_keys:
            raise ValueError(f"Unexpected initializer weights: {incompatible.unexpected_keys}")
        print(f"Initialized conditional model from {init_path} (new condition channels start at zero)", flush=True)
    if not args.resume:
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if not args.resume:
        history, best = [], float("inf")
    iterator = iter(train_loader)
    timing_path = args.output_dir / "training_steps.csv"
    if not timing_path.exists() or not args.resume:
        timing_path.write_text("step,batch_seconds,optimizer_seconds,train_loss\n")
    synchronize(device)
    started = time.perf_counter()
    for step in range(start_step + 1, args.steps + 1):
        synchronize(device)
        tick = time.perf_counter()
        try:
            x1, cond = next(iterator)
        except StopIteration:
            iterator = iter(train_loader)
            x1, cond = next(iterator)
        x1, cond = x1.to(device), cond.to(device)
        synchronize(device)
        prepared = time.perf_counter()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = flow_matching_loss(model, x1, cond)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        synchronize(device)
        done = time.perf_counter()
        with timing_path.open("a", newline="") as stream:
            csv.writer(stream).writerow([step, prepared - tick, done - prepared, float(loss.detach())])
        if step % args.validate_every == 0 or step == args.steps:
            val = validation_loss(model, valid, device, args.batch_size)
            record = {"step": step, "train_velocity_mse": float(loss), "validation_velocity_mse": val}
            history.append(record)
            print(json.dumps(record), flush=True)
            payload = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                       "step": step, "base_channels": args.base_channels, "image_size": SIZE,
                       "conditional": True, "condition": "FBP+log_count_level",
                       "count_levels": COUNT_LEVELS, "seed": args.seed,
                       "init_checkpoint": str(args.init_checkpoint), "history": history}
            torch.save(payload, args.output_dir / "latest.pt")
            if val < best:
                best = val
                torch.save(payload, args.output_dir / "best.pt")
            (args.output_dir / "history.json").write_text(json.dumps(history, indent=2))

    summary = {"device": str(device), "torch": str(torch.__version__), "steps": args.steps,
               "batch_size": args.batch_size, "setup_seconds": started - setup_started,
               "elapsed_seconds": time.perf_counter() - started, "best_validation_mse": best,
               "train_slices": len(train), "validation_slices": len(valid)}
    (args.output_dir / "report.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
