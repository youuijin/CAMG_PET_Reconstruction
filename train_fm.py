#!/usr/bin/env python3
"""Train the report's unconditional FM model and record training timings."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=ROOT / "data/prepared")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "runs/train_fm")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--steps", type=int, default=15000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--validate-every", type=int, default=500)
    parser.add_argument("--validation-limit", type=int, help="Use only N validation slices for a quick check.")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.validate_every, args.threads,
           args.validation_limit if args.validation_limit is not None else 1) <= 0:
        parser.error("steps, batch size, validation interval and threads must be positive")
    if not (args.dataset_root / "manifest.json").exists():
        parser.error("Training data are missing. Run prepare_training_data.py first.")
    if not args.resume and args.output_dir.exists():
        # A failure before the first training step may have written just the config.
        initial_config = {"config.json", "config.json.tmp"}
        if any(not p.is_file() or p.name not in initial_config for p in args.output_dir.iterdir()):
            parser.error("Output contains training artifacts. Choose another --output-dir or use --resume.")

    from camg.train_fm import run

    cfg = json.loads((ROOT / "configs/fm.json").read_text())
    cfg.update(device=args.device, target_steps=args.steps, batch_size=args.batch_size,
               dataset_output_dir=str(args.dataset_root.resolve()),
               output_dir=str(args.output_dir.resolve()),
               validation_every=args.validate_every, checkpoint_every=args.validate_every,
               snapshot_every=args.validate_every, threads=args.threads,
               validation_limit=args.validation_limit)
    report = run(cfg, ROOT, resume=args.resume)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
