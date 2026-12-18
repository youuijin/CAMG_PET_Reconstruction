#!/usr/bin/env python3
"""Measure 30-step FM and CFM sampling with supplied or newly trained weights."""
import argparse
import csv
import json
import statistics
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fm-checkpoint", type=Path)
    parser.add_argument("--cfm-checkpoint", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="auto")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--count", choices=("500k", "100k", "25k"), default="25k")
    parser.add_argument("--subject", choices=("43", "50", "52"), default="43")
    parser.add_argument("--slice", type=int, choices=(55, 60, 65), default=60)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=2, help="Untimed runs per method.")
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/sampling_timing")
    args = parser.parse_args()
    if args.threads <= 0 or args.repeats <= 0 or args.warmup < 0:
        parser.error("threads and repeats must be positive; warmup cannot be negative.")
    if args.out.exists() and any(args.out.iterdir()):
        parser.error("Output directory is not empty. Choose another --out.")
    for path in (args.fm_checkpoint, args.cfm_checkpoint):
        if path and not path.is_file():
            parser.error(f"Checkpoint not found: {path}")

    import torch
    from camg.reconstruction import ASSETS, COUNTS, STEPS, Measurement, Reconstructor
    from reproduce import POLICY

    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                          if args.device == "auto" else args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Select --device cpu or use a CUDA-enabled machine.")
    torch.set_num_threads(args.threads)

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    level = {"500k": "full", "100k": "20pct", "25k": "5pct"}[args.count]
    case = ASSETS / "measurements/test" / f"subject_{args.subject}_z{args.slice}_{level}_measurement.npz"
    schedule, strength = POLICY[level]
    sync()
    started = time.perf_counter()
    measurement = Measurement.read(case)
    recon = Reconstructor(device, fm_checkpoint=args.fm_checkpoint, cfm_checkpoint=args.cfm_checkpoint)
    sync()
    setup_seconds = time.perf_counter() - started

    methods = (("FM only", False, 0.), ("FM + CAMG", False, strength),
               ("CFM only", True, 0.), ("CFM + CAMG", True, strength),
               ("CFM + 25%", True, .25 * strength))

    def one_run(conditional, eta):
        sync()
        start = time.perf_counter()
        condition = recon.condition(measurement, COUNTS[level]) if conditional else None
        sync()
        conditioned = time.perf_counter()
        recon.flow(measurement, args.seed, schedule, eta, condition=condition,
                   matched_comparison=conditional)
        sync()
        finished = time.perf_counter()
        return {"condition_seconds": conditioned - start if conditional else 0.,
                "sampling_seconds": finished - conditioned, "total_seconds": finished - start}

    results, totals = [], []
    for method, conditional, eta in methods:
        for _ in range(args.warmup):
            one_run(conditional, eta)
        runs = [one_run(conditional, eta) for _ in range(args.repeats)]
        results += [dict(method=method, repeat=i, **timing) for i, timing in enumerate(runs, 1)]
        medians = {key: statistics.median(row[key] for row in runs) for key in runs[0]}
        print(f"{method:16s} median {medians['sampling_seconds']:.4f} s sampling; "
              f"{medians['total_seconds']:.4f} s with conditioning", flush=True)
        totals.append(dict(method=method, **medians))
    metadata = {"device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                "torch": str(torch.__version__), "threads": args.threads, "steps": STEPS, "seed": args.seed,
                "expected_count": COUNTS[level], "case": case.name, "repeats": args.repeats,
                "warmup": args.warmup, "setup_seconds": setup_seconds, "medians": totals,
                "fm_checkpoint": str(args.fm_checkpoint or ASSETS / "models/unconditional.pt"),
                "cfm_checkpoint": str(args.cfm_checkpoint or ASSETS / "models/conditional.pt")}
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "sampling_times.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    (args.out / "summary.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
