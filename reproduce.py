#!/usr/bin/env python3
"""Recompute archived report statistics or rerun the PET reconstruction suites."""
import argparse
import json
from pathlib import Path

from camg.analysis import (
    REFERENCE, archived_report, figure_reconstructions, fixed_strength_timing,
    mlem_tradeoff, random_summary, report_tables, select_validation,
    subject_means, write_csv,
)

# The report uses the unconditional validation-selected policy, also transferred to CFM.
POLICY = {"full": ("constant", .03), "20pct": ("early", .03), "5pct": ("early", .01)}
BASELINE_ETA = {"full": .03, "20pct": .01, "5pct": .01}
BEST_MLEM = {"full": 20, "20pct": 10, "5pct": 5}


def run(args, out):
    import torch

    from camg.reconstruction import (
        ASSETS, COUNTS, ITERATIONS, SCHEDULES, SEEDS, STRENGTHS,
        Measurement, Reconstructor,
    )

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable. Use --device cpu for a functional reproduction.")
    torch.set_num_threads(args.threads)
    runner = Reconstructor(device, conditional=args.suite in ("smoke", "test"))
    rows, mlem_rows, timing_rows = [], [], []
    panels = {}
    options = {"device": device, "torch": str(torch.__version__), "suite": args.suite,
               "seeds": list(SEEDS if args.suite != "smoke" else SEEDS[:1]),
               "policy": POLICY, "steps": 30,
               "initial_noise": "torch.Generator on the selected device"}
    (out / "run_config.json").write_text(json.dumps(options, indent=2) + "\n")
    if args.suite == "random":
        for path in sorted((ASSETS / "random").glob("*.npz")):
            subject, frac = path.name.removesuffix("_measurement.npz").split("_r")
            m = Measurement.read(path)
            base = {"subject": subject, "random_fraction": float(frac)}
            result = runner.mlem(m, (5,), background=m.background)[5]
            rows.append(dict(base, method="MLEM known-r", seed="", **runner.metrics(m, result)))
            for seed in SEEDS:
                for name, schedule, background in (
                    ("Constant-DPS", "constant", m.background),
                    ("CAMG known-r", "early", m.background),
                    ("CAMG ignored-r", "early", 0.),
                ):
                    image = runner.flow(m, seed, schedule, .01, background=background)
                    rows.append(dict(base, method=name, seed=seed, **runner.metrics(m, image)))
            print(f"Completed {path.stem}", flush=True)
            write_csv(out / "random_cases.csv", rows)
        random_summary(rows, out)
        return

    split = "validation" if args.suite == "validation" else "test"
    paths = sorted((ASSETS / "measurements" / split).glob("*.npz"))
    if args.suite == "smoke":
        paths = [path for path in paths if path.name == "subject_43_z60_5pct_measurement.npz"]
    if not paths:
        raise RuntimeError(f"No {split} measurement files found.")
    for path in paths:
        subject, image_id = path.name.removesuffix("_measurement.npz").split("_z")
        z, level = image_id.split("_", 1)
        info = {"subject": subject, "split": split, "slice": int(z), "count_level": level}
        m = Measurement.read(path)
        selected_iterations = (BEST_MLEM[level],) if args.suite == "smoke" else ITERATIONS
        for iteration, rec in runner.mlem(m, selected_iterations).items():
            metrics = runner.metrics(m, rec)
            mlem_rows.append(dict(info, method="MLEM", iteration=iteration, **metrics))
            if iteration == BEST_MLEM[level] and split == "test":
                rows.append(dict(info, method="MLEM", seed="", **metrics))
                if subject == "subject_43" and int(z) == 60:
                    panels[level, "Ground truth"] = m.gt
                    panels[level, "MLEM"] = rec
        if split == "validation":
            for seed in SEEDS:
                for schedule in SCHEDULES:
                    for eta in STRENGTHS:
                        image = runner.flow(m, seed, schedule, eta)
                        rows.append(dict(info, method=schedule, seed=seed, eta=eta,
                                         **runner.metrics(m, image)))
        else:
            condition = runner.condition(m, COUNTS[level])
            camg_schedule, camg_eta = POLICY[level]
            seeds = SEEDS if args.suite == "test" else SEEDS[:1]
            for seed in seeds:
                cache = {}

                def reconstruct(schedule, eta, cond=None):
                    key = (schedule, eta, cond is not None)
                    if key not in cache:
                        cache[key] = runner.flow(m, seed, schedule, eta, condition=cond,
                                                 matched_comparison=cond is not None)
                    return cache[key]

                for name, schedule, eta, cond in (
                    ("Constant-DPS", "constant", BASELINE_ETA[level], None),
                    ("FM + CAMG", camg_schedule, camg_eta, None),
                    ("CFM only", camg_schedule, 0., condition),
                    ("CFM + CAMG", camg_schedule, camg_eta, condition),
                    ("CFM + 25%", camg_schedule, .25 * camg_eta, condition),
                ):
                    image = reconstruct(schedule, eta, cond)
                    rows.append(dict(info, method=name, seed=seed, **runner.metrics(m, image)))
                    if subject == "subject_43" and int(z) == 60 and seed == 101:
                        panels[level, name] = image
                if args.suite == "test":
                    for schedule in SCHEDULES:
                        timing_rows.append(dict(info, method=schedule, seed=seed, eta=.01,
                                                **runner.metrics(m, reconstruct(schedule, .01))))
        print(f"Completed {path.stem}", flush=True)
        write_csv(out / "cases.csv", rows)
        write_csv(out / "mlem_iterations.csv", mlem_rows)

    if args.suite == "validation":
        selected = select_validation(mlem_rows, rows)
        selected["camg"] = {}
        for level in COUNTS:
            def score(schedule):
                eta = selected["guidance"][f"{level}_{schedule}"]
                return sum(subject_means(
                    [r for r in rows if r["count_level"] == level and r["method"] == schedule and r["eta"] == eta],
                    "psnr"
                ))
            schedule = max(SCHEDULES, key=score)
            selected["camg"][level] = {"schedule": schedule,
                                       "strength": selected["guidance"][f"{level}_{schedule}"]}
        (out / "validation_selection.json").write_text(json.dumps(selected, indent=2) + "\n")
    else:
        import numpy as np

        np.savez_compressed(out / "representative_images.npz", **{
            f"{count}/{method}": image for (count, method), image in panels.items()
        })
        figure_reconstructions(panels, out)
        if args.suite == "test":
            write_csv(out / "timing_cases.csv", timing_rows)
            fixed_strength_timing(timing_rows, out)
            report_tables(rows, out)
            mlem_tradeoff(mlem_rows, [r for r in rows if r["method"] == "FM + CAMG"], out)
        else:
            for row in rows:
                print(f"{row['method']:14s} PSNR {row['psnr']:6.3f} dB; "
                      f"ROI bias {row['roi_mean_bias_percent']:+7.3f}%")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("archive", "smoke", "test", "validation", "random"),
                        default="archive")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--out", type=Path, help="New or empty output directory.")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive.")
    out = args.out or REFERENCE.parent / "runs" / args.suite
    if out.exists() and any(out.iterdir()):
        parser.error(f"Output is not empty: {out}. Choose another --out.")
    out.mkdir(parents=True, exist_ok=True)
    if args.suite == "archive":
        rows = archived_report(out)
        for row in rows:
            print(row["count"], "  ".join(f"{k}: {v:.3f}" for k, v in row.items() if k != "count"))
    else:
        run(args, out)
    print(f"Outputs: {out}")


if __name__ == "__main__":
    main()
