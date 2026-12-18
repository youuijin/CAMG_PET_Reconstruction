"""Equal-subject aggregation and table and figure exports for the report."""
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "reference"
LEVELS = ("full", "20pct", "5pct")
LABELS = dict(zip(LEVELS, ("500k", "100k", "25k")))
METRICS = ("psnr", "ssim", "nmse", "roi_mean_bias_percent", "sinogram_residual_rmse")
METHODS = ("MLEM", "Constant-DPS", "FM + CAMG", "CFM only", "CFM + CAMG", "CFM + 25%")
ITERATIONS = (5, 10, 20, 50, 100, 200)
STRENGTHS = (.003, .01, .03, .06, .1)
SCHEDULES = ("constant", "early")


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No data for {path}")
    with path.open("w", newline="") as stream:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def subject_means(rows, metric):
    subjects = defaultdict(list)
    for row in rows:
        value = float(row[metric])
        subjects[row["subject"]].append(value)
    return [mean(values) for values in subjects.values()]


def summarize(rows, keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)
    outputs = []
    for key, group in groups.items():
        result = dict(zip(keys, key))
        result["n_subjects"] = len({row["subject"] for row in group})
        for metric in METRICS:
            values = subject_means(group, metric)
            result[f"{metric}_mean"] = mean(values)
            result[f"{metric}_sd_subject"] = stdev(values) if len(values) > 1 else ""
        outputs.append(result)
    return outputs


def select_validation(mlem, flow):
    """Rank each schedule independently, using subject means and validation only."""
    policy, mlem_iterations = {}, {}
    for level in LEVELS:
        m = [r for r in mlem if r["count_level"] == level and r["split"] == "validation"]
        f = [r for r in flow if r["count_level"] == level and r["split"] == "validation"]
        mlem_iterations[level] = max(
            ITERATIONS, key=lambda i: mean(subject_means(
                [r for r in m if int(r["iteration"]) == i], "psnr"))
        )
        for schedule in SCHEDULES:
            policy[f"{level}_{schedule}"] = max(
                STRENGTHS, key=lambda eta: mean(subject_means(
                    [r for r in f if r["method"] == schedule and float(r["eta"]) == eta], "psnr"))
            )
    return {"mlem_iterations": mlem_iterations, "guidance": policy}


def report_tables(rows, out):
    summary = summarize(rows, ("count_level", "method"))
    indexed = {(r["count_level"], r["method"]): r for r in summary}
    table1 = []
    for level in LEVELS:
        table1.append({"count": LABELS[level], **{
            method: indexed[level, method]["psnr_mean"] for method in METHODS[:-1]
        }})
    table1.append({"count": "Average", **{
        method: mean(row[method] for row in table1) for method in METHODS[:-1]
    }})
    write_csv(out / "table1_psnr.csv", table1)
    order = ("MLEM", "FM + CAMG", "CFM + CAMG", "CFM + 25%", "CFM only")
    write_csv(out / "table2_metrics.csv", [indexed[level, meth] for level in LEVELS for meth in order])
    return table1


def mlem_tradeoff(mlem, camg_rows, out):
    groups = [
        (i, [r for r in mlem if int(r["iteration"]) == i and r["count_level"] == "5pct"
             and r["split"] == "test"])
        for i in ITERATIONS
    ]
    groups.append(("CAMG", [r for r in camg_rows if r["count_level"] == "5pct"]))
    result = []
    for it, rows in groups:
        rows = [dict(r, abs_bias=abs(float(r["roi_mean_bias_percent"]))) for r in rows]
        result.append({"setting": it, "psnr": mean(subject_means(rows, "psnr")),
                       "mean_absolute_roi_bias": mean(subject_means(rows, "abs_bias"))})
    write_csv(out / "tradeoff_25k.csv", result)
    fig, ax = plt.subplots(figsize=(5.5, 2.47), layout="constrained")
    x = [r["mean_absolute_roi_bias"] for r in result[:-1]]
    y = [r["psnr"] for r in result[:-1]]
    ax.plot(x, y, "-o", color="#28679b", lw=1.4, ms=4, label="MLEM iteration sweep")
    ax.scatter(x[0], y[0], facecolors="white", edgecolors="#28679b",
               linewidths=1.5, s=32, label="Validation-selected MLEM", zorder=3)
    camg = result[-1]
    ax.scatter(camg["mean_absolute_roi_bias"], camg["psnr"], marker="*",
               color="#c55a11", s=120, label="CAMG", zorder=4)
    for x0, y0, it in zip(x, y, ITERATIONS):
        ax.annotate(it, (x0, y0), xytext=(-4, 5) if it == 5 else (5, -1),
                    textcoords="offset points", size=8, ha="right" if it == 5 else "left")
    ax.set(xlabel="Mean absolute high-uptake ROI bias (%)", ylabel="PSNR (dB)",
           xlim=(10.5, 38.5), ylim=(3.1, 16.7))
    ax.grid(alpha=.24)
    ax.tick_params(labelsize=8)
    ax.legend(loc="lower right", fontsize=7.8, frameon=False)
    fig.savefig(out / "figure2_tradeoff.pdf")
    plt.close(fig)


def figure_reconstructions(panels, out):
    order = ("Ground truth", *METHODS[:-1])
    levels = tuple(level for level in LEVELS if (level, "Ground truth") in panels)
    if not levels:
        return
    fig, axes = plt.subplots(len(levels) + 1, len(order), figsize=(6.5, 1.04 * (len(levels) + 1)),
                             squeeze=False)
    fig.subplots_adjust(left=.092, right=.90, bottom=.025, top=.91, wspace=.04, hspace=.07)
    for i, level in enumerate(levels):
        for j, method in enumerate(order):
            ax = axes[i, j]
            activity = ax.imshow(np.rot90(panels[level, method], -1), vmin=0, vmax=128,
                                 cmap="hot", interpolation="nearest")
            ax.set_axis_off()
            if i == 0:
                ax.set_title(method, fontsize=8, pad=4)
        axes[i, 0].text(-.1, .5, LABELS[level], transform=axes[i, 0].transAxes,
                        ha="right", va="center", fontsize=8)
    level = levels[-1]
    for j, method in enumerate(order):
        ax = axes[-1, j]
        ax.set_axis_off()
        if j:
            error = panels[level, method] - panels[level, "Ground truth"]
            difference = ax.imshow(np.rot90(error, -1), vmin=-64, vmax=64,
                                   cmap="coolwarm", interpolation="nearest")
    axes[-1, 0].text(-.1, .5, f"{LABELS[level]} error", transform=axes[-1, 0].transAxes,
                     ha="right", va="center", fontsize=8)
    for image, rect, ticks in [(activity, [.925, .58, .016, .29], [0, 64, 128]),
                               (difference, [.925, .05, .016, .18], [-64, 0, 64])]:
        bar = fig.colorbar(image, cax=fig.add_axes(rect), ticks=ticks)
        bar.ax.tick_params(labelsize=7)
    fig.savefig(out / "figure1_reconstructions.pdf", dpi=240)
    plt.close(fig)


def fixed_strength_timing(flow, out):
    table = []
    for level in LEVELS:
        result = {"count": LABELS[level], "eta": .01}
        for schedule in SCHEDULES:
            subset = [r for r in flow if r["split"] == "test" and r["count_level"] == level
                      and r["method"] == schedule and float(r["eta"]) == .01]
            result[f"{schedule}_psnr"] = mean(subject_means(subset, "psnr"))
        result["early_minus_constant_psnr"] = result["early_psnr"] - result["constant_psnr"]
        table.append(result)
    write_csv(out / "timing_at_eta_001.csv", table)


def random_summary(rows, out):
    summary = summarize(rows, ("random_fraction", "method"))
    write_csv(out / "random_summary.csv", summary)
    return summary


def archived_report(out):
    """Recompute the original statistics without loading the PyTorch checkpoints."""
    flow = read_csv(REFERENCE / "flow_sweep.csv")
    mlem = read_csv(REFERENCE / "mlem_iterations.csv")
    chosen = select_validation(mlem, flow)
    expected = json.loads((REFERENCE / "selection.json").read_text())
    if any(chosen[key] != expected[key] for key in chosen):
        raise ValueError(f"Selections differ from the report: {chosen}")
    (out / "validation_selection.json").write_text(json.dumps(chosen, indent=2) + "\n")
    name_map = {"MLEM (saved)": "MLEM", "CAMG (saved)": "FM + CAMG",
                "CFM only": "CFM only", "CFM + same guidance": "CFM + CAMG",
                "CFM + weak guidance": "CFM + 25%"}
    rows = [dict(r, method=name_map[r["method"]])
            for r in read_csv(REFERENCE / "conditional_cases.csv") if r["method"] in name_map]
    rows.extend(dict(r, method="Constant-DPS") for r in flow
                if r["split"] == "test" and r["method"] == "constant"
                and float(r["eta"]) == chosen["guidance"][r["count_level"] + "_constant"])
    table1 = report_tables(rows, out)
    mlem_tradeoff(mlem, [r for r in rows if r["method"] == "FM + CAMG"], out)
    fixed_strength_timing(flow, out)
    random_summary(read_csv(REFERENCE / "random_cases.csv"), out)
    return table1
