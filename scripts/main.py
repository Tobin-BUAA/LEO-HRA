"""Run the paper-aligned LEO-HRA main experiments and write CSV outputs."""

import csv
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
METRICS = ["Degree", "Betweenness", "Closeness", "PageRank", "HBC"]
NODE_METRICS = ["degree", "betweenness", "closeness", "pagerank", "hbc_mean"]

if os.environ.get("PYTHONHASHSEED") != "0":
    environment = dict(os.environ)
    environment["PYTHONHASHSEED"] = "0"
    raise SystemExit(
        subprocess.call(
            [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]],
            cwd=ROOT,
            env=environment,
        )
    )

sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from src import leo_hra  # noqa: E402


def _read_rows(path):
    with path.open("r", newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _write_rows(path, fieldnames, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _normalized_auc(points):
    ordered = sorted(points)
    if len(ordered) < 2:
        return 0.0
    x = np.asarray([point[0] for point in ordered], dtype=float)
    y = np.asarray([point[1] for point in ordered], dtype=float)
    width = float(x.max() - x.min())
    if width <= 0:
        return 0.0
    return float(np.trapezoid(y, x) / width)


def _summarize_rq1(result_dir):
    rows = _read_rows(result_dir / "Leo_HBC_Calculation.csv")
    by_node = defaultdict(lambda: defaultdict(list))
    for row in rows:
        node_id = row["node_id"]
        for metric in NODE_METRICS:
            by_node[node_id][metric].append(float(row[metric]))

    matrix_input = np.asarray(
        [
            [float(np.mean(by_node[node][metric])) for metric in NODE_METRICS]
            for node in sorted(by_node)
            if float(np.mean(by_node[node]["hbc_mean"])) > 0.0
        ],
        dtype=float,
    )
    correlation = np.corrcoef(matrix_input, rowvar=False)
    output_rows = []
    for row_index, metric in enumerate(METRICS):
        output_rows.append(
            {
                "metric": metric,
                **{
                    column: float(correlation[row_index, column_index])
                    for column_index, column in enumerate(METRICS)
                },
            }
        )
    _write_rows(
        result_dir / "RQ1_Pearson_Correlation.csv",
        ["metric", *METRICS],
        output_rows,
    )


def _summarize_rq2(result_dir):
    rows = _read_rows(result_dir / "Leo_Attack_Simulation_CIR.csv")
    grouped = defaultdict(list)
    for row in rows:
        if row["time_min"] != "avg":
            continue
        key = (float(row["degradation_ratio"]), row["method"])
        grouped[key].append((float(row["attack_fraction"]), float(row["cir"])))

    auc_rows = [
        {
            "degradation_ratio": degradation,
            "method": method,
            "normalized_auc": _normalized_auc(points),
        }
        for (degradation, method), points in sorted(grouped.items())
    ]
    _write_rows(
        result_dir / "RQ2_Normalized_CIR_AUC.csv",
        ["degradation_ratio", "method", "normalized_auc"],
        auc_rows,
    )

    by_method = defaultdict(list)
    for row in auc_rows:
        by_method[row["method"]].append(float(row["normalized_auc"]))
    averages = {
        method: float(np.mean(values))
        for method, values in by_method.items()
    }
    best_baseline = max(
        (value for method, value in averages.items() if method != "HBC"),
        default=0.0,
    )
    average_rows = []
    for method in METRICS:
        value = averages.get(method, 0.0)
        improvement = (
            (value - best_baseline) / best_baseline
            if method == "HBC" and best_baseline > 0
            else 0.0
        )
        average_rows.append(
            {
                "method": method,
                "mean_normalized_auc": value,
                "hbc_improvement_over_best_baseline": improvement,
            }
        )
    _write_rows(
        result_dir / "RQ2_CIR_AUC_Average.csv",
        [
            "method",
            "mean_normalized_auc",
            "hbc_improvement_over_best_baseline",
        ],
        average_rows,
    )


def _summarize_rq3(result_dir):
    rows = _read_rows(result_dir / "Leo_Attack_Simulation_UIR.csv")
    grouped = defaultdict(list)
    key_fractions = {0.01, 0.02, 0.03, 0.05, 0.10, 0.15}
    key_rows = []
    for row in rows:
        if row["time_min"] != "avg":
            continue
        method = row["method"]
        fraction = float(row["attack_fraction"])
        uir = float(row["uir"])
        grouped[method].append((fraction, uir))
        if any(abs(fraction - target) < 1e-12 for target in key_fractions):
            key_rows.append(
                {
                    "attack_fraction": fraction,
                    "method": method,
                    "uir": uir,
                }
            )

    aucs = {
        method: _normalized_auc(points)
        for method, points in grouped.items()
    }
    best_baseline = max(
        (value for method, value in aucs.items() if method != "HBC"),
        default=0.0,
    )
    auc_rows = []
    for method in METRICS:
        value = aucs.get(method, 0.0)
        auc_rows.append(
            {
                "method": method,
                "normalized_auc": value,
                "hbc_improvement_over_best_baseline": (
                    (value - best_baseline) / best_baseline
                    if method == "HBC" and best_baseline > 0
                    else 0.0
                ),
            }
        )
    _write_rows(
        result_dir / "RQ3_Normalized_UIR_AUC.csv",
        [
            "method",
            "normalized_auc",
            "hbc_improvement_over_best_baseline",
        ],
        auc_rows,
    )
    _write_rows(
        result_dir / "RQ3_UIR_Key_Points.csv",
        ["attack_fraction", "method", "uir"],
        sorted(key_rows, key=lambda row: (row["attack_fraction"], row["method"])),
    )


def summarize_results(result_dir):
    result_dir = Path(result_dir)
    _summarize_rq1(result_dir)
    _summarize_rq2(result_dir)
    _summarize_rq3(result_dir)
    print(f"[Summary] RQ1-RQ3 CSV tables written to {result_dir}")


def main():
    leo_hra.apply_config()
    leo_hra.set_global_seed(12345)
    sim = leo_hra.create_sim()
    leo_hra.run_experiments(sim)
    summarize_results(Path(leo_hra.OUTPUT_DIR))


if __name__ == "__main__":
    main()
