"""Reproduce RQ4: HBC ranking sensitivity to the weights in Eq. (29)."""

import csv
import os
import sys
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau, rankdata, spearmanr


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from src import config as paper_config  # noqa: E402
from src import leo_hra  # noqa: E402


WEIGHT_SETTINGS = [
    ("Default", "default", 0.50, 0.30, 0.20),
    ("Equal", "equal", 0.33, 0.33, 0.34),
    ("Exposure-heavy", "exposure_heavy", 0.70, 0.20, 0.10),
    ("Fragility-heavy", "fragility_heavy", 0.40, 0.50, 0.10),
    ("Load-pressure-heavy", "load_pressure_heavy", 0.40, 0.20, 0.40),
    ("Balanced", "balanced", 0.40, 0.30, 0.30),
]

OUT_ROOT = Path("results/HBC-Weight-Sensitivity")
SUMMARY_CSV = OUT_ROOT / "RQ4_HBC_Weight_Sensitivity.csv"


def _paper_config_dict():
    keys = leo_hra.REQUIRED_CONFIG_KEYS | leo_hra.OPTIONAL_CONFIG_KEYS
    return {
        key: getattr(paper_config, key)
        for key in keys
        if hasattr(paper_config, key)
    }


def _read_ranking(csv_path):
    scores = {}
    node_types = {}
    with csv_path.open("r", newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        required = {"node_id", "node_type", "hbc_mean"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(
                f"Missing columns in {csv_path}: {', '.join(sorted(missing))}"
            )
        for row in reader:
            node_id = row.get("node_id", "")
            if not node_id:
                continue
            score = float(row.get("hbc_mean", "0") or 0.0)
            scores[node_id] = score if np.isfinite(score) else 0.0
            node_types.setdefault(node_id, row.get("node_type", ""))
    ranking = sorted(scores, key=lambda node: (-scores[node], str(node)))
    return scores, node_types, ranking


def _cache_matches(csv_path, expected_betas):
    if not csv_path.exists():
        return False
    try:
        with csv_path.open("r", newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            required = {
                "node_id",
                "hbc_mean",
                "beta1",
                "beta2",
                "beta3",
                "hbc_definition",
            }
            if not required <= set(reader.fieldnames or []):
                return False
            rows = list(reader)
    except (OSError, csv.Error):
        return False
    if not rows:
        return False
    for row in rows:
        try:
            betas = tuple(float(row[f"beta{idx}"]) for idx in (1, 2, 3))
            hbc = float(row["hbc_mean"])
        except (TypeError, ValueError):
            return False
        if row.get("hbc_definition") != leo_hra.HBC_DEFINITION:
            return False
        if not np.isfinite(hbc):
            return False
        if max(abs(got - expected) for got, expected in zip(betas, expected_betas)) > 1e-12:
            return False
    return True


def _rank_correlations(default_scores, variant_scores):
    common = sorted(set(default_scores) & set(variant_scores), key=str)
    if len(common) < 2:
        return 0.0, 0.0
    default_ranks = rankdata(
        [-default_scores[node] for node in common],
        method="average",
    )
    variant_ranks = rankdata(
        [-variant_scores[node] for node in common],
        method="average",
    )
    spearman = spearmanr(default_ranks, variant_ranks).correlation
    kendall = kendalltau(default_ranks, variant_ranks).correlation
    return (
        float(spearman) if spearman is not None and np.isfinite(spearman) else 0.0,
        float(kendall) if kendall is not None and np.isfinite(kendall) else 0.0,
    )


def _stability(default_ranking, variant_ranking, k):
    default_top = set(default_ranking[:k])
    variant_top = set(variant_ranking[:k])
    denominator = min(k, len(default_top), len(variant_top))
    if denominator <= 0:
        return 0.0
    return len(default_top & variant_top) / float(denominator)


def _top20_type_counts(ranking, node_types):
    top20 = ranking[:20]
    return {
        "top20_feeder_beam": sum(
            node_types.get(node) == "feeder_beam" for node in top20
        ),
        "top20_gateway": sum(
            node_types.get(node) == "gateway" for node in top20
        ),
        "top20_satellite": sum(
            node_types.get(node) == "sat" for node in top20
        ),
    }


def _run_hbc_only(directory, beta1, beta2, beta3):
    output_dir = OUT_ROOT / directory
    hbc_csv = output_dir / "Leo_HBC_Calculation.csv"
    expected_betas = (beta1, beta2, beta3)
    if _cache_matches(hbc_csv, expected_betas):
        print(f"[RQ4] Reusing {hbc_csv}", flush=True)
        return hbc_csv

    config = _paper_config_dict()
    config.update(
        {
            "RUN_HBC_CALCULATION": True,
            "RUN_ATTACK_SIMULATION": False,
            "OUTPUT_DIR": str(output_dir),
            "HBC_BETA1": beta1,
            "HBC_BETA2": beta2,
            "HBC_BETA3": beta3,
        }
    )
    leo_hra.apply_config_dict(config)
    leo_hra.set_global_seed(12345)
    sim = leo_hra.create_sim()
    leo_hra.run_experiments(sim)
    if not hbc_csv.exists():
        raise FileNotFoundError(f"Missing HBC output: {hbc_csv}")
    return hbc_csv


def _write_summary(rows):
    SUMMARY_CSV.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "setting",
        "beta1",
        "beta2",
        "beta3",
        "spearman",
        "kendall",
        "stability_at_10",
        "stability_at_20",
        "stability_at_50",
        "top20_feeder_beam",
        "top20_gateway",
        "top20_satellite",
    ]
    with SUMMARY_CSV.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    run_outputs = {}
    for label, directory, beta1, beta2, beta3 in WEIGHT_SETTINGS:
        print(f"[RQ4] {label}: beta=({beta1}, {beta2}, {beta3})", flush=True)
        run_outputs[label] = _run_hbc_only(directory, beta1, beta2, beta3)

    rankings = {
        label: _read_ranking(path)
        for label, path in run_outputs.items()
    }
    default_scores, _, default_ranking = rankings["Default"]

    rows = []
    for label, _directory, beta1, beta2, beta3 in WEIGHT_SETTINGS:
        scores, node_types, ranking = rankings[label]
        if label == "Default":
            spearman, kendall = 1.0, 1.0
        else:
            spearman, kendall = _rank_correlations(default_scores, scores)
        rows.append(
            {
                "setting": label,
                "beta1": beta1,
                "beta2": beta2,
                "beta3": beta3,
                "spearman": spearman,
                "kendall": kendall,
                "stability_at_10": _stability(default_ranking, ranking, 10),
                "stability_at_20": _stability(default_ranking, ranking, 20),
                "stability_at_50": _stability(default_ranking, ranking, 50),
                **_top20_type_counts(ranking, node_types),
            }
        )

    _write_summary(rows)
    print(f"[RQ4] summary={SUMMARY_CSV}")


if __name__ == "__main__":
    main()
