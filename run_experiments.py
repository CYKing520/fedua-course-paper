"""Reproduce the main comparison and gamma ablation for FedUA.

Examples (from the repository root):
    python run_experiments.py --mode main --workers 8
    python run_experiments.py --mode ablation --workers 8

The script uses only NumPy and the Python standard library. Results are written
to results/ as JSON. The tested environment was Python 3.12 / NumPy 2.x.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import fedua_core as core


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)
ALPHAS = (0.05, 0.1, 0.5)
SEEDS = tuple(range(5))


def _run_job(job):
    method, alpha, seed, gamma, prox_mu = job
    r = core.run(
        method=method,
        alpha=alpha,
        seed=seed,
        gamma=gamma,
        prox_mu=prox_mu,
        track_every=10,
    )
    return {
        "method": "fedprox" if prox_mu > 0 else method,
        "alpha": alpha,
        "seed": seed,
        "gamma": gamma,
        "prox_mu": prox_mu,
        "final": round(r["final"], 6),
        "macro_f1": round(r["macro_f1"], 6),
        "class_recall": r["class_recall"],
        "history": r["hist"],
    }


def main_jobs():
    jobs = []
    for alpha in ALPHAS:
        for seed in SEEDS:
            jobs.extend(
                [
                    ("fedavg", alpha, seed, 1.5, 0.0),
                    ("fedavg", alpha, seed, 1.5, 0.01),  # FedProx local objective
                    ("fedmedian", alpha, seed, 1.5, 0.0),
                    ("trimmed", alpha, seed, 1.5, 0.0),
                    ("fedua", alpha, seed, 1.5, 0.0),
                ]
            )
    return jobs


def ablation_jobs():
    jobs = []
    for alpha in ALPHAS:
        for seed in SEEDS:
            jobs.append(("fedavg", alpha, seed, 0.0, 0.0))
            for gamma in (1.0, 1.5, 2.0):
                jobs.append(("fedua", alpha, seed, gamma, 0.0))
    return jobs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["main", "ablation"], default="main")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    jobs = main_jobs() if args.mode == "main" else ablation_jobs()
    started = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(_run_job, jobs))
    name = "main_results.json" if args.mode == "main" else "ablation_results.json"
    (RESULTS / name).write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    grouped = defaultdict(list)
    for r in results:
        gamma = r["gamma"] if r["method"] == "fedua" else None
        grouped[(r["method"], r["alpha"], gamma)].append(r["final"])
    for key, values in sorted(grouped.items(), key=lambda item: str(item[0])):
        mean = sum(values) / len(values)
        print(f"{key}: mean accuracy={mean:.5f} (n={len(values)})")
    print(f"finished {len(results)} runs in {time.time() - started:.1f}s")


if __name__ == "__main__":
    main()
