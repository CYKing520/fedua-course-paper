"""Turn the raw JSON records into paper-ready CSV summary tables."""
import csv
import json
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def mean_std(values):
    return st.mean(values), st.stdev(values) if len(values) > 1 else 0.0


def main():
    raw = json.loads((ROOT / "results/main_results.json").read_text(encoding="utf-8"))
    rows = []
    for alpha in (0.05, 0.1, 0.5):
        for method in ("fedavg", "fedprox", "fedmedian", "trimmed", "fedua"):
            rs = [r for r in raw if r["method"] == method and abs(r["alpha"] - alpha) < 1e-9]
            acc_m, acc_s = mean_std([r["final"] for r in rs])
            f1_m, f1_s = mean_std([r["macro_f1"] for r in rs])
            r90 = [next((h["round"] for h in r["history"] if h["acc"] >= 0.90), 101) for r in rs]
            rows.append({
                "alpha": alpha, "method": method, "n_seeds": len(rs),
                "acc_mean_pct": round(acc_m * 100, 3), "acc_std_pct": round(acc_s * 100, 3),
                "macro_f1_mean_pct": round(f1_m * 100, 3), "macro_f1_std_pct": round(f1_s * 100, 3),
                "r90_mean_round": round(st.mean(r90), 1),
            })
    (ROOT / "results/summary_main.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    with (ROOT / "results/summary_main.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    raw2 = json.loads((ROOT / "results/ablation_results.json").read_text(encoding="utf-8"))
    rows2 = []
    for alpha in (0.05, 0.1, 0.5):
        for gamma in (0.0, 1.0, 1.5, 2.0):
            wanted = "fedavg" if gamma == 0.0 else "fedua"
            rs = [r for r in raw2 if r["method"] == wanted and abs(r["alpha"] - alpha) < 1e-9 and abs(r["gamma"] - gamma) < 1e-9]
            m, s = mean_std([r["final"] for r in rs])
            rows2.append({"alpha": alpha, "gamma": gamma, "n_seeds": len(rs), "acc_mean_pct": round(m * 100, 3), "acc_std_pct": round(s * 100, 3)})
    (ROOT / "results/summary_ablation.json").write_text(json.dumps(rows2, indent=2), encoding="utf-8")
    with (ROOT / "results/summary_ablation.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows2[0]))
        w.writeheader()
        w.writerows(rows2)
    print("wrote summary_main.csv and summary_ablation.csv")


if __name__ == "__main__":
    main()
