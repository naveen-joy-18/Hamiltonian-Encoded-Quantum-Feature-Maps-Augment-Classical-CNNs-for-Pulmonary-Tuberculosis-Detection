"""
merge_results.py
================
After running all backbone-family scripts, use this to:
  1. Merge all individual results_*.json files into one combined JSON
  2. Produce a single performance_summary_all.csv with every model
  3. Re-run all McNemar tests across the full model set
  4. Print a ranked leaderboard

Usage:
    python merge_results.py

Expected input files in ./outputs/:
    results_extended.json          (if you ran train_evaluate_extended.py)
    results_vgg16.json
    results_resnet50.json          (auto-saved by each run_*.py)
    results_resnet18.json
    results_densenet121.json
    results_mobilenet.json
    ...

Output:
    outputs/results_all.json
    outputs/performance_summary_all.csv
    outputs/statistical_tests_all.csv
"""

import os, json, glob
import numpy as np
import pandas as pd
from itertools import combinations
from scipy import stats

OUTPUT_DIR = "outputs"


def mcnemar_test(y_true, pred_a, pred_b):
    b = sum(1 for t, a, b_ in zip(y_true, pred_a, pred_b) if a != t and b_ == t)
    c = sum(1 for t, a, b_ in zip(y_true, pred_a, pred_b) if a == t and b_ != t)
    if b + c == 0:
        return 0.0, 1.0
    chi2 = (abs(b - c) - 1)**2 / (b + c)
    p    = 1 - stats.chi2.cdf(chi2, df=1)
    return float(chi2), float(p)


def load_all_results():
    """Load and merge all JSON result files from outputs/."""
    merged = {}
    json_files = sorted(glob.glob(os.path.join(OUTPUT_DIR, "results*.json")))
    if not json_files:
        print("[WARN] No results*.json files found in outputs/")
        return merged
    for fp in json_files:
        print(f"  Loading {fp} ...")
        with open(fp) as f:
            data = json.load(f)
        for tag, res in data.items():
            if tag not in merged:
                merged[tag] = res
            else:
                print(f"  [SKIP] Duplicate tag '{tag}' in {fp}, keeping first.")
    print(f"\n  Loaded {len(merged)} model results.")
    return merged


def build_summary_csv(results):
    rows = []
    for tag, res in results.items():
        # Parse model type from tag
        if tag.startswith("QuantumHybrid"):
            model_type = "Quantum Hybrid"
        elif tag.startswith("AblatedHybrid"):
            model_type = "Ablated Hybrid"
        else:
            model_type = "Classical"

        backbone = tag.split("_", 1)[1] if "_" in tag else tag

        row = {
            "Model":          tag,
            "Type":           model_type,
            "Backbone":       backbone,
            "Accuracy":       round(res.get("accuracy",    0), 4),
            "Precision":      round(res.get("precision",   0), 4),
            "Recall":         round(res.get("recall",      0), 4),
            "F1":             round(res.get("f1",          0), 4),
            "AUC":            round(res.get("auc",         0), 4),
            "AUC_std":        round(res.get("std_auc",     0), 4),
            "Sensitivity":    round(res.get("sensitivity", 0), 4),
            "Specificity":    round(res.get("specificity", 0), 4),
            "TrainingTime_s": round(res.get("training_time_s", 0), 0),
        }
        ci_lo = res.get("auc_ci_lo")
        ci_hi = res.get("auc_ci_hi")
        row["AUC_95CI"] = (f"[{ci_lo:.4f}, {ci_hi:.4f}]"
                           if ci_lo and ci_hi else "N/A")
        rows.append(row)

    df = pd.DataFrame(rows).sort_values("AUC", ascending=False)
    return df


def build_mcnemar_csv(results):
    """
    McNemar tests for all pairs that have all_labels/all_preds stored.
    Results without prediction lists (e.g., loaded from truncated JSON)
    are silently skipped.
    """
    tags = [t for t in results if
            "all_labels" in results[t] and "all_preds" in results[t]]
    rows = []
    for a, b in combinations(tags, 2):
        chi2, p = mcnemar_test(
            results[a]["all_labels"],
            results[a]["all_preds"],
            results[b]["all_preds"],
        )
        rows.append({
            "ModelA":           a,
            "ModelB":           b,
            "McNemar_chi2":     round(chi2, 4),
            "p_value":          round(p, 4),
            "significant_0.05": p < 0.05,
        })
    return pd.DataFrame(rows)


def print_leaderboard(summary_df, top_n=10):
    print("\n" + "="*75)
    print(f"  LEADERBOARD — Top {top_n} models by AUC")
    print("="*75)
    cols = ["Model", "AUC", "AUC_std", "F1", "Sensitivity", "Specificity", "Type"]
    print(summary_df[cols].head(top_n).to_string(index=False))
    print()

    # Group summary by type
    print("\n  Mean AUC by Model Type:")
    grp = summary_df.groupby("Type")["AUC"].agg(["mean","std","count"])
    print(grp.to_string())


def main():
    print("\n" + "="*65)
    print("  Merging all experiment results")
    print("="*65)

    results = load_all_results()
    if not results:
        print("[ERROR] No results to merge. Run training scripts first.")
        return

    # Summary CSV
    summary_df = build_summary_csv(results)
    sum_path   = os.path.join(OUTPUT_DIR, "performance_summary_all.csv")
    summary_df.to_csv(sum_path, index=False)
    print(f"\n[SAVED] {sum_path}")

    # McNemar CSV
    mc_df    = build_mcnemar_csv(results)
    mc_path  = os.path.join(OUTPUT_DIR, "statistical_tests_all.csv")
    if not mc_df.empty:
        mc_df.to_csv(mc_path, index=False)
        print(f"[SAVED] {mc_path}")

    # Merged JSON
    json_path = os.path.join(OUTPUT_DIR, "results_all.json")
    # Strip large per-sample arrays for lean JSON
    lean = {}
    for tag, res in results.items():
        lean[tag] = {k: v for k, v in res.items()
                     if k not in ("all_labels","all_probs","all_preds",
                                  "fold_metrics","histories")}
        lean[tag]["roc_fpr"] = res.get("roc_fpr", [])
        lean[tag]["roc_tpr"] = res.get("roc_tpr", [])
    with open(json_path, "w") as f:
        json.dump(lean, f, indent=2)
    print(f"[SAVED] {json_path}")

    print_leaderboard(summary_df)
    print("[DONE]  Ready for visualisation → run visualize_extended.py")


if __name__ == "__main__":
    main()
