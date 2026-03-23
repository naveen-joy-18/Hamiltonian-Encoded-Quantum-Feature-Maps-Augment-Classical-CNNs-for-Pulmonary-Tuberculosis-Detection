"""
run_vgg16.py
============
Run ONLY the VGG16 family (Quantum + Ablated + Classical) using the
shared framework in train_evaluate_extended.py.

Usage:
    python run_vgg16.py

Outputs → ./outputs/
    QuantumHybrid_VGG16_best.pth
    AblatedHybrid_VGG16_best.pth
    Classical_VGG16_best.pth
    results_vgg16.json
    performance_summary_vgg16.csv
    statistical_tests_vgg16.csv

VGG16 specifics
---------------
• CNN feature dim    : 4096  (from classifier minus last linear)
• Quantum branch     : 4-qubit PennyLane circuit, lr × 0.3
• Ablated branch     : Sobel texture MLP (3→64→128)
• Training anomaly   : VGG16 is the largest backbone (~138M params).
  On CPU, each fold takes ~6–8 hrs. On a single GPU (T4/A100) ~45–90 min.
  Total 5-fold training expected time: CPU ~35 hrs | GPU ~5 hrs.
  Consider reducing num_epochs=30 for initial runs if time is limited.
"""

import os, sys
sys.path.insert(0, os.path.dirname(__file__))

# Monkey-patch the experiment list to VGG16 only before importing main
import train_evaluate_extended as tee

tee.EXPERIMENTS = [
    (tee.QuantumHybridModel, "vgg16", "QuantumHybrid_VGG16",  True),
    (tee.AblatedHybridModel, "vgg16", "AblatedHybrid_VGG16",  False),
    (tee.ClassicalModel,     "vgg16", "Classical_VGG16",       False),
]

# Redirect output files
tee.CFG["output_dir"] = "outputs"
_orig_main = tee.main

def patched_main():
    import json, pandas as pd
    results = _orig_main()
    # Also save with vgg16-specific filename
    if results:
        import os, json
        jr = {}
        for tag, res in results.items():
            jr[tag] = {k: v for k, v in res.items()
                       if k not in ("all_labels","all_probs","all_preds",
                                    "fold_metrics","histories")}
            jr[tag]["roc_fpr"] = res.get("roc_fpr", [])
            jr[tag]["roc_tpr"] = res.get("roc_tpr", [])
        with open(os.path.join(tee.CFG["output_dir"], "results_vgg16.json"), "w") as f:
            json.dump(jr, f, indent=2)
    return results

tee.main = patched_main

if __name__ == "__main__":
    tee.main()
