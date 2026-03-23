"""
run_resnet50.py
===============
Run ONLY the ResNet-50 family (Quantum + Ablated + Classical).

Usage:
    python run_resnet50.py

ResNet-50 specifics
-------------------
• CNN feature dim    : 2048
• Training time est. : CPU ~18 hrs (5-fold) | GPU ~2.5 hrs
"""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
import train_evaluate_extended as tee

tee.EXPERIMENTS = [
    (tee.QuantumHybridModel, "resnet50", "QuantumHybrid_ResNet50",  True),
    (tee.AblatedHybridModel, "resnet50", "AblatedHybrid_ResNet50",  False),
    (tee.ClassicalModel,     "resnet50", "Classical_ResNet50",       False),
]

if __name__ == "__main__":
    tee.main()


# ─────────────────────────────────────────────────────────────────────────────

"""
run_resnet18.py  (copy this block to a separate file)
===============
Run ONLY the ResNet-18 family — fastest backbone, great for quick checks.

ResNet-18 specifics
-------------------
• CNN feature dim    : 512
• Training time est. : CPU ~8 hrs (5-fold) | GPU ~45 min
"""
# import os, sys
# sys.path.insert(0, os.path.dirname(__file__))
# import train_evaluate_extended as tee
# tee.EXPERIMENTS = [
#     (tee.QuantumHybridModel, "resnet18", "QuantumHybrid_ResNet18",  True),
#     (tee.AblatedHybridModel, "resnet18", "AblatedHybrid_ResNet18",  False),
#     (tee.ClassicalModel,     "resnet18", "Classical_ResNet18",       False),
# ]
# if __name__ == "__main__":
#     tee.main()
