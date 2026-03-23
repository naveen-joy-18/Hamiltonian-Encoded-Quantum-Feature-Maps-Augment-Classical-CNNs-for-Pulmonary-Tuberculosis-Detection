"""
run_resnet18.py
===============
Run ONLY the ResNet-18 family (Quantum + Ablated + Classical).
Lightest backbone — recommended for initial debugging and smoke-testing.

ResNet-18 specifics
-------------------
• CNN feature dim    : 512
• ~11 M parameters   (vs 25 M for ResNet50)
• Training time est. : CPU ~8 hrs (5-fold) | GPU ~45 min
"""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
import train_evaluate_extended as tee

tee.EXPERIMENTS = [
    (tee.QuantumHybridModel, "resnet18", "QuantumHybrid_ResNet18",  True),
    (tee.AblatedHybridModel, "resnet18", "AblatedHybrid_ResNet18",  False),
    (tee.ClassicalModel,     "resnet18", "Classical_ResNet18",       False),
]

if __name__ == "__main__":
    tee.main()
