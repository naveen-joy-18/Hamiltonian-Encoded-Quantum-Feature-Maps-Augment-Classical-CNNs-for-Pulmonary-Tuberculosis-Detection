"""
run_mobilenet_v3.py
===================
Run ONLY the MobileNetV3-Large family (Quantum + Ablated + Classical).

MobileNetV3-Large specifics
----------------------------
• CNN feature dim    : 960 (before the final classifier linear layer)
• ~5.5 M parameters — fastest quantum-compatible backbone
• Depthwise separable convolutions → very efficient on both CPU and GPU
• Training time est. : CPU ~10 hrs (5-fold) | GPU ~1 hr
• This is the NEW backbone added in the paper extension.
  Rationale: demonstrates quantum advantage on a resource-constrained
  architecture — relevant for edge deployment in low-resource settings.

Architecture note
-----------------
MobileNetV3's classifier is:
  [0] Linear(960 → 1280)
  [1] Hardswish
  [2] Dropout
  [3] Linear(1280 → num_classes)   ← we replace this with Identity

So the feature vector flowing into our fusion head is 1280-d.
"""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
import train_evaluate_extended as tee

tee.EXPERIMENTS = [
    (tee.QuantumHybridModel, "mobilenet_v3_large", "QuantumHybrid_MobileNetV3",  True),
    (tee.AblatedHybridModel, "mobilenet_v3_large", "AblatedHybrid_MobileNetV3",  False),
    (tee.ClassicalModel,     "mobilenet_v3_large", "Classical_MobileNetV3",       False),
]

if __name__ == "__main__":
    tee.main()
