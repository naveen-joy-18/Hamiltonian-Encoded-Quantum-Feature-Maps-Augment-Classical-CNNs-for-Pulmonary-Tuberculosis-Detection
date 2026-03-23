"""
run_densenet121.py
==================
Run ONLY the DenseNet-121 family (Quantum + Ablated + Classical).

DenseNet-121 specifics
----------------------
• CNN feature dim    : 1024
• Dense connectivity promotes feature reuse — tends to produce high recall
• Training time est. : CPU ~22 hrs (5-fold) | GPU ~3 hrs
• Note: DenseNet's dense connectivity increases memory usage per batch.
  If you hit OOM on GPU, reduce batch_size to 8 in CFG.
"""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
import train_evaluate_extended as tee

tee.EXPERIMENTS = [
    (tee.QuantumHybridModel, "densenet121", "QuantumHybrid_DenseNet121",  True),
    (tee.AblatedHybridModel, "densenet121", "AblatedHybrid_DenseNet121",  False),
    (tee.ClassicalModel,     "densenet121", "Classical_DenseNet121",       False),
]

if __name__ == "__main__":
    tee.main()
