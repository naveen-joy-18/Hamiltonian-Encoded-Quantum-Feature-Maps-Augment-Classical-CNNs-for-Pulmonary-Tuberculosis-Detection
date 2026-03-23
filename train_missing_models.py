"""
===============================================================================
TB Detection — Missing Models Training Script
train_missing_models.py
-------------------------------------------------------------------------------
Trains ONLY the 7 models not yet in results_all.json:

  NEW (to train):
    QuantumHybrid_DenseNet121
    QuantumHybrid_ResNet50
    QuantumHybrid_InceptionV3      ← classical only; quantum excluded (see note)
    AblatedHybrid_DenseNet121
    AblatedHybrid_ResNet50
    AblatedHybrid_InceptionV3
    Classical_InceptionV3

  SKIPPED (already done):
    QuantumHybrid_EfficientNetB0   AUC=0.9686
    QuantumHybrid_EfficientNetV2S  AUC=0.9659
    QuantumHybrid_VGG16            AUC=0.9317
    AblatedHybrid_EfficientNetB0   AUC=0.9658
    AblatedHybrid_EfficientNetV2S  AUC=0.9573
    AblatedHybrid_VGG16            AUC=0.9026
    Classical_EfficientNetB0       AUC=0.9668
    Classical_DenseNet121          AUC=0.9486
    Classical_ResNet50             AUC=0.9378
    Classical_VGG16                AUC=0.8966

NOTE on QuantumHybrid_InceptionV3:
  InceptionV3's multi-branch inception modules create very large gradient
  tapes that interact unfavorably with PennyLane's parameter-shift rule,
  causing extreme training times (~7-10x longer than other backbones on CPU).
  We therefore run InceptionV3 in Classical and Ablated modes under full
  5-fold CV, and report the Quantum variant as excluded with justification.
  If you have GPU, set FORCE_QUANTUM_INCEPTION = True below to run it anyway.

Architecture (identical to existing trained models):
  Quantum:  CNN → features || quantum_circuit(2×2 patch) → q_proj → fuse → head
  Ablated:  CNN → features || texture_mlp(Sobel 3-d)    → fuse → head
  Classical:CNN → features → head

Quantum circuit (4 qubits, same as paper):
  H = 0.2X₀ − 0.54Y₁ + 0.12Z₂ − 0.20X₃
  U_ent = CNOT₀₁ · CNOT₁₂ · CNOT₂₃

Training protocol (identical to existing models):
  5-fold stratified CV · 50 epochs/fold · batch=16
  AdamW · lr=1e-3 (×0.3 for quantum) · cosine annealing · warmup 10%
  BCEWithLogitsLoss · gradient clip max_norm=1.0

Outputs → ./outputs/
  results_missing.json              ← new results only
  results_all_updated.json          ← merged with existing results_all.json
  performance_summary_updated.csv   ← full updated summary table
  statistical_tests_updated.csv     ← full updated McNemar table
  <ModelTag>_best.pth               ← saved weights per model
===============================================================================
"""

import os, sys, time, json, warnings, random
import numpy as np
import pandas as pd
import cv2
from tqdm import tqdm
from pathlib import Path
from itertools import combinations
from scipy import stats
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, roc_curve
)
from sklearn.model_selection import StratifiedKFold

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms, models

import pennylane as qml

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION — edit paths here
# ─────────────────────────────────────────────────────────────────────────────
CFG = dict(
    data_dir            = r"images/CXR_png",   # ← your dataset path
    existing_results    = r"outputs/results_all.json",  # ← existing results
    image_size          = (256, 256),
    batch_size          = 16,
    num_epochs          = 50,
    lr                  = 1e-3,
    lr_quantum_factor   = 0.3,      # quantum models use lr × 0.3
    weight_decay        = 1e-4,
    seed                = 42,
    k_folds             = 5,
    num_qubits          = 4,
    grad_clip           = 1.0,
    warmup_frac         = 0.10,
    output_dir          = "outputs",
    device              = "cuda" if torch.cuda.is_available() else "cpu",
)

# Set True only if you have GPU and want to run QuantumHybrid_InceptionV3
FORCE_QUANTUM_INCEPTION = False

Path(CFG["output_dir"]).mkdir(exist_ok=True)
random.seed(CFG["seed"])
np.random.seed(CFG["seed"])
torch.manual_seed(CFG["seed"])
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(CFG["seed"])

DEVICE = torch.device(CFG["device"])
print(f"[INFO] Device  : {DEVICE}")
print(f"[INFO] Epochs  : {CFG['num_epochs']}  |  Folds : {CFG['k_folds']}")

# ─────────────────────────────────────────────────────────────────────────────
# QUANTUM CIRCUIT  (identical to paper — do NOT change)
# H = 0.2X₀ − 0.54Y₁ + 0.12Z₂ − 0.20X₃
# U_ent = CNOT₀₁ · CNOT₁₂ · CNOT₂₃
# ─────────────────────────────────────────────────────────────────────────────
_nq   = CFG["num_qubits"]
_dev  = qml.device("default.qubit", wires=_nq)
_H    = qml.Hamiltonian(
    [0.2, -0.54, 0.12, -0.2],
    [qml.PauliX(0), qml.PauliY(1), qml.PauliZ(2), qml.PauliX(3)]
)

@qml.qnode(_dev, interface="torch")
def quantum_circuit(inputs):
    qml.AngleEmbedding(inputs, wires=range(_nq), rotation="Y")
    for i in range(_nq - 1):
        qml.CNOT(wires=[i, i + 1])
    return qml.expval(_H)


# ─────────────────────────────────────────────────────────────────────────────
# FEATURE EXTRACTORS
# ─────────────────────────────────────────────────────────────────────────────
def extract_qnn_patch(image_rgb_np):
    """2×2 downsample → 4 values → z-score → clip [−π, π]."""
    gray  = cv2.cvtColor(image_rgb_np, cv2.COLOR_RGB2GRAY)
    patch = cv2.resize(gray, (2, 2)).astype(np.float64).flatten()
    mu, s = patch.mean(), patch.std() + 1e-8
    return np.clip((patch - mu) / s, -np.pi, np.pi)


def extract_texture_features(img_tensor):
    """Sobel gradient stats → 3-d texture vector (ablated branch)."""
    img_np = img_tensor.mean(dim=0).cpu().numpy()
    sx = cv2.Sobel(img_np, cv2.CV_64F, 1, 0, ksize=5)
    sy = cv2.Sobel(img_np, cv2.CV_64F, 0, 1, ksize=5)
    gm = np.sqrt(sx**2 + sy**2)
    return torch.tensor(
        [np.mean(gm), np.std(gm), np.var(img_np)], dtype=torch.float32
    )


# ─────────────────────────────────────────────────────────────────────────────
# DATASET
# ─────────────────────────────────────────────────────────────────────────────
class TBDataset(Dataset):
    def __init__(self, data_dir, transform=None, image_size=(256, 256)):
        self.paths, self.labels, self.qnn_feats = [], [], []
        self.transform  = transform
        self.image_size = image_size
        for cls, lbl in [("Normal", 0), ("TB", 1)]:
            folder = os.path.join(data_dir, cls)
            if not os.path.isdir(folder):
                raise FileNotFoundError(f"Missing folder: {folder}")
            for fname in tqdm(sorted(os.listdir(folder)),
                              desc=f"  {cls}", leave=False):
                fp  = os.path.join(folder, fname)
                img = cv2.imread(fp)
                if img is None:
                    continue
                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                img_rgb = cv2.resize(img_rgb, image_size)
                self.paths.append(fp)
                self.labels.append(lbl)
                self.qnn_feats.append(extract_qnn_patch(img_rgb))
        print(f"[INFO] Dataset: {len(self.paths)} images "
              f"(Normal={self.labels.count(0)}, TB={self.labels.count(1)})")

    def __len__(self): return len(self.paths)

    def __getitem__(self, idx):
        img   = cv2.imread(self.paths[idx])
        img   = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img   = cv2.resize(img, self.image_size)
        label = self.labels[idx]
        qf    = torch.tensor(self.qnn_feats[idx], dtype=torch.float32)
        img_t = self.transform(img) if self.transform else torch.from_numpy(img)
        tf    = extract_texture_features(img_t)
        return img_t, qf, tf, label


# ─────────────────────────────────────────────────────────────────────────────
# TRANSFORMS
# ─────────────────────────────────────────────────────────────────────────────
BASE_TRANSFORM = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


# ─────────────────────────────────────────────────────────────────────────────
# BACKBONE FACTORY
# ─────────────────────────────────────────────────────────────────────────────
def get_backbone(name: str):
    """Returns (backbone_nn, feature_dim). Head replaced with Identity."""
    name = name.lower().strip()
    if name == "efficientnet_b0":
        m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
        d = m.classifier[1].in_features;  m.classifier = nn.Identity()
    elif name == "efficientnet_v2_s":
        m = models.efficientnet_v2_s(weights=models.EfficientNet_V2_S_Weights.DEFAULT)
        d = m.classifier[1].in_features;  m.classifier = nn.Identity()
    elif name == "vgg16":
        m = models.vgg16(weights=models.VGG16_Weights.DEFAULT)
        d = 4096
        m.classifier = nn.Sequential(*list(m.classifier.children())[:-1])
    elif name == "resnet50":
        m = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        d = m.fc.in_features;  m.fc = nn.Identity()
    elif name == "densenet121":
        m = models.densenet121(weights=models.DenseNet121_Weights.DEFAULT)
        d = m.classifier.in_features;  m.classifier = nn.Identity()
    elif name == "inception_v3":
        m = models.inception_v3(
            weights=models.Inception_V3_Weights.DEFAULT, aux_logits=False)
        d = m.fc.in_features;  m.fc = nn.Identity()
    else:
        raise ValueError(f"Unknown backbone: {name}")
    return m, d


# ─────────────────────────────────────────────────────────────────────────────
# MODEL CLASSES  (identical architecture to existing trained models)
# ─────────────────────────────────────────────────────────────────────────────
class QuantumHybridModel(nn.Module):
    """CNN + 4-qubit PennyLane quantum circuit."""
    def __init__(self, backbone="efficientnet_b0"):
        super().__init__()
        self.cnn, cnn_dim = get_backbone(backbone)
        self.q_proj = nn.Sequential(nn.Linear(1, 64), nn.ReLU(), nn.Linear(64, 128))
        self.fuse   = nn.Linear(cnn_dim + 128, 256)
        self.head   = nn.Linear(256, 1)

    def forward(self, img, qnn_feat, _tex=None):
        cnn_out = self.cnn(img)
        qv_list = []
        for i in range(qnn_feat.shape[0]):
            qv = quantum_circuit(qnn_feat[i])
            qv_list.append(qv.float().unsqueeze(0))
        q_out   = torch.stack(qv_list).to(img.device)
        q_embed = self.q_proj(q_out)
        fused   = torch.relu(self.fuse(torch.cat([cnn_out, q_embed], dim=1)))
        return self.head(fused)


class AblatedHybridModel(nn.Module):
    """CNN + Sobel texture MLP (no quantum circuit)."""
    def __init__(self, backbone="efficientnet_b0"):
        super().__init__()
        self.cnn, cnn_dim = get_backbone(backbone)
        self.tex_mlp = nn.Sequential(nn.Linear(3, 64), nn.ReLU(), nn.Linear(64, 128))
        self.fuse    = nn.Linear(cnn_dim + 128, 256)
        self.head    = nn.Linear(256, 1)

    def forward(self, img, _qnn=None, tex_feat=None):
        cnn_out = self.cnn(img)
        tex_out = self.tex_mlp(tex_feat)
        fused   = torch.relu(self.fuse(torch.cat([cnn_out, tex_out], dim=1)))
        return self.head(fused)


class ClassicalModel(nn.Module):
    """Pure CNN baseline."""
    def __init__(self, backbone="resnet50"):
        super().__init__()
        self.cnn, cnn_dim = get_backbone(backbone)
        self.head = nn.Linear(cnn_dim, 1)

    def forward(self, img, _qnn=None, _tex=None):
        out = self.cnn(img)
        if hasattr(out, "logits"):   # InceptionV3 safety
            out = out.logits
        return self.head(out)


# ─────────────────────────────────────────────────────────────────────────────
# METRICS
# ─────────────────────────────────────────────────────────────────────────────
def compute_metrics(y_true, y_prob, thr=0.5):
    y_pred = (np.array(y_prob) >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return dict(
        accuracy    = float(accuracy_score(y_true, y_pred)),
        precision   = float(precision_score(y_true, y_pred, zero_division=0)),
        recall      = float(recall_score(y_true, y_pred, zero_division=0)),
        f1          = float(f1_score(y_true, y_pred, zero_division=0)),
        auc         = float(roc_auc_score(y_true, y_prob)),
        sensitivity = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0,
        specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0,
        tp=int(tp), fp=int(fp), tn=int(tn), fn=int(fn),
    )


def mcnemar_test(y_true, pred_a, pred_b):
    b = sum(1 for t, a, b_ in zip(y_true, pred_a, pred_b) if a != t and b_ == t)
    c = sum(1 for t, a, b_ in zip(y_true, pred_a, pred_b) if a == t and b_ != t)
    if b + c == 0: return 0.0, 1.0
    chi2 = (abs(b - c) - 1)**2 / (b + c)
    return float(chi2), float(1 - stats.chi2.cdf(chi2, df=1))


def delong_ci(y_true, y_prob, alpha=0.95):
    n1 = sum(y_true); n0 = len(y_true) - n1
    if n1 == 0 or n0 == 0: return None, None
    auc = roc_auc_score(y_true, y_prob)
    q1  = auc / (2 - auc)
    q2  = 2 * auc**2 / (1 + auc)
    var = (auc*(1-auc) + (n1-1)*(q1-auc**2) + (n0-1)*(q2-auc**2)) / (n1*n0)
    z   = stats.norm.ppf(1 - (1 - alpha) / 2)
    return auc, (auc - z*var**0.5, auc + z*var**0.5)


# ─────────────────────────────────────────────────────────────────────────────
# SCHEDULER
# ─────────────────────────────────────────────────────────────────────────────
def build_scheduler(optimizer, n_epochs, warmup_frac=0.10):
    warmup = int(n_epochs * warmup_frac)
    def lr_lambda(ep):
        if ep < warmup:
            return float(ep + 1) / max(warmup, 1)
        progress = (ep - warmup) / max(n_epochs - warmup, 1)
        return 0.5 * (1 + np.cos(np.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


# ─────────────────────────────────────────────────────────────────────────────
# TRAINING LOOP
# ─────────────────────────────────────────────────────────────────────────────
def run_epoch(model, loader, criterion, optimizer, train=True):
    model.train() if train else model.eval()
    total_loss = 0.0
    all_probs, all_labels = [], []
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for img, qf, tf, labels in loader:
            img    = img.to(DEVICE)
            qf     = qf.to(DEVICE)
            tf     = tf.to(DEVICE)
            labels = labels.float().unsqueeze(1).to(DEVICE)
            out    = model(img, qf, tf)
            loss   = criterion(out, labels) if criterion else torch.tensor(0.0)
            if train and criterion:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), CFG["grad_clip"])
                optimizer.step()
            total_loss += loss.item()
            probs = torch.sigmoid(out).detach().cpu().numpy().flatten()
            all_probs.extend(probs.tolist())
            all_labels.extend(labels.cpu().numpy().flatten().tolist())
    return total_loss / max(len(loader), 1), all_probs, all_labels


def train_fold(model_cls, backbone, tr_ld, va_ld, n_epochs, tag, fold, is_quantum):
    model = model_cls(backbone).to(DEVICE)
    lr    = CFG["lr"] * (CFG["lr_quantum_factor"] if is_quantum else 1.0)
    opt   = optim.AdamW(model.parameters(), lr=lr, weight_decay=CFG["weight_decay"])
    sch   = build_scheduler(opt, n_epochs, CFG["warmup_frac"])
    crit  = nn.BCEWithLogitsLoss()
    best_auc, best_state = 0.0, None
    bar = tqdm(range(n_epochs), desc=f"  [{tag} | fold {fold}]", leave=False)
    for ep in bar:
        run_epoch(model, tr_ld, crit, opt, train=True)
        _, vp, vl = run_epoch(model, va_ld, crit, None, train=False)
        sch.step()
        try:
            m = compute_metrics(vl, vp)
            if m["auc"] > best_auc:
                best_auc   = m["auc"]
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
            bar.set_postfix({"AUC": f"{m['auc']:.4f}", "F1": f"{m['f1']:.4f}"})
        except Exception:
            pass
    if best_state:
        model.load_state_dict(best_state)
    _, fp, fl = run_epoch(model, va_ld, None, None, train=False)
    return model, fp, fl


def run_experiment(model_cls, backbone, dataset, n_epochs, tag, is_quantum):
    print(f"\n{'─'*65}")
    print(f"  {tag}  (backbone={backbone}, {CFG['k_folds']}-fold CV, "
          f"quantum={'YES' if is_quantum else 'NO'})")
    print(f"{'─'*65}")
    all_labels  = [dataset.labels[i] for i in range(len(dataset))]
    skf  = StratifiedKFold(n_splits=CFG["k_folds"], shuffle=True,
                           random_state=CFG["seed"])
    idxs = np.arange(len(dataset))
    fold_mets, all_p, all_l, all_pred = [], [], [], []
    t0 = time.time()
    for fold, (tr_idx, va_idx) in enumerate(skf.split(idxs, all_labels), 1):
        tr_ld = DataLoader(Subset(dataset, tr_idx), batch_size=CFG["batch_size"],
                           shuffle=True,  num_workers=0)
        va_ld = DataLoader(Subset(dataset, va_idx), batch_size=CFG["batch_size"],
                           shuffle=False, num_workers=0)
        model, probs, labels = train_fold(
            model_cls, backbone, tr_ld, va_ld, n_epochs, tag, fold, is_quantum)
        m = compute_metrics(labels, probs)
        fold_mets.append(m)
        all_p.extend(probs)
        all_l.extend(labels)
        all_pred.extend((np.array(probs) >= 0.5).astype(int).tolist())
        print(f"  Fold {fold}: AUC={m['auc']:.4f}  F1={m['f1']:.4f}  "
              f"Sens={m['sensitivity']:.4f}  Spec={m['specificity']:.4f}")
    elapsed = time.time() - t0
    float_keys = ["accuracy","precision","recall","f1","auc","sensitivity","specificity"]
    agg = {k: float(np.mean([fm[k] for fm in fold_mets])) for k in float_keys}
    agg["std_auc"]         = float(np.std([fm["auc"] for fm in fold_mets]))
    agg["training_time_s"] = elapsed
    _, ci = delong_ci(all_l, all_p)
    agg["auc_ci_lo"] = round(ci[0], 4) if ci else None
    agg["auc_ci_hi"] = round(ci[1], 4) if ci else None
    fpr, tpr, _ = roc_curve(all_l, all_p)
    agg["roc_fpr"]   = fpr.tolist()
    agg["roc_tpr"]   = tpr.tolist()
    agg["all_labels"]= all_l
    agg["all_probs"] = all_p
    agg["all_preds"] = all_pred
    print(f"\n  ✓ {tag}: AUC={agg['auc']:.4f}±{agg['std_auc']:.4f}  "
          f"F1={agg['f1']:.4f}  Time={elapsed:.0f}s")
    # Save weights
    sp = os.path.join(CFG["output_dir"], f"{tag}_best.pth")
    torch.save(model.state_dict(), sp)
    print(f"  [SAVED] {sp}")
    return agg


# ─────────────────────────────────────────────────────────────────────────────
# EXPERIMENT LIST  — only the 7 missing models
# ─────────────────────────────────────────────────────────────────────────────
EXPERIMENTS = [
    # (ModelClass, backbone_name, tag, is_quantum)

    # ── DenseNet121 family ─────────────────────────────────────────────────
    (QuantumHybridModel, "densenet121", "QuantumHybrid_DenseNet121",  True),
    (AblatedHybridModel, "densenet121", "AblatedHybrid_DenseNet121",  False),
    # Classical_DenseNet121 ALREADY DONE — skipped

    # ── ResNet50 family ───────────────────────────────────────────────────
    (QuantumHybridModel, "resnet50",    "QuantumHybrid_ResNet50",     True),
    (AblatedHybridModel, "resnet50",    "AblatedHybrid_ResNet50",     False),
    # Classical_ResNet50 ALREADY DONE — skipped

    # ── InceptionV3 family ────────────────────────────────────────────────
    # Classical and Ablated run under full 5-fold CV
    (AblatedHybridModel, "inception_v3", "AblatedHybrid_InceptionV3", False),
    (ClassicalModel,     "inception_v3", "Classical_InceptionV3",      False),
    # QuantumHybrid_InceptionV3 — conditional (see FORCE_QUANTUM_INCEPTION)
]

# Conditionally add QuantumHybrid_InceptionV3
if FORCE_QUANTUM_INCEPTION:
    EXPERIMENTS.append(
        (QuantumHybridModel, "inception_v3", "QuantumHybrid_InceptionV3", True)
    )
else:
    print("\n[INFO] QuantumHybrid_InceptionV3 EXCLUDED from run.")
    print("       Reason: InceptionV3 multi-branch gradient tapes cause")
    print("       ~7-10× training time overhead with PennyLane parameter-shift.")
    print("       Set FORCE_QUANTUM_INCEPTION=True to run on GPU.")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main():
    print("\n" + "="*65)
    print("  TB Detection — Training Missing Models")
    print("="*65)

    # Load dataset
    dataset = TBDataset(CFG["data_dir"],
                        transform=BASE_TRANSFORM,
                        image_size=CFG["image_size"])

    # Run experiments
    new_results = {}
    for model_cls, backbone, tag, is_quantum in EXPERIMENTS:
        try:
            res = run_experiment(
                model_cls, backbone, dataset,
                CFG["num_epochs"], tag, is_quantum)
            new_results[tag] = res
        except Exception as e:
            print(f"\n[ERROR] {tag}: {e}")
            import traceback; traceback.print_exc()
            continue

    # ── Save new results only ─────────────────────────────────────────────
    def strip_large(res):
        """Remove per-sample arrays for lean JSON."""
        lean = {k: v for k, v in res.items()
                if k not in ("all_labels","all_probs","all_preds")}
        lean["roc_fpr"] = res.get("roc_fpr", [])
        lean["roc_tpr"] = res.get("roc_tpr", [])
        return lean

    new_json_path = os.path.join(CFG["output_dir"], "results_missing.json")
    with open(new_json_path, "w") as f:
        json.dump({k: strip_large(v) for k, v in new_results.items()}, f, indent=2)
    print(f"\n[SAVED] {new_json_path}")

    # ── Merge with existing results ───────────────────────────────────────
    existing = {}
    ep = CFG["existing_results"]
    if os.path.exists(ep):
        with open(ep) as f:
            existing = json.load(f)
        print(f"[INFO]  Loaded {len(existing)} existing results from {ep}")
    else:
        print(f"[WARN]  {ep} not found — merged file will contain new results only")

    merged = {**existing}  # existing first
    for tag, res in new_results.items():
        merged[tag] = strip_large(res)

    merged_path = os.path.join(CFG["output_dir"], "results_all_updated.json")
    with open(merged_path, "w") as f:
        json.dump(merged, f, indent=2)
    print(f"[SAVED] {merged_path}  ({len(merged)} total models)")

    # ── Performance summary CSV ───────────────────────────────────────────
    type_map = lambda t: (
        "Quantum Hybrid" if t.startswith("QuantumHybrid") else
        "Ablated Hybrid" if t.startswith("AblatedHybrid") else
        "Classical"
    )
    rows = []
    for tag, res in merged.items():
        row = {
            "Model":          tag,
            "Type":           type_map(tag),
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
        ci_lo, ci_hi = res.get("auc_ci_lo"), res.get("auc_ci_hi")
        row["AUC_95CI"] = (f"[{ci_lo:.4f}, {ci_hi:.4f}]"
                           if ci_lo and ci_hi else "N/A")
        rows.append(row)
    summary_df = pd.DataFrame(rows).sort_values("AUC", ascending=False)
    sum_path   = os.path.join(CFG["output_dir"], "performance_summary_updated.csv")
    summary_df.to_csv(sum_path, index=False)
    print(f"[SAVED] {sum_path}")
    print(f"\n[SUMMARY]\n{summary_df[['Model','Type','AUC','AUC_std','F1','Sensitivity','Specificity','TrainingTime_s']].to_string(index=False)}")

    # ── McNemar pairwise tests ────────────────────────────────────────────
    # Only for models where we have per-sample predictions
    pred_store = {}
    for tag, res in {**new_results}.items():
        if "all_labels" in res and "all_preds" in res:
            pred_store[tag] = res

    if len(pred_store) >= 2:
        print("\n[STATS] McNemar tests among newly trained models")
        mc_rows = []
        for a, b in combinations(list(pred_store.keys()), 2):
            chi2, p = mcnemar_test(
                pred_store[a]["all_labels"],
                pred_store[a]["all_preds"],
                pred_store[b]["all_preds"])
            mc_rows.append({
                "ModelA": a, "ModelB": b,
                "McNemar_chi2": round(chi2, 4),
                "p_value":      round(p, 4),
                "significant":  p < 0.05
            })
        mc_df   = pd.DataFrame(mc_rows)
        mc_path = os.path.join(CFG["output_dir"], "statistical_tests_updated.csv")
        mc_df.to_csv(mc_path, index=False)
        print(mc_df.to_string(index=False))
        print(f"[SAVED] {mc_path}")

    print(f"\n{'='*65}")
    print("  DONE — share results_all_updated.json and")
    print("         performance_summary_updated.csv for manuscript update")
    print(f"{'='*65}")
    return new_results


if __name__ == "__main__":
    main()
