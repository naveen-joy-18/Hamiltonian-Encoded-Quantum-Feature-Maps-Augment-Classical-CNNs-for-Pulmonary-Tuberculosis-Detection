"""
===============================================================================
TB Detection — Extended Hybrid Quantum-Classical Framework
train_evaluate_extended.py
-------------------------------------------------------------------------------
Extends the original train_evaluate.py to cover ALL backbone variants:

  QUANTUM HYBRID  : EfficientNetB0, EfficientNetV2-S, VGG16, ResNet50,
                    DenseNet121, MobileNetV3-Large, ResNet18
  ABLATED HYBRID  : same 7 backbones (quantum circuit replaced by linear MLP)
  CLASSICAL       : same 7 backbones (pure CNN, no quantum or texture branch)

Architecture (identical for every backbone):
  ┌─────────────────────┐    ┌───────────────────────┐
  │  CNN Backbone (any) │    │  2×2 patch → 4 values │
  │  → feature vector   │    │  AngleEmbedding (RY)   │
  │    (variable dim)   │    │  CNOT chain entangle   │
  └────────┬────────────┘    │  ⟨H⟩ scalar → q_proj  │
           │                 └────────────┬──────────┘
           └──────────── cat() ───────────┘
                              │
                         Linear(256) → ReLU → Linear(1)

Ablated variant: quantum branch replaced by Linear(3→128) on Sobel features.
Classical variant: only CNN branch + head, no second branch at all.

Quantum circuit (4 qubits, same as paper):
  H = 0.2 X₀ − 0.54 Y₁ + 0.12 Z₂ − 0.20 X₃
  U_ent = CNOT₀₁ · CNOT₁₂ · CNOT₂₃

Training protocol (same as paper):
  • 5-fold stratified CV, 50 epochs/fold, batch=16
  • AdamW, lr=1e-3 (×0.3 for quantum models), cosine annealing, warmup 10%
  • Gradient clipping max_norm=1.0
  • BCEWithLogitsLoss
  • McNemar test α=0.05 for all pairwise comparisons

Outputs (saved to ./outputs/):
  performance_summary_extended.csv   — all metrics per model
  statistical_tests_extended.csv     — all McNemar pairs
  results_extended.json              — ROC data + fold metrics
  <tag>_best.pth                     — best model weights per tag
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
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
CFG = dict(
    data_dir       = r"images/CXR_png",   # adjust to your local path
    image_size     = (256, 256),
    batch_size     = 16,
    num_epochs     = 50,
    lr             = 1e-3,
    lr_quantum_factor = 0.3,              # quantum models use lr * 0.3
    weight_decay   = 1e-4,
    seed           = 42,
    k_folds        = 5,
    num_qubits     = 4,
    grad_clip      = 1.0,
    warmup_frac    = 0.10,
    output_dir     = "outputs",
    device         = "cuda" if torch.cuda.is_available() else "cpu",
)

Path(CFG["output_dir"]).mkdir(exist_ok=True)

random.seed(CFG["seed"])
np.random.seed(CFG["seed"])
torch.manual_seed(CFG["seed"])
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(CFG["seed"])

DEVICE = torch.device(CFG["device"])
print(f"[INFO] Device : {DEVICE}")
print(f"[INFO] Epochs : {CFG['num_epochs']}  |  Folds : {CFG['k_folds']}")


# ─────────────────────────────────────────────────────────────────────────────
# QUANTUM CIRCUIT  (identical to paper — do NOT change)
# ─────────────────────────────────────────────────────────────────────────────
_num_q  = CFG["num_qubits"]
_dev_q  = qml.device("default.qubit", wires=_num_q)

# Hamiltonian observable: H = 0.2X₀ − 0.54Y₁ + 0.12Z₂ − 0.20X₃
_H = qml.Hamiltonian(
    [0.2, -0.54, 0.12, -0.2],
    [qml.PauliX(0), qml.PauliY(1), qml.PauliZ(2), qml.PauliX(3)]
)

@qml.qnode(_dev_q, interface="torch")
def quantum_circuit(inputs):
    """
    1. AngleEmbedding: RY(xᵢ) on each qubit
    2. Entangling layer: U_ent = CNOT₀₁·CNOT₁₂·CNOT₂₃
    3. Measurement: ⟨H⟩
    """
    qml.AngleEmbedding(inputs, wires=range(_num_q), rotation="Y")
    for i in range(_num_q - 1):
        qml.CNOT(wires=[i, i + 1])
    return qml.expval(_H)


# ─────────────────────────────────────────────────────────────────────────────
# FEATURE EXTRACTORS
# ─────────────────────────────────────────────────────────────────────────────

def extract_qnn_patch(image_rgb_np):
    """
    Downsample to 2×2 → 4 values for 4-qubit AngleEmbedding.
    z-score normalise, clip to [−π, π].
    """
    gray   = cv2.cvtColor(image_rgb_np, cv2.COLOR_RGB2GRAY)
    patch  = cv2.resize(gray, (2, 2)).astype(np.float64).flatten()
    mu, s  = patch.mean(), patch.std() + 1e-8
    normed = np.clip((patch - mu) / s, -np.pi, np.pi)
    return normed


def extract_texture_features(img_tensor):
    """
    Sobel gradient stats → 3-D texture vector (used by Ablated branch).
    """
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
    """
    Shenzhen CXR dataset.
    Returns (img_tensor, qnn_feat [4-d], texture_feat [3-d], label).
    """
    def __init__(self, data_dir, transform=None, image_size=(256, 256)):
        self.paths, self.labels = [], []
        self.qnn_feats = []
        self.transform    = transform
        self.image_size   = image_size

        for cls, lbl in [("Normal", 0), ("TB", 1)]:
            folder = os.path.join(data_dir, cls)
            if not os.path.isdir(folder):
                raise FileNotFoundError(f"Missing: {folder}")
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

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img     = cv2.imread(self.paths[idx])
        img     = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img     = cv2.resize(img, self.image_size)
        label   = self.labels[idx]
        qf      = torch.tensor(self.qnn_feats[idx], dtype=torch.float32)
        img_t   = self.transform(img) if self.transform else torch.from_numpy(img)
        tf      = extract_texture_features(img_t)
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

AUG_TRANSFORM = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Grayscale(num_output_channels=3),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=10),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


# ─────────────────────────────────────────────────────────────────────────────
# BACKBONE FACTORY
# Supports all 7 backbones used in the paper extension.
# ─────────────────────────────────────────────────────────────────────────────
def get_backbone(name: str):
    """
    Returns (backbone_nn, feature_dim).
    The classification head is replaced with Identity so it acts as a
    pure feature extractor.

    Supported backbones
    -------------------
    efficientnet_b0      — EfficientNet-B0   (original paper model)
    efficientnet_v2_s    — EfficientNet-V2-S (original paper model)
    vgg16                — VGG-16
    resnet50             — ResNet-50
    resnet18             — ResNet-18  (lightweight baseline)
    densenet121          — DenseNet-121
    mobilenet_v3_large   — MobileNetV3-Large (new lightweight quantum model)
    inception_v3         — InceptionV3 (classical-only; quantum not recommended
                           due to gradient tape overhead — see paper limitations)
    """
    name = name.lower().strip()

    if name == "efficientnet_b0":
        m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
        d = m.classifier[1].in_features
        m.classifier = nn.Identity()

    elif name == "efficientnet_v2_s":
        m = models.efficientnet_v2_s(weights=models.EfficientNet_V2_S_Weights.DEFAULT)
        d = m.classifier[1].in_features
        m.classifier = nn.Identity()

    elif name == "vgg16":
        m = models.vgg16(weights=models.VGG16_Weights.DEFAULT)
        # VGG classifier: [Linear(25088,4096), ReLU, Dropout,
        #                   Linear(4096,4096),  ReLU, Dropout, Linear(4096,1000)]
        # We keep up to the last dropout and get 4096-d features
        d = 4096
        m.classifier = nn.Sequential(*list(m.classifier.children())[:-1])

    elif name == "resnet50":
        m = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        d = m.fc.in_features
        m.fc = nn.Identity()

    elif name == "resnet18":
        m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        d = m.fc.in_features
        m.fc = nn.Identity()

    elif name == "densenet121":
        m = models.densenet121(weights=models.DenseNet121_Weights.DEFAULT)
        d = m.classifier.in_features
        m.classifier = nn.Identity()

    elif name == "mobilenet_v3_large":
        m = models.mobilenet_v3_large(
            weights=models.MobileNet_V3_Large_Weights.DEFAULT)
        # MobileNetV3 classifier: [Linear, Hardswish, Dropout, Linear(960,1000)]
        # We strip the last Linear to get 1280-d (adaptive_avg_pool output)
        # but torchvision v0.13+ sets classifier[3] as the final linear
        # Safe approach: read the in_features of the last Linear
        d = m.classifier[-1].in_features
        m.classifier[-1] = nn.Identity()

    elif name == "inception_v3":
        m = models.inception_v3(
            weights=models.Inception_V3_Weights.DEFAULT, aux_logits=False)
        d = m.fc.in_features
        m.fc = nn.Identity()

    else:
        raise ValueError(
            f"Unknown backbone '{name}'. "
            "Choose from: efficientnet_b0, efficientnet_v2_s, vgg16, "
            "resnet50, resnet18, densenet121, mobilenet_v3_large, inception_v3"
        )

    return m, d


# ─────────────────────────────────────────────────────────────────────────────
# MODEL CLASSES
# ─────────────────────────────────────────────────────────────────────────────

class QuantumHybridModel(nn.Module):
    """
    CNN backbone  +  real PennyLane 4-qubit quantum circuit.

    Architecture:
        cnn(img)          → (B, cnn_dim)
        quantum_circuit() → scalar → q_proj → (B, 128)
        cat → fuse(256) → ReLU → head(1)

    The quantum branch is backbone-agnostic: only the cnn_dim changes.
    Gradient clipping is applied externally in the training loop.
    """
    def __init__(self, backbone="efficientnet_b0"):
        super().__init__()
        self.cnn, cnn_dim = get_backbone(backbone)
        # Project quantum scalar (1) → 128-d embedding
        self.q_proj = nn.Sequential(
            nn.Linear(1, 64), nn.ReLU(), nn.Linear(64, 128)
        )
        self.fuse = nn.Linear(cnn_dim + 128, 256)
        self.head = nn.Linear(256, 1)

    def forward(self, img, qnn_feat, _tex=None):
        cnn_out = self.cnn(img)
        # Run quantum circuit sample-by-sample (PennyLane requirement)
        qv_list = []
        for i in range(qnn_feat.shape[0]):
            qv = quantum_circuit(qnn_feat[i])
            qv_list.append(qv.float().unsqueeze(0))
        q_out   = torch.stack(qv_list).to(img.device)        # (B, 1)
        q_embed = self.q_proj(q_out)                          # (B, 128)
        fused   = torch.relu(self.fuse(
            torch.cat([cnn_out, q_embed], dim=1)))
        return self.head(fused)


class AblatedHybridModel(nn.Module):
    """
    CNN backbone  +  classical MLP on Sobel texture features (3-d).
    Quantum circuit is ABSENT — used to isolate quantum contribution.

    Architecture:
        cnn(img)          → (B, cnn_dim)
        tex_mlp(tex_feat) → (B, 128)
        cat → fuse(256) → ReLU → head(1)
    """
    def __init__(self, backbone="efficientnet_b0"):
        super().__init__()
        self.cnn, cnn_dim = get_backbone(backbone)
        self.tex_mlp = nn.Sequential(
            nn.Linear(3, 64), nn.ReLU(), nn.Linear(64, 128)
        )
        self.fuse = nn.Linear(cnn_dim + 128, 256)
        self.head = nn.Linear(256, 1)

    def forward(self, img, _qnn=None, tex_feat=None):
        cnn_out = self.cnn(img)
        tex_out = self.tex_mlp(tex_feat)
        fused   = torch.relu(self.fuse(
            torch.cat([cnn_out, tex_out], dim=1)))
        return self.head(fused)


class ClassicalModel(nn.Module):
    """
    Pure CNN baseline — no quantum or texture branch.
    Architecture: cnn(img) → (B, cnn_dim) → head(1)
    """
    def __init__(self, backbone="resnet50"):
        super().__init__()
        self.cnn, cnn_dim = get_backbone(backbone)
        self.head = nn.Linear(cnn_dim, 1)

    def forward(self, img, _qnn=None, _tex=None):
        out = self.cnn(img)
        # InceptionV3 safety: strip aux logits if present
        if hasattr(out, "logits"):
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
    b = sum(1 for t, a, b_ in zip(y_true, pred_a, pred_b)
            if a != t and b_ == t)
    c = sum(1 for t, a, b_ in zip(y_true, pred_a, pred_b)
            if a == t and b_ != t)
    if b + c == 0:
        return 0.0, 1.0
    chi2 = (abs(b - c) - 1)**2 / (b + c)
    p    = 1 - stats.chi2.cdf(chi2, df=1)
    return float(chi2), float(p)


def delong_ci(y_true, y_prob, alpha=0.95):
    n1 = sum(y_true); n0 = len(y_true) - n1
    if n1 == 0 or n0 == 0:
        return None, None
    auc = roc_auc_score(y_true, y_prob)
    q1  = auc / (2 - auc)
    q2  = 2 * auc**2 / (1 + auc)
    var = (auc*(1-auc) + (n1-1)*(q1-auc**2) + (n0-1)*(q2-auc**2)) / (n1*n0)
    z   = stats.norm.ppf(1 - (1 - alpha) / 2)
    return auc, (auc - z*var**0.5, auc + z*var**0.5)


# ─────────────────────────────────────────────────────────────────────────────
# COSINE ANNEALING WITH LINEAR WARMUP
# ─────────────────────────────────────────────────────────────────────────────

def build_scheduler(optimizer, n_epochs, warmup_frac=0.10):
    warmup_steps = int(n_epochs * warmup_frac)
    def lr_lambda(epoch):
        if epoch < warmup_steps:
            return float(epoch + 1) / max(warmup_steps, 1)
        progress = (epoch - warmup_steps) / max(n_epochs - warmup_steps, 1)
        return 0.5 * (1 + np.cos(np.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


# ─────────────────────────────────────────────────────────────────────────────
# TRAINING LOOP — ONE EPOCH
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

            out  = model(img, qf, tf)
            loss = criterion(out, labels) if criterion else torch.tensor(0.0)

            if train and criterion:
                optimizer.zero_grad()
                loss.backward()
                # Gradient clipping — important for quantum PennyLane circuits
                nn.utils.clip_grad_norm_(model.parameters(), CFG["grad_clip"])
                optimizer.step()

            total_loss += loss.item()
            probs = torch.sigmoid(out).detach().cpu().numpy().flatten()
            all_probs.extend(probs.tolist())
            all_labels.extend(labels.cpu().numpy().flatten().tolist())

    return total_loss / max(len(loader), 1), all_probs, all_labels


# ─────────────────────────────────────────────────────────────────────────────
# SINGLE FOLD TRAINING
# ─────────────────────────────────────────────────────────────────────────────

def train_fold(model_cls, backbone, train_ld, val_ld,
               n_epochs, tag, fold_idx, is_quantum):
    model     = model_cls(backbone).to(DEVICE)
    criterion = nn.BCEWithLogitsLoss()

    # Quantum models use a lower LR to stabilise parameter-shift gradients
    lr = CFG["lr"] * (CFG["lr_quantum_factor"] if is_quantum else 1.0)
    optimizer = optim.AdamW(model.parameters(), lr=lr,
                            weight_decay=CFG["weight_decay"])
    scheduler = build_scheduler(optimizer, n_epochs, CFG["warmup_frac"])

    best_auc, best_state = 0.0, None
    history = []

    bar = tqdm(range(n_epochs),
               desc=f"  [{tag} | fold {fold_idx}]", leave=False)
    for ep in bar:
        tl, _, _    = run_epoch(model, train_ld, criterion, optimizer, train=True)
        vl, vp, vl_ = run_epoch(model, val_ld,   criterion, None,      train=False)
        scheduler.step()
        try:
            m = compute_metrics(vl_, vp)
            if m["auc"] > best_auc:
                best_auc   = m["auc"]
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
            history.append({"epoch": ep+1, "train_loss": tl, "val_loss": vl, **m})
            bar.set_postfix({"AUC": f"{m['auc']:.4f}", "F1": f"{m['f1']:.4f}"})
        except Exception:
            pass

    if best_state:
        model.load_state_dict(best_state)
    _, fp, fl = run_epoch(model, val_ld, None, None, train=False)
    return model, fp, fl, history


# ─────────────────────────────────────────────────────────────────────────────
# CROSS-VALIDATED EXPERIMENT
# ─────────────────────────────────────────────────────────────────────────────

def run_experiment(model_cls, backbone, dataset, n_epochs, tag, is_quantum):
    print(f"\n{'─'*65}")
    print(f"  {tag}  (backbone={backbone}, {CFG['k_folds']}-fold CV, "
          f"quantum={'YES' if is_quantum else 'NO'})")
    print(f"{'─'*65}")

    all_labels = [dataset.labels[i] for i in range(len(dataset))]
    skf   = StratifiedKFold(n_splits=CFG["k_folds"],
                            shuffle=True, random_state=CFG["seed"])
    idxs  = np.arange(len(dataset))

    fold_mets, all_p, all_l, all_pred = [], [], [], []
    all_hist = []

    t0 = time.time()
    for fold, (tr_idx, va_idx) in enumerate(skf.split(idxs, all_labels), 1):
        tr_ds = Subset(dataset, tr_idx)
        va_ds = Subset(dataset, va_idx)
        tr_ld = DataLoader(tr_ds, batch_size=CFG["batch_size"],
                           shuffle=True,  num_workers=0)
        va_ld = DataLoader(va_ds, batch_size=CFG["batch_size"],
                           shuffle=False, num_workers=0)

        model, probs, labels, hist = train_fold(
            model_cls, backbone, tr_ld, va_ld,
            n_epochs, tag, fold, is_quantum)
        all_hist.append(hist)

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
    agg["roc_fpr"]     = fpr.tolist()
    agg["roc_tpr"]     = tpr.tolist()
    agg["all_labels"]  = all_l
    agg["all_probs"]   = all_p
    agg["all_preds"]   = all_pred
    agg["fold_metrics"]= fold_mets
    agg["histories"]   = all_hist

    print(f"\n  ✓ {tag}: AUC={agg['auc']:.4f}±{agg['std_auc']:.4f}  "
          f"F1={agg['f1']:.4f}  Time={elapsed:.0f}s  "
          f"95%CI=[{agg['auc_ci_lo']},{agg['auc_ci_hi']}]")
    return agg, model


# ─────────────────────────────────────────────────────────────────────────────
# EXPERIMENT REGISTRY
# Edit this table to add / remove model variants.
# ─────────────────────────────────────────────────────────────────────────────
#
# Format: (ModelClass, backbone_name, experiment_tag, is_quantum)
#
# is_quantum=True  → uses reduced LR (×0.3) to stabilise PennyLane gradients
# is_quantum=False → uses full LR
#
EXPERIMENTS = [
    # ── Original paper models (EfficientNet variants) ──────────────────────
    (QuantumHybridModel, "efficientnet_b0",    "QuantumHybrid_EfficientNetB0",     True),
    (AblatedHybridModel, "efficientnet_b0",    "AblatedHybrid_EfficientNetB0",     False),
    (ClassicalModel,     "efficientnet_b0",    "Classical_EfficientNetB0",         False),

    (QuantumHybridModel, "efficientnet_v2_s",  "QuantumHybrid_EfficientNetV2S",    True),
    (AblatedHybridModel, "efficientnet_v2_s",  "AblatedHybrid_EfficientNetV2S",    False),
    (ClassicalModel,     "efficientnet_v2_s",  "Classical_EfficientNetV2S",        False),

    # ── NEW: VGG16 variants ─────────────────────────────────────────────────
    (QuantumHybridModel, "vgg16",              "QuantumHybrid_VGG16",              True),
    (AblatedHybridModel, "vgg16",              "AblatedHybrid_VGG16",              False),
    (ClassicalModel,     "vgg16",              "Classical_VGG16",                  False),

    # ── NEW: ResNet50 variants ──────────────────────────────────────────────
    (QuantumHybridModel, "resnet50",           "QuantumHybrid_ResNet50",           True),
    (AblatedHybridModel, "resnet50",           "AblatedHybrid_ResNet50",           False),
    (ClassicalModel,     "resnet50",           "Classical_ResNet50",               False),

    # ── NEW: ResNet18 variants (lightweight) ───────────────────────────────
    (QuantumHybridModel, "resnet18",           "QuantumHybrid_ResNet18",           True),
    (AblatedHybridModel, "resnet18",           "AblatedHybrid_ResNet18",           False),
    (ClassicalModel,     "resnet18",           "Classical_ResNet18",               False),

    # ── NEW: DenseNet121 variants ───────────────────────────────────────────
    (QuantumHybridModel, "densenet121",        "QuantumHybrid_DenseNet121",        True),
    (AblatedHybridModel, "densenet121",        "AblatedHybrid_DenseNet121",        False),
    (ClassicalModel,     "densenet121",        "Classical_DenseNet121",            False),

    # ── NEW: MobileNetV3-Large variants ────────────────────────────────────
    (QuantumHybridModel, "mobilenet_v3_large", "QuantumHybrid_MobileNetV3",        True),
    (AblatedHybridModel, "mobilenet_v3_large", "AblatedHybrid_MobileNetV3",        False),
    (ClassicalModel,     "mobilenet_v3_large", "Classical_MobileNetV3",            False),

    # ── Classical-only: InceptionV3 ─────────────────────────────────────────
    # NOTE: QuantumHybrid_InceptionV3 is excluded from cross-validation.
    # The multi-branch inception modules create very large gradient tapes
    # that interact unfavorably with PennyLane's parameter-shift rule,
    # causing extreme training times (~7× slower than other backbones).
    # A classical-only run is kept for completeness.
    (ClassicalModel,     "inception_v3",       "Classical_InceptionV3",            False),
]


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main():
    print("\n" + "="*65)
    print("  TB Detection — Extended Quantum-Classical Framework")
    print("="*65)

    dataset = TBDataset(CFG["data_dir"],
                        transform=BASE_TRANSFORM,
                        image_size=CFG["image_size"])

    results = {}
    for model_cls, backbone, tag, is_quantum in EXPERIMENTS:
        try:
            res, best_model = run_experiment(
                model_cls, backbone, dataset,
                CFG["num_epochs"], tag, is_quantum)
            results[tag] = res
            # Save best model weights
            save_path = os.path.join(CFG["output_dir"], f"{tag}_best.pth")
            torch.save(best_model.state_dict(), save_path)
            print(f"  [SAVED] {save_path}")
        except Exception as e:
            print(f"\n[ERROR] {tag}: {e}")
            import traceback; traceback.print_exc()
            continue

    # ── McNemar pairwise tests ──────────────────────────────────────────────
    print("\n" + "="*65)
    print("  McNemar Pairwise Significance Tests (α = 0.05)")
    print("="*65)

    sig_rows = []
    tags = list(results.keys())
    for a, b in combinations(tags, 2):
        chi2, p = mcnemar_test(
            results[a]["all_labels"],
            results[a]["all_preds"],
            results[b]["all_preds"])
        sig_rows.append({
            "ModelA":           a,
            "ModelB":           b,
            "McNemar_chi2":     round(chi2, 4),
            "p_value":          round(p, 4),
            "significant_0.05": p < 0.05,
        })
    sig_df = pd.DataFrame(sig_rows)
    sig_path = os.path.join(CFG["output_dir"], "statistical_tests_extended.csv")
    sig_df.to_csv(sig_path, index=False)
    print(sig_df.to_string(index=False))

    # ── Performance summary ─────────────────────────────────────────────────
    summary_rows = []
    for tag, res in results.items():
        row = {"Model": tag}
        for k in ["accuracy","precision","recall","f1","auc","std_auc",
                  "sensitivity","specificity","training_time_s"]:
            row[k] = round(res.get(k, 0.0), 4)
        row["AUC_95CI"] = (
            f"[{res['auc_ci_lo']:.4f}, {res['auc_ci_hi']:.4f}]"
            if res.get("auc_ci_lo") else "N/A")
        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    sum_path   = os.path.join(CFG["output_dir"],
                               "performance_summary_extended.csv")
    summary_df.to_csv(sum_path, index=False)
    print(f"\n[SUMMARY]\n{summary_df.to_string(index=False)}")

    # ── JSON results (for visualisation script) ─────────────────────────────
    json_res = {}
    for tag, res in results.items():
        jr = {k: v for k, v in res.items()
              if k not in ("all_labels","all_probs","all_preds",
                           "fold_metrics","histories")}
        jr["roc_fpr"] = res.get("roc_fpr", [])
        jr["roc_tpr"] = res.get("roc_tpr", [])
        json_res[tag] = jr

    json_path = os.path.join(CFG["output_dir"], "results_extended.json")
    with open(json_path, "w") as f:
        json.dump(json_res, f, indent=2)

    print(f"\n[DONE]  Outputs saved to '{CFG['output_dir']}'")
    print(f"  • {sum_path}")
    print(f"  • {sig_path}")
    print(f"  • {json_path}")
    return results


if __name__ == "__main__":
    main()
