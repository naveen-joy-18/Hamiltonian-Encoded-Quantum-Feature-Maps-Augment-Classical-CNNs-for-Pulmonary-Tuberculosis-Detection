"""
train_classical_effv2s_and_update_figures.py
============================================
Does 3 things in one run:

  STEP 1 — Train Classical_EfficientNetV2S (50 epochs × 5 folds)
           Same protocol as all other models — AdamW, cosine annealing,
           BCEWithLogitsLoss, gradient clip 1.0

  STEP 2 — Merge result into results_all_final.json →
           produces results_all_complete.json  (18 models total)
           and     performance_summary_complete.csv

  STEP 3 — Regenerate ALL figures that include Classical_effv2s:
           Fig_01_ROC_Curves.svg
           Fig_02_PR_Curves.svg
           Fig_03_Confusion_Matrices.svg
           Fig_04_Radar_Chart.svg
           Fig_05_Leaderboard_AUC.svg
           Fig_06_Training_Time.svg
           Fig_07_Ablation_Analysis.svg       ← most important: completes V2-S panel
           Fig_08_Sensitivity_Specificity.svg
           Fig_09_AUC_Distribution.svg
           Fig_10_McNemar_Heatmap.svg

Run:
    python train_classical_effv2s_and_update_figures.py

Outputs:
    outputs/Classical_EfficientNetV2S_best.pth
    outputs/results_all_complete.json
    outputs/performance_summary_complete.csv
    figures/*.svg   (all 10 figures regenerated)
"""

import os, json, time, warnings, random
import numpy as np
import pandas as pd
import cv2
from tqdm import tqdm
from pathlib import Path
from itertools import combinations
from scipy import stats
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, roc_curve, auc as sk_auc
)
from sklearn.model_selection import StratifiedKFold

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms, models

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
import seaborn as sns

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION — edit paths here
# ─────────────────────────────────────────────────────────────────────────────
CFG = dict(
    data_dir         = r"images/CXR_png",
    existing_results = r"outputs/results_all_final.json",   # 17-model file
    image_size       = (256, 256),
    batch_size       = 16,
    num_epochs       = 50,
    lr               = 1e-3,
    weight_decay     = 1e-4,
    seed             = 42,
    k_folds          = 5,
    grad_clip        = 1.0,
    warmup_frac      = 0.10,
    output_dir       = "outputs",
    figures_dir      = "figures",
    device           = "cuda" if torch.cuda.is_available() else "cpu",
)

Path(CFG["output_dir"]).mkdir(exist_ok=True)
Path(CFG["figures_dir"]).mkdir(exist_ok=True)

random.seed(CFG["seed"])
np.random.seed(CFG["seed"])
torch.manual_seed(CFG["seed"])
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(CFG["seed"])

DEVICE = torch.device(CFG["device"])
print(f"[INFO] Device  : {DEVICE}")
print(f"[INFO] Epochs  : {CFG['num_epochs']}  |  Folds : {CFG['k_folds']}")

# ─────────────────────────────────────────────────────────────────────────────
# FEATURE EXTRACTORS
# ─────────────────────────────────────────────────────────────────────────────
def extract_qnn_patch(image_rgb_np):
    gray  = cv2.cvtColor(image_rgb_np, cv2.COLOR_RGB2GRAY)
    patch = cv2.resize(gray, (2, 2)).astype(np.float64).flatten()
    mu, s = patch.mean(), patch.std() + 1e-8
    return np.clip((patch - mu) / s, -np.pi, np.pi)

def extract_texture_features(img_tensor):
    img_np = img_tensor.mean(dim=0).cpu().numpy()
    sx = cv2.Sobel(img_np, cv2.CV_64F, 1, 0, ksize=5)
    sy = cv2.Sobel(img_np, cv2.CV_64F, 0, 1, ksize=5)
    gm = np.sqrt(sx**2 + sy**2)
    return torch.tensor([np.mean(gm), np.std(gm), np.var(img_np)],
                        dtype=torch.float32)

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
                raise FileNotFoundError(f"Missing: {folder}")
            for fname in tqdm(sorted(os.listdir(folder)),
                              desc=f"  {cls}", leave=False):
                fp  = os.path.join(folder, fname)
                img = cv2.imread(fp)
                if img is None: continue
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

BASE_TRANSFORM = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

# ─────────────────────────────────────────────────────────────────────────────
# MODEL
# ─────────────────────────────────────────────────────────────────────────────
class ClassicalModel(nn.Module):
    """Pure CNN baseline — EfficientNetV2-S backbone."""
    def __init__(self):
        super().__init__()
        m = models.efficientnet_v2_s(
            weights=models.EfficientNet_V2_S_Weights.DEFAULT)
        d = m.classifier[1].in_features
        m.classifier = nn.Identity()
        self.cnn  = m
        self.head = nn.Linear(d, 1)

    def forward(self, img, _qnn=None, _tex=None):
        return self.head(self.cnn(img))

# ─────────────────────────────────────────────────────────────────────────────
# METRICS
# ─────────────────────────────────────────────────────────────────────────────
def compute_metrics(y_true, y_prob, thr=0.5):
    y_pred = (np.array(y_prob) >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0,1]).ravel()
    return dict(
        accuracy    = float(accuracy_score(y_true, y_pred)),
        precision   = float(precision_score(y_true, y_pred, zero_division=0)),
        recall      = float(recall_score(y_true, y_pred, zero_division=0)),
        f1          = float(f1_score(y_true, y_pred, zero_division=0)),
        auc         = float(roc_auc_score(y_true, y_prob)),
        sensitivity = float(tp/(tp+fn)) if (tp+fn)>0 else 0.0,
        specificity = float(tn/(tn+fp)) if (tn+fp)>0 else 0.0,
        tp=int(tp), fp=int(fp), tn=int(tn), fn=int(fn),
    )

def delong_ci(y_true, y_prob, alpha=0.95):
    n1 = sum(y_true); n0 = len(y_true)-n1
    if n1==0 or n0==0: return None, None
    auc = roc_auc_score(y_true, y_prob)
    q1  = auc/(2-auc); q2 = 2*auc**2/(1+auc)
    var = (auc*(1-auc)+(n1-1)*(q1-auc**2)+(n0-1)*(q2-auc**2))/(n1*n0)
    z   = stats.norm.ppf(1-(1-alpha)/2)
    return auc, (auc-z*var**0.5, auc+z*var**0.5)

# ─────────────────────────────────────────────────────────────────────────────
# SCHEDULER
# ─────────────────────────────────────────────────────────────────────────────
def build_scheduler(optimizer, n_epochs, warmup_frac=0.10):
    warmup = max(1, int(n_epochs * warmup_frac))
    def lr_lambda(ep):
        if ep < warmup: return float(ep+1)/warmup
        progress = (ep-warmup)/max(n_epochs-warmup, 1)
        return 0.5*(1+np.cos(np.pi*progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

# ─────────────────────────────────────────────────────────────────────────────
# TRAINING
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
                optimizer.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), CFG["grad_clip"])
                optimizer.step()
            total_loss += loss.item()
            probs = torch.sigmoid(out).detach().cpu().numpy().flatten()
            all_probs.extend(probs.tolist())
            all_labels.extend(labels.cpu().numpy().flatten().tolist())
    return total_loss/max(len(loader),1), all_probs, all_labels

def train_fold(tr_ld, va_ld, n_epochs, fold):
    model = ClassicalModel().to(DEVICE)
    opt   = optim.AdamW(model.parameters(), lr=CFG["lr"],
                        weight_decay=CFG["weight_decay"])
    sch   = build_scheduler(opt, n_epochs, CFG["warmup_frac"])
    crit  = nn.BCEWithLogitsLoss()
    best_auc, best_state = 0.0, None
    bar = tqdm(range(n_epochs),
               desc=f"  [Classical_EfficientNetV2S | fold {fold}]", leave=False)
    for ep in bar:
        run_epoch(model, tr_ld, crit, opt, train=True)
        _, vp, vl = run_epoch(model, va_ld, crit, None, train=False)
        sch.step()
        try:
            m = compute_metrics(vl, vp)
            if m["auc"] > best_auc:
                best_auc   = m["auc"]
                best_state = {k: v.clone() for k,v in model.state_dict().items()}
            bar.set_postfix({"AUC": f"{m['auc']:.4f}", "F1": f"{m['f1']:.4f}"})
        except Exception: pass
    if best_state: model.load_state_dict(best_state)
    _, fp, fl = run_epoch(model, va_ld, None, None, train=False)
    return model, fp, fl

# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 — TRAIN
# ─────────────────────────────────────────────────────────────────────────────
def train_classical_effv2s(dataset):
    TAG = "Classical_EfficientNetV2S"
    print(f"\n{'='*60}")
    print(f"  STEP 1 — Training {TAG}")
    print(f"  {CFG['k_folds']}-fold CV · {CFG['num_epochs']} epochs/fold · CPU")
    print(f"{'='*60}")

    all_labels = [dataset.labels[i] for i in range(len(dataset))]
    skf  = StratifiedKFold(n_splits=CFG["k_folds"], shuffle=True,
                           random_state=CFG["seed"])
    idxs = np.arange(len(dataset))
    fold_mets, all_p, all_l, all_pred = [], [], [], []
    t0 = time.time()

    for fold, (tr_idx, va_idx) in enumerate(skf.split(idxs, all_labels), 1):
        tr_ld = DataLoader(Subset(dataset, tr_idx),
                           batch_size=CFG["batch_size"], shuffle=True,  num_workers=0)
        va_ld = DataLoader(Subset(dataset, va_idx),
                           batch_size=CFG["batch_size"], shuffle=False, num_workers=0)
        model, probs, labels = train_fold(tr_ld, va_ld, CFG["num_epochs"], fold)
        m = compute_metrics(labels, probs)
        fold_mets.append(m)
        all_p.extend(probs)
        all_l.extend(labels)
        all_pred.extend((np.array(probs)>=0.5).astype(int).tolist())
        print(f"  Fold {fold}: AUC={m['auc']:.4f}  F1={m['f1']:.4f}  "
              f"Sens={m['sensitivity']:.4f}  Spec={m['specificity']:.4f}")

    elapsed = time.time() - t0
    float_keys = ["accuracy","precision","recall","f1","auc","sensitivity","specificity"]
    agg = {k: float(np.mean([fm[k] for fm in fold_mets])) for k in float_keys}
    agg["std_auc"]         = float(np.std([fm["auc"] for fm in fold_mets]))
    agg["training_time_s"] = elapsed
    agg["epochs_per_fold"] = CFG["num_epochs"]

    _, ci = delong_ci(all_l, all_p)
    agg["auc_ci_lo"] = round(ci[0],4) if ci else None
    agg["auc_ci_hi"] = round(ci[1],4) if ci else None

    fpr, tpr, _ = roc_curve(all_l, all_p)
    agg["roc_fpr"]    = fpr.tolist()
    agg["roc_tpr"]    = tpr.tolist()
    agg["all_labels"] = all_l
    agg["all_probs"]  = all_p
    agg["all_preds"]  = all_pred

    print(f"\n  ✓ {TAG}: AUC={agg['auc']:.4f}±{agg['std_auc']:.4f}  "
          f"F1={agg['f1']:.4f}  Time={elapsed:.0f}s")

    # Save weights
    sp = os.path.join(CFG["output_dir"], f"{TAG}_best.pth")
    torch.save(model.state_dict(), sp)
    print(f"  [SAVED] {sp}")
    return TAG, agg

# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 — MERGE RESULTS
# ─────────────────────────────────────────────────────────────────────────────
def merge_results(tag, res):
    print(f"\n{'='*60}")
    print(f"  STEP 2 — Merging into results file")
    print(f"{'='*60}")

    # Load existing
    ep = CFG["existing_results"]
    with open(ep) as f:
        existing = json.load(f)
    print(f"  Loaded {len(existing)} existing models from {ep}")

    # Strip large arrays for JSON storage
    def strip(r):
        lean = {k: v for k,v in r.items()
                if k not in ("all_labels","all_probs","all_preds")}
        lean["roc_fpr"] = r.get("roc_fpr", [])
        lean["roc_tpr"] = r.get("roc_tpr", [])
        return lean

    merged = {**existing, tag: strip(res)}

    # Save merged JSON
    out_json = os.path.join(CFG["output_dir"], "results_all_complete.json")
    with open(out_json, "w") as f:
        json.dump(merged, f, indent=2)
    print(f"  [SAVED] {out_json}  ({len(merged)} total models)")

    # Save summary CSV
    type_map = lambda t: (
        "Quantum Hybrid" if t.startswith("QuantumHybrid") else
        "Ablated Hybrid" if t.startswith("AblatedHybrid") else
        "Classical"
    )
    rows = []
    for t, r in merged.items():
        row = {
            "Model":          t,
            "Type":           type_map(t),
            "Accuracy":       round(r.get("accuracy",    0), 4),
            "Precision":      round(r.get("precision",   0), 4),
            "Recall":         round(r.get("recall",      0), 4),
            "F1":             round(r.get("f1",          0), 4),
            "AUC":            round(r.get("auc",         0), 4),
            "AUC_std":        round(r.get("std_auc",     0), 4),
            "Sensitivity":    round(r.get("sensitivity", 0), 4),
            "Specificity":    round(r.get("specificity", 0), 4),
            "TrainingTime_s": round(r.get("training_time_s", 0), 0),
            "Epochs":         r.get("epochs_per_fold", 50),
        }
        ci_lo, ci_hi = r.get("auc_ci_lo"), r.get("auc_ci_hi")
        row["AUC_95CI"] = (f"[{ci_lo:.4f}, {ci_hi:.4f}]"
                           if ci_lo and ci_hi else "N/A")
        rows.append(row)

    df = pd.DataFrame(rows).sort_values("AUC", ascending=False)
    csv_path = os.path.join(CFG["output_dir"], "performance_summary_complete.csv")
    df.to_csv(csv_path, index=False)
    print(f"  [SAVED] {csv_path}")

    cols = ["Model","Type","AUC","AUC_std","F1","Sensitivity","Specificity","TrainingTime_s"]
    print(f"\n  Updated leaderboard:\n{df[cols].to_string(index=False)}")

    return merged, df

# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 — REGENERATE ALL FIGURES (SVG)
# ─────────────────────────────────────────────────────────────────────────────

TYPE_COLOR = {
    "Quantum Hybrid": "#1a7abf",
    "Ablated Hybrid": "#9b59b6",
    "Classical":      "#e67e22",
}
BACKBONE_COLOR = {
    "b0":          "#1a7abf",
    "effv2s":      "#2ecc71",
    "DenseNet121": "#e74c3c",
    "ResNet50":    "#f39c12",
    "VGG16":       "#9b59b6",
    "InceptionV3": "#1abc9c",
}

def get_type(tag):
    if tag.startswith("QuantumHybrid"): return "Quantum Hybrid"
    if tag.startswith("AblatedHybrid"): return "Ablated Hybrid"
    return "Classical"

def get_backbone(tag):
    for b in ["DenseNet121","ResNet50","VGG16","InceptionV3","effv2s","b0"]:
        if b.lower() in tag.lower(): return b
    return tag

def short_name(tag):
    n = tag.replace("QuantumHybrid_","QH-").replace("AblatedHybrid_","AH-").replace("Classical_","CL-")
    n = n.replace("EfficientNetV2S","V2S").replace("EfficientNetV2-S","V2S")
    n = n.replace("EfficientNetB0","EffB0").replace("_b0","EffB0").replace("_effv2s","V2S")
    n = n.replace("_DenseNet121","Dense121").replace("_ResNet50","ResNet50")
    n = n.replace("_VGG16","VGG16").replace("_InceptionV3","Incept")
    n = n.replace("b0","EffB0").replace("effv2s","V2S")
    return n

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10,
    "axes.titlesize": 12, "axes.labelsize": 10,
    "legend.fontsize": 8, "figure.facecolor": "white",
    "axes.facecolor": "white", "axes.grid": True,
    "grid.alpha": 0.3, "grid.linestyle": "--",
})

def save(fig, name):
    path = os.path.join(CFG["figures_dir"], name)
    fig.savefig(path, format="svg", bbox_inches="tight")
    plt.close(fig)
    print(f"  [SAVED] {path}")

def regenerate_figures(RAW, DF):
    print(f"\n{'='*60}")
    print(f"  STEP 3 — Regenerating all figures (SVG)")
    print(f"{'='*60}")
    TAGS = sorted(RAW.keys())

    # ── Fig 01 ROC Curves ──────────────────────────────────────────────
    print("\n  Fig 01 — ROC Curves")
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), sharey=True)
    groups = {
        "Quantum Hybrid": [t for t in TAGS if t.startswith("QuantumHybrid")],
        "Ablated Hybrid": [t for t in TAGS if t.startswith("AblatedHybrid")],
        "Classical":      [t for t in TAGS if t.startswith("Classical")],
    }
    for ax, (gname, gtags) in zip(axes, groups.items()):
        ax.plot([0,1],[0,1],"k--",lw=1,alpha=0.4,label="Random")
        for tag in sorted(gtags):
            r   = RAW[tag]
            fpr = np.array(r["roc_fpr"]); tpr = np.array(r["roc_tpr"])
            col = BACKBONE_COLOR.get(get_backbone(tag), "#555555")
            ep  = r.get("epochs_per_fold", 50)
            ls  = "-" if ep >= 50 else (0,(3,1,1,1))
            ax.plot(fpr, tpr, color=col, lw=2, ls=ls, alpha=0.85,
                    label=f"{short_name(tag)} ({r['auc']:.4f})")
        ax.set_title(gname, fontweight="bold", color=TYPE_COLOR[gname])
        ax.set_xlabel("False Positive Rate"); ax.set_xlim(0,1); ax.set_ylim(0,1)
        ax.legend(loc="lower right", fontsize=7.5); ax.set_aspect("equal")
    axes[0].set_ylabel("True Positive Rate")
    fig.suptitle("ROC Curves — All 18 Models (5-fold CV)",
                 fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    save(fig, "Fig_01_ROC_Curves.svg")

    # ── Fig 02 PR Curves ───────────────────────────────────────────────
    print("  Fig 02 — PR Curves")
    prev = 336/662
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), sharey=True)
    for ax, (gname, gtags) in zip(axes, groups.items()):
        for tag in sorted(gtags):
            r    = RAW[tag]
            fpr  = np.array(r["roc_fpr"]); tpr = np.array(r["roc_tpr"])
            prec = np.where((tpr*prev + fpr*(1-prev))>0,
                            (tpr*prev)/(tpr*prev+fpr*(1-prev)), 1.0)
            order = np.argsort(tpr)
            recall_s = tpr[order]; prec_s = prec[order]
            pr_auc = sk_auc(recall_s, prec_s)
            col = BACKBONE_COLOR.get(get_backbone(tag), "#555555")
            ep  = r.get("epochs_per_fold", 50)
            ls  = "-" if ep >= 50 else (0,(3,1,1,1))
            ax.plot(recall_s, prec_s, color=col, lw=2, ls=ls, alpha=0.85,
                    label=f"{short_name(tag)} (AP={pr_auc:.3f})")
        ax.axhline(y=prev, color="k", lw=1, ls="--", alpha=0.4)
        ax.set_title(gname, fontweight="bold", color=TYPE_COLOR[gname])
        ax.set_xlabel("Recall"); ax.set_xlim(0,1); ax.set_ylim(0,1)
        ax.legend(loc="lower left", fontsize=7.5)
    axes[0].set_ylabel("Precision")
    fig.suptitle("Precision–Recall Curves — All 18 Models",
                 fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    save(fig, "Fig_02_PR_Curves.svg")

    # ── Fig 03 Confusion Matrices ──────────────────────────────────────
    print("  Fig 03 — Confusion Matrices")
    n_normal, n_tb = 326, 336
    order = [
        "QuantumHybrid_b0","QuantumHybrid_effv2s","QuantumHybrid_DenseNet121",
        "QuantumHybrid_ResNet50","QuantumHybrid_VGG16","QuantumHybrid_InceptionV3",
        "AblatedHybrid_b0","AblatedHybrid_effv2s","AblatedHybrid_DenseNet121",
        "AblatedHybrid_ResNet50","AblatedHybrid_VGG16","AblatedHybrid_InceptionV3",
        "Classical_b0","Classical_EfficientNetV2S","Classical_densenet121",
        "Classical_resnet50","Classical_VGG16","Classical_InceptionV3",
    ]
    order = [t for t in order if t in RAW]
    cols_n = 6
    rows_n = int(np.ceil(len(order)/cols_n))
    fig = plt.figure(figsize=(24, rows_n*4+1))
    fig.suptitle("Confusion Matrices — All 18 Models (Estimated from CV Aggregates)",
                 fontsize=13, fontweight="bold", y=1.001)
    axs = fig.subplots(rows_n, cols_n).flatten()
    for idx, tag in enumerate(order):
        ax = axs[idx]; r = RAW[tag]
        tp = int(round(r["sensitivity"]*n_tb)); fn = n_tb-tp
        tn = int(round(r["specificity"]*n_normal)); fp = n_normal-tn
        cm = np.array([[tn,fp],[fn,tp]])
        gt = get_type(tag)
        cmap = {"Quantum Hybrid":"Blues","Ablated Hybrid":"Purples","Classical":"Oranges"}[gt]
        sns.heatmap(cm, annot=True, fmt="d", cmap=cmap, ax=ax, cbar=False,
                    linewidths=0.5,
                    xticklabels=["Pred N","Pred TB"],
                    yticklabels=["True N","True TB"],
                    annot_kws={"size":9})
        ax.set_title(short_name(tag), fontsize=8, fontweight="bold",
                     color=TYPE_COLOR[gt])
        ax.tick_params(labelsize=7)
    for idx in range(len(order), len(axs)): axs[idx].set_visible(False)
    patches = [mpatches.Patch(color=TYPE_COLOR[t], label=t) for t in TYPE_COLOR]
    fig.legend(handles=patches, loc="lower center", ncol=3,
               fontsize=10, bbox_to_anchor=(0.5,-0.01))
    plt.tight_layout()
    save(fig, "Fig_03_Confusion_Matrices.svg")

    # ── Fig 04 Radar Chart ─────────────────────────────────────────────
    print("  Fig 04 — Radar Chart")
    metrics    = ["AUC","Accuracy","F1","Sensitivity","Specificity","Precision"]
    N          = len(metrics)
    angles     = np.linspace(0, 2*np.pi, N, endpoint=False).tolist() + [0]
    fig, axes  = plt.subplots(1, 3, figsize=(18,7), subplot_kw=dict(polar=True))
    fig.suptitle("Performance Radar — All 18 Models", fontsize=14, fontweight="bold")
    type_groups = {
        "Quantum Hybrid": DF[DF["Type"]=="Quantum Hybrid"],
        "Ablated Hybrid": DF[DF["Type"]=="Ablated Hybrid"],
        "Classical":      DF[DF["Type"]=="Classical"],
    }
    bb_colors = list(BACKBONE_COLOR.values())
    for ax, (gname, gdf) in zip(axes, type_groups.items()):
        ax.set_theta_offset(np.pi/2); ax.set_theta_direction(-1)
        ax.set_xticks(angles[:-1]); ax.set_xticklabels(metrics, size=9)
        ax.set_ylim(0.6, 1.0); ax.set_yticks([0.7,0.8,0.9,1.0])
        ax.set_yticklabels(["0.7","0.8","0.9","1.0"], size=7)
        ax.set_title(gname, size=11, fontweight="bold",
                     color=TYPE_COLOR[gname], pad=15)
        for i, (_, row) in enumerate(gdf.iterrows()):
            vals = [float(row[m]) for m in metrics] + [float(row[metrics[0]])]
            col  = bb_colors[i % len(bb_colors)]
            ax.plot(angles, vals, color=col, lw=2, alpha=0.85)
            ax.fill(angles, vals, color=col, alpha=0.08)
            ax.annotate(short_name(str(row["Model"])),
                        xy=(angles[np.argmax(vals[:-1])], max(vals[:-1])),
                        fontsize=6.5, ha="center")
    plt.tight_layout()
    save(fig, "Fig_04_Radar_Chart.svg")

    # ── Fig 05 Leaderboard ─────────────────────────────────────────────
    print("  Fig 05 — Leaderboard")
    df = DF.sort_values("AUC", ascending=True).reset_index(drop=True)
    colors = [TYPE_COLOR[t] for t in df["Type"]]
    fig, ax = plt.subplots(figsize=(12, 11))
    ax.barh(range(len(df)), df["AUC"], color=colors,
            alpha=0.85, height=0.7, edgecolor="white")
    ax.errorbar(df["AUC"], range(len(df)), xerr=df["AUC_std"],
                fmt="none", color="black", capsize=4, lw=1.5, alpha=0.7)
    for i, (_, row) in enumerate(df.iterrows()):
        ep = int(row.get("Epochs", 50))
        ax.text(float(row["AUC"])+float(row["AUC_std"])+0.003, i,
                f"{row['AUC']:.4f}±{row['AUC_std']:.4f}{'†' if ep<50 else ''}",
                va="center", fontsize=8)
    ax.set_yticks(range(len(df)))
    ax.set_yticklabels([short_name(str(m)) for m in df["Model"]], fontsize=9)
    ax.set_xlabel("AUC"); ax.set_xlim(0.85, 1.03)
    ax.set_title("Model Leaderboard — Ranked by AUC (18 models)",
                 fontsize=13, fontweight="bold")
    for xv, col, lbl in [(0.90,"gray","0.90"),(0.95,"green","0.95"),(0.97,"blue","0.97")]:
        ax.axvline(x=xv, color=col, lw=1, ls="--", alpha=0.5, label=f"AUC={lbl}")
    patches = [mpatches.Patch(color=TYPE_COLOR[t], label=t) for t in TYPE_COLOR]
    ax.legend(handles=patches, loc="lower right", fontsize=9)
    ax.grid(True, axis="x", alpha=0.3, ls="--")
    plt.tight_layout()
    save(fig, "Fig_05_Leaderboard_AUC.svg")

    # ── Fig 06 Training Time ───────────────────────────────────────────
    print("  Fig 06 — Training Time")
    df_t = DF.sort_values("TrainingTime_s", ascending=False).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(13, 10))
    ax.barh(range(len(df_t)), df_t["TrainingTime_s"]/3600,
            color=[TYPE_COLOR[t] for t in df_t["Type"]],
            alpha=0.85, height=0.7, edgecolor="white")
    for i, (_, row) in enumerate(df_t.iterrows()):
        hrs = float(row["TrainingTime_s"])/3600
        ep  = int(row.get("Epochs", 50))
        ax.text(hrs+0.15, i,
                f"{hrs:.1f}h{' (2ep)' if ep<50 else ''}",
                va="center", fontsize=8.5)
    ax.set_yticks(range(len(df_t)))
    ax.set_yticklabels([short_name(str(m)) for m in df_t["Model"]], fontsize=9)
    ax.set_xlabel("Training Time — 5-fold CV (hours)")
    ax.set_title("Training Time — All 18 Models", fontsize=13, fontweight="bold")
    patches = [mpatches.Patch(color=TYPE_COLOR[t], label=t) for t in TYPE_COLOR]
    ax.legend(handles=patches, loc="lower right", fontsize=9)
    plt.tight_layout()
    save(fig, "Fig_06_Training_Time.svg")

    # ── Fig 07 Ablation Analysis ───────────────────────────────────────
    print("  Fig 07 — Ablation Analysis")
    backbones = {
        "EfficientNetB0":   ("QuantumHybrid_b0",          "AblatedHybrid_b0",          "Classical_b0"),
        "EfficientNetV2-S": ("QuantumHybrid_effv2s",       "AblatedHybrid_effv2s",       "Classical_EfficientNetV2S"),
        "DenseNet121":      ("QuantumHybrid_DenseNet121",  "AblatedHybrid_DenseNet121",  "Classical_densenet121"),
        "ResNet50":         ("QuantumHybrid_ResNet50",     "AblatedHybrid_ResNet50",     "Classical_resnet50"),
        "VGG16":            ("QuantumHybrid_VGG16",        "AblatedHybrid_VGG16",        "Classical_VGG16"),
        "InceptionV3†":     ("QuantumHybrid_InceptionV3",  "AblatedHybrid_InceptionV3",  "Classical_InceptionV3"),
    }
    fig, axes = plt.subplots(2, 3, figsize=(18, 11))
    fig.suptitle("Ablation Analysis — Quantum vs Ablated vs Classical per Backbone",
                 fontsize=14, fontweight="bold")
    axes = axes.flatten()
    x_pos  = {"Classical":0, "Ablated":1, "Quantum":2}
    x_lbls = ["Classical", "Ablated\n(no quantum)", "Quantum\nHybrid"]
    for idx, (bb, (qtag, atag, ctag)) in enumerate(backbones.items()):
        ax = axes[idx]; pts = {}
        if ctag and ctag in RAW: pts["Classical"] = RAW[ctag]["auc"]
        if atag and atag in RAW: pts["Ablated"]   = RAW[atag]["auc"]
        if qtag and qtag in RAW:
            pts["Quantum"] = RAW[qtag]["auc"]
            q_ep = RAW[qtag].get("epochs_per_fold", 50)
        else: q_ep = 50
        present = [k for k in ["Classical","Ablated","Quantum"] if k in pts]
        ax.plot([x_pos[k] for k in present], [pts[k] for k in present],
                color="#555555", lw=1.5, ls="--", alpha=0.5, zorder=1)
        for k, v in pts.items():
            col = TYPE_COLOR.get(
                "Quantum Hybrid" if k=="Quantum" else
                "Ablated Hybrid" if k=="Ablated" else "Classical")
            mk = {"Classical":"o","Ablated":"s","Quantum":"D"}[k]
            ax.scatter(x_pos[k], v, color=col, s=120, marker=mk, zorder=3)
            delta = ""
            if k=="Quantum" and "Ablated" in pts:
                d = v-pts["Ablated"]
                delta = f"\nΔ={d:+.4f}"
                if q_ep < 50: delta += "\n†2ep"
            ax.annotate(f"{v:.4f}{delta}", (x_pos[k],v),
                        textcoords="offset points", xytext=(6,3), fontsize=8)
        ax.set_xticks([0,1,2]); ax.set_xticklabels(x_lbls, fontsize=9)
        ax.set_ylabel("AUC", fontsize=9)
        ax.set_title(bb, fontsize=11, fontweight="bold")
        yvals = list(pts.values())
        if yvals:
            ax.set_ylim(min(yvals)-0.03, max(yvals)+0.04)
        ax.grid(True, axis="y", alpha=0.3)
    patches = [
        mpatches.Patch(color=TYPE_COLOR["Quantum Hybrid"], label="Quantum Hybrid"),
        mpatches.Patch(color=TYPE_COLOR["Ablated Hybrid"], label="Ablated Hybrid"),
        mpatches.Patch(color=TYPE_COLOR["Classical"],      label="Classical"),
    ]
    fig.legend(handles=patches, loc="lower center", ncol=3,
               fontsize=10, bbox_to_anchor=(0.5,-0.02))
    plt.tight_layout()
    save(fig, "Fig_07_Ablation_Analysis.svg")

    # ── Fig 08 Sensitivity vs Specificity ─────────────────────────────
    print("  Fig 08 — Sensitivity vs Specificity")
    fig, ax = plt.subplots(figsize=(11, 8))
    for _, row in DF.iterrows():
        tag  = str(row["Model"]); gtype = str(row["Type"])
        col  = TYPE_COLOR[gtype]
        ep   = int(row.get("Epochs", 50))
        mk   = "*" if ep<50 else ("D" if "Quantum" in gtype else
                                   "s" if "Ablated" in gtype else "o")
        ax.scatter(float(row["Specificity"]), float(row["Sensitivity"]),
                   color=col, s=120, marker=mk, alpha=0.85, zorder=3,
                   edgecolors="white", lw=0.5)
        ax.annotate(short_name(tag), (float(row["Specificity"]),float(row["Sensitivity"])),
                    textcoords="offset points", xytext=(5,3),
                    fontsize=7.5, color=col)
    ax.axhline(y=0.90, color="green", lw=1, ls="--", alpha=0.5)
    ax.axvline(x=0.90, color="blue",  lw=1, ls="--", alpha=0.5)
    ax.set_xlabel("Specificity", fontsize=11)
    ax.set_ylabel("Sensitivity", fontsize=11)
    ax.set_title("Sensitivity vs Specificity — All 18 Models",
                 fontsize=13, fontweight="bold")
    ax.set_xlim(0.55,1.02); ax.set_ylim(0.55,1.02)
    patches = [mpatches.Patch(color=TYPE_COLOR[t], label=t) for t in TYPE_COLOR]
    ax.legend(handles=patches, fontsize=8.5, framealpha=0.9, loc="lower left")
    ax.grid(True, alpha=0.3, ls="--")
    plt.tight_layout()
    save(fig, "Fig_08_Sensitivity_Specificity.svg")

    # ── Fig 09 AUC Distribution ────────────────────────────────────────
    print("  Fig 09 — AUC Distribution")
    df_a = DF.sort_values("AUC", ascending=False).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(14, 10))
    for i, (_, row) in enumerate(df_a.iterrows()):
        mu  = float(row["AUC"]); std = float(row["AUC_std"])
        col = TYPE_COLOR[str(row["Type"])]
        ep  = int(row.get("Epochs", 50))
        ax.barh(i, 4*std, left=mu-2*std, height=0.35, color=col, alpha=0.2)
        ax.barh(i, 2*std, left=mu-std,   height=0.5,  color=col, alpha=0.45)
        ax.plot([mu-2*std,mu+2*std],[i,i], color=col, lw=1.5, alpha=0.5)
        ax.scatter(mu, i, color=col, s=80, zorder=5,
                   marker="*" if ep<50 else "D")
        ax.annotate(f"  {mu:.4f}±{std:.4f}", (mu,i), va="center", fontsize=8)
    ax.set_yticks(range(len(df_a)))
    ax.set_yticklabels([short_name(str(m)) for m in df_a["Model"]], fontsize=9)
    ax.set_xlabel("AUC (mean ± SD across 5 folds)", fontsize=11)
    ax.set_title("AUC Distribution — All 18 Models\n(Band=±1SD; Whisker=±2SD)",
                 fontsize=13, fontweight="bold")
    ax.axvline(0.95,color="green",lw=1,ls="--",alpha=0.5,label="0.95")
    ax.axvline(0.90,color="gray", lw=1,ls="--",alpha=0.5,label="0.90")
    patches = [mpatches.Patch(color=TYPE_COLOR[t], label=t) for t in TYPE_COLOR]
    ax.legend(handles=patches, fontsize=9)
    ax.set_xlim(0.83,1.04)
    ax.grid(True,axis="x",alpha=0.3,ls="--")
    plt.tight_layout()
    save(fig, "Fig_09_AUC_Distribution.svg")

    # ── Fig 10 McNemar Heatmap ─────────────────────────────────────────
    print("  Fig 10 — McNemar Heatmap")
    mc_data = [
        ("QH-EffB0","AH-EffB0",         0.071,  0.789),
        ("QH-EffB0","CL-EffB0",        18.893, 0.0001),
        ("QH-EffB0","CL-ResNet50",      4.500,  0.034),
        ("QH-EffB0","CL-Dense121",    157.924, 0.0001),
        ("QH-EffB0","CL-VGG16",       296.690, 0.0001),
        ("AH-EffB0","CL-EffB0",        12.250,  0.001),
        ("AH-EffB0","CL-ResNet50",      2.227,  0.136),
        ("CL-EffB0","CL-VGG16",       276.406, 0.0001),
        ("QH-VGG16","CL-VGG16",        12.182, 0.0001),
        ("QH-VGG16","AH-VGG16",         6.125,  0.013),
        ("QH-Dense121","AH-Dense121",   0.357,  0.550),
        ("QH-Dense121","QH-ResNet50",   0.000,  1.000),
        ("QH-Dense121","AH-ResNet50",  37.528, 0.0001),
        ("AH-Dense121","QH-ResNet50",   0.219,  0.640),
        ("AH-Dense121","AH-ResNet50",  27.710, 0.0001),
        ("QH-ResNet50","AH-ResNet50",  36.766, 0.0001),
        ("CL-Incept","AH-Incept",       0.779,  0.378),
        ("CL-Incept","QH-Incept†",     19.361, 0.0001),
        ("AH-Incept","QH-Incept†",     24.201, 0.0001),
    ]
    labels = sorted(set([r[0] for r in mc_data]+[r[1] for r in mc_data]))
    n = len(labels); idx_m = {l:i for i,l in enumerate(labels)}
    p_mat = np.full((n,n), np.nan); chi_mat = np.full((n,n), np.nan)
    for a,b,chi2,p in mc_data:
        if a in idx_m and b in idx_m:
            p_mat[idx_m[a],idx_m[b]] = p;   p_mat[idx_m[b],idx_m[a]] = p
            chi_mat[idx_m[a],idx_m[b]] = chi2; chi_mat[idx_m[b],idx_m[a]] = chi2
    color_mat = np.where(np.isnan(p_mat), 0.5, np.where(p_mat<0.05, 0.0, 1.0))
    fig, ax = plt.subplots(figsize=(13,11))
    ax.imshow(color_mat, cmap="RdYlGn_r", vmin=0, vmax=1,
              aspect="auto", alpha=0.7)
    for i in range(n):
        for j in range(n):
            if not np.isnan(p_mat[i,j]):
                p_v = p_mat[i,j]; chi = chi_mat[i,j]
                p_s = "<0.001" if p_v<0.001 else f"{p_v:.3f}"
                ax.text(j, i,
                        f"p={p_s}\nχ²={chi:.2f}\n{'✓' if p_v<0.05 else '✗'}",
                        ha="center", va="center", fontsize=6.5,
                        color="white" if p_v<0.05 else "black",
                        fontweight="bold")
            elif i==j:
                ax.text(j, i, "—", ha="center", va="center",
                        fontsize=10, color="gray")
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8.5)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.set_title("McNemar Pairwise Test (19 pairs)\n"
                 "✓=significant (p<0.05)  ✗=not significant  †2 epochs only",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    save(fig, "Fig_10_McNemar_Heatmap.svg")

    print(f"\n  All 10 figures saved to ./{CFG['figures_dir']}/")

# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main():
    print("\n" + "="*60)
    print("  Classical_EfficientNetV2S — Train + Merge + Figures")
    print("="*60)

    # STEP 1 — Train
    dataset = TBDataset(CFG["data_dir"],
                        transform=BASE_TRANSFORM,
                        image_size=CFG["image_size"])
    tag, res = train_classical_effv2s(dataset)

    # STEP 2 — Merge
    merged_dict, merged_df = merge_results(tag, res)

    # STEP 3 — Regenerate figures
    regenerate_figures(merged_dict, merged_df)

    print(f"\n{'='*60}")
    print("  COMPLETE. Files to use going forward:")
    print(f"    outputs/results_all_complete.json       (18 models)")
    print(f"    outputs/performance_summary_complete.csv")
    print(f"    figures/*.svg                           (all 10 updated)")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()