"""
Run ONLY Classical_inception_v3
Place in same folder as train_evaluate.py, then:  python run_inception.py
"""

import math
import train_evaluate as te
import os, pandas as pd, torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
from torchvision import models

CFG    = te.CFG
DEVICE = te.DEVICE


# ── Patch 1: fixed get_backbone ───────────────────────────────────
def get_backbone(name: str):
    if name == "efficientnet_v2_s":
        m = models.efficientnet_v2_s(weights=models.EfficientNet_V2_S_Weights.DEFAULT)
        d = m.classifier[1].in_features; m.classifier = nn.Identity()
    elif name == "efficientnet_b0":
        m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
        d = m.classifier[1].in_features; m.classifier = nn.Identity()
    elif name == "resnet50":
        m = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        d = m.fc.in_features; m.fc = nn.Identity()
    elif name == "densenet121":
        m = models.densenet121(weights=models.DenseNet121_Weights.DEFAULT)
        d = m.classifier.in_features; m.classifier = nn.Identity()
    elif name == "vgg16":
        m = models.vgg16(weights=models.VGG16_Weights.DEFAULT)
        d = m.classifier[6].in_features; m.classifier[6] = nn.Identity()
    elif name == "inception_v3":
        m = models.inception_v3(weights=models.Inception_V3_Weights.DEFAULT)
        m.aux_logits = False
        m.AuxLogits  = None
        d = m.fc.in_features; m.fc = nn.Identity()
    else:
        raise ValueError(f"Unknown backbone: {name}")
    return m, d

# Inject fixed get_backbone into train_evaluate module so ClassicalModel uses it
te.get_backbone = get_backbone


# ── Patch 2: fixed run_epoch (None-safe + grad clipping) ─────────
def run_epoch(model, loader, criterion, optimizer, train=True):
    model.train() if train else model.eval()
    total_loss = 0.0
    all_probs, all_labels = [], []
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for batch in loader:
            img, qnn_feat, tex_feat, labels = batch
            img      = img.to(DEVICE)
            qnn_feat = qnn_feat.to(DEVICE)
            tex_feat = tex_feat.to(DEVICE)
            labels   = labels.float().unsqueeze(1).to(DEVICE)
            if train and optimizer is not None:
                optimizer.zero_grad()
            out  = model(img, qnn_feat, tex_feat)
            loss = criterion(out, labels) if criterion is not None else torch.tensor(0.0)
            if train and optimizer is not None:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
            total_loss += loss.item()
            probs = torch.sigmoid(out).cpu().detach().numpy().flatten()
            all_probs.extend(probs)
            all_labels.extend(labels.cpu().detach().numpy().flatten())
    return total_loss / len(loader), all_probs, all_labels

te.run_epoch = run_epoch


# ── Patch 3: fixed train_fold (warmup scheduler) ─────────────────
def train_fold(model_cls, backbone, train_loader, val_loader,
               n_epochs, model_tag, fold_idx):
    model     = model_cls(backbone).to(DEVICE)
    criterion = nn.BCEWithLogitsLoss()
    base_lr   = CFG["lr"] * 0.3 if "Quantum" in model_tag else CFG["lr"]
    optimizer = optim.AdamW(model.parameters(), lr=base_lr, weight_decay=1e-4)
    warmup_epochs = max(1, n_epochs // 10)
    def lr_lambda(ep):
        if ep < warmup_epochs:
            return (ep + 1) / warmup_epochs
        progress = (ep - warmup_epochs) / max(1, n_epochs - warmup_epochs)
        return 0.5 * (1 + math.cos(math.pi * progress))
    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    best_auc, best_state, fold_history = 0.0, None, []
    bar = tqdm(range(n_epochs), desc=f"  [{model_tag} | fold {fold_idx}]", leave=False)
    for epoch in bar:
        t_loss, _, _ = run_epoch(model, train_loader, criterion, optimizer, train=True)
        _, v_probs, v_labels = run_epoch(model, val_loader, criterion, None, train=False)
        scheduler.step()
        try:
            m = te.compute_metrics(v_labels, v_probs)
            if m["auc"] > best_auc:
                best_auc   = m["auc"]
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
            fold_history.append({"epoch": epoch+1, "train_loss": t_loss, **m})
            bar.set_postfix({"AUC": f"{m['auc']:.4f}", "F1": f"{m['f1']:.4f}"})
        except Exception:
            pass
    if best_state:
        model.load_state_dict(best_state)
    _, f_probs, f_labels = run_epoch(model, val_loader, None, None, train=False)
    return model, f_probs, f_labels, fold_history

te.train_fold = train_fold


# ── Run ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    dataset = te.TBDataset(CFG["data_dir"], transform=te.base_transform,
                           image_size=CFG["image_size"])

    res, best_model = te.run_experiment(
        te.ClassicalModel, "inception_v3", dataset,
        CFG["num_epochs"], "Classical_inception_v3"
    )

    torch.save(best_model.state_dict(),
               os.path.join(CFG["output_dir"], "Classical_inception_v3_best.pth"))

    print(f"\nAUC  = {res['auc']:.4f} ± {res['std_auc']:.4f}")
    print(f"F1   = {res['f1']:.4f}")
    print(f"Time = {res['training_time_s']:.1f}s")

    # Append to existing performance_summary.csv
    summary_path = os.path.join(CFG["output_dir"], "performance_summary.csv")
    row = {"Model": "Classical_inception_v3"}
    for k in ["accuracy","precision","recall","f1","auc","std_auc",
              "sensitivity","specificity","training_time_s"]:
        row[k] = round(res.get(k, 0), 4)
    row["AUC_CI"] = (f"[{res['auc_ci_lo']:.4f}, {res['auc_ci_hi']:.4f}]"
                     if res.get("auc_ci_lo") else "N/A")
    if os.path.exists(summary_path):
        df = pd.read_csv(summary_path)
        df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    else:
        df = pd.DataFrame([row])
    df.to_csv(summary_path, index=False)
    print(f"\n✅ Result appended to {summary_path}")
