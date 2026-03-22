import os
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score
import torch.nn.functional as F

try:
    from captum.attr import IntegratedGradients
except ImportError:
    print("Captum is not installed. Please run: pip install captum")
    sys.exit(1)

from configs.config import *
from utils.helpers import seed_everything, Tee, mixup_data, mixup_criterion
from dataloaders.dataset import asd, adhd
from models.lumina import BrainNet, BrainNetWrapper

def evaluate_and_plot(model, val_loader, model_path, title_prefix, save_path):
    if not os.path.exists(model_path): return
    print(f"\n--- Evaluating {title_prefix} ---")
    model.load_state_dict(torch.load(model_path))
    model.eval()
    
    all_labels, all_preds, all_probs = [], [], []

    with torch.no_grad():
        for x_init, l_ps, l_ns, l_pd, l_nd, labels, _ in val_loader:
            x_init, l_ps, l_ns, l_pd, l_nd, labels = x_init.to(DEVICE), l_ps.to(DEVICE), l_ns.to(DEVICE), l_pd.to(DEVICE), l_nd.to(DEVICE), labels.to(DEVICE)
            outputs, _, _ = model(x_init, l_ps, l_ns, l_pd, l_nd)
            _, predicted = torch.max(outputs.data, 1)
            probs = F.softmax(outputs, dim=1)

            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(predicted.cpu().numpy())
            all_probs.extend(probs[:, 1].cpu().numpy())

    cm = confusion_matrix(all_labels, all_preds, labels=[0, 1])
    print(f"Confusion Matrix:\n{cm}")

    try:
        auroc = roc_auc_score(all_labels, all_probs)
        print(f"AUROC: {auroc:.4f}")
        with open(os.path.join(save_path, f"{title_prefix}_auroc.txt"), "w") as f:
            f.write(str(auroc))
    except Exception as e:
        print(f"Error calculating AUROC: {e}")

    report = classification_report(all_labels, all_preds, target_names=["TC", MODE], output_dict=True)
    pd.DataFrame(report).transpose().to_csv(os.path.join(save_path, f"{title_prefix}_final_report.csv"))


def main():
    seed_everything(4)
    print(f"Running LUMINA v4 (XAI Native) Standard 5-Fold. Device: {DEVICE}")
    os.makedirs(ROUND2_CSV_DIR, exist_ok=True)

    if MODE == "ADHD": 
        raw_ds = adhd(ADHD_FEATURE_ROOT, ADHD_PHENO_ROOT, ADHD_SITES)
    else: 
        raw_ds = asd(ASD_FEATURE_ROOT, ASD_PHENO_ROOT)

    all_paths = np.array([s[0] for s in raw_ds.samples])
    all_labels = np.array([s[1] for s in raw_ds.samples])

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for fold_idx, (train_indices, val_indices) in enumerate(skf.split(all_paths, all_labels)):
        print(f"\n================ FOLD {fold_idx} ================")

        # Save Fold Split Info
        val_paths_this_fold = all_paths[val_indices]
        pd.DataFrame({'path': val_paths_this_fold}).to_csv(os.path.join(ROUND2_CSV_DIR, f"fold{fold_idx}.csv"), index=False)

        current_save_dir = os.path.join(ROUND2_SAVE_DIR, f"fold{fold_idx}")
        os.makedirs(current_save_dir, exist_ok=True)
        sys.stdout = Tee(os.path.join(current_save_dir, f"training_log_Fold{fold_idx}.txt"))

        train_loader = DataLoader(Subset(raw_ds, train_indices), batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
        val_loader = DataLoader(Subset(raw_ds, val_indices), batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

        targets_train = all_labels[train_indices]
        class_weights = torch.tensor(len(train_indices) / (2 * np.bincount(targets_train, minlength=2) + 1e-6), dtype=torch.float).to(DEVICE)

        model = BrainNet(num_nodes=NUM_NODES, input_dim=NUM_NODES, hidden_dim=HIDDEN_DIM,
                         num_layers=NUM_LAYERS, num_classes=2, dropout=DROPOUT).to(DEVICE)
        
        optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
        criterion = nn.CrossEntropyLoss(weight=class_weights)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

        best_final_acc = 0.0; min_loss = float('inf')

        for epoch in range(EPOCHS):
            model.train()
            total_loss = 0
            for x_init, l_ps, l_ns, l_pd, l_nd, labels, _ in train_loader:
                x_init, l_ps, l_ns, l_pd, l_nd, labels = x_init.to(DEVICE), l_ps.to(DEVICE), l_ns.to(DEVICE), l_pd.to(DEVICE), l_nd.to(DEVICE), labels.to(DEVICE)
                optimizer.zero_grad()

                if USE_MIXUP:
                    mixed_x, targets_a, targets_b, lam, _ = mixup_data(x_init, labels, MIXUP_ALPHA)
                    outputs, _, _ = model(mixed_x, l_ps, l_ns, l_pd, l_nd)
                    loss = mixup_criterion(criterion, outputs, targets_a, targets_b, lam)
                else:
                    outputs, _, _ = model(x_init, l_ps, l_ns, l_pd, l_nd)
                    loss = criterion(outputs, labels)

                loss.backward()
                optimizer.step()
                total_loss += loss.item()

            model.eval()
            val_correct = 0; val_total = 0; val_loss = 0
            with torch.no_grad():
                for x_init, l_ps, l_ns, l_pd, l_nd, labels, _ in val_loader:
                    x_init, l_ps, l_ns, l_pd, l_nd, labels = x_init.to(DEVICE), l_ps.to(DEVICE), l_ns.to(DEVICE), l_pd.to(DEVICE), l_nd.to(DEVICE), labels.to(DEVICE)
                    outputs, _, _ = model(x_init, l_ps, l_ns, l_pd, l_nd)
                    loss = criterion(outputs, labels)
                    val_loss += loss.item()
                    
                    _, predicted = torch.max(outputs.data, 1)
                    val_total += labels.size(0)
                    val_correct += (predicted == labels).sum().item()

            val_loss /= len(val_loader)
            scheduler.step(val_loss)
            val_acc = 100 * val_correct / val_total
            print(f"Fold {fold_idx} | Epoch {epoch+1:03d}: Train Loss {total_loss/len(train_loader):.4f} | Val Loss {val_loss:.4f} | Val Acc {val_acc:.2f}%")

            if val_acc > best_final_acc:
                best_final_acc = val_acc
                torch.save(model.state_dict(), os.path.join(current_save_dir, "bestaccuracy.pth"))
            if val_loss < min_loss:
                min_loss = val_loss
                torch.save(model.state_dict(), os.path.join(current_save_dir, "recentminimumloss.pth"))

        evaluate_and_plot(model, val_loader, os.path.join(current_save_dir, "bestaccuracy.pth"), "BESTACC", current_save_dir)
        evaluate_and_plot(model, val_loader, os.path.join(current_save_dir, "recentminimumloss.pth"), "MINLOSS", current_save_dir)

        print(f"\n--- Extracting XAI Diagnostics for Fold {fold_idx} ---")
        model.load_state_dict(torch.load(os.path.join(current_save_dir, "bestaccuracy.pth")))
        model.eval()

        wrapper_model = BrainNetWrapper(model).eval()
        ig = IntegratedGradients(wrapper_model)
        xai_results = {}

        for x_init, l_ps, l_ns, l_pd, l_nd, labels, paths in val_loader:
            x_init, l_ps, l_ns, l_pd, l_nd, labels = x_init.to(DEVICE), l_ps.to(DEVICE), l_ns.to(DEVICE), l_pd.to(DEVICE), l_nd.to(DEVICE), labels.to(DEVICE)

            outputs, view_weights, edge_weights = model(x_init, l_ps, l_ns, l_pd, l_nd)
            _, preds = torch.max(outputs, 1)

            attributions = ig.attribute(x_init, target=preds, n_steps=20)

            v_w = view_weights.detach().cpu().numpy()
            e_w = edge_weights.detach().cpu().numpy()
            attr = attributions.detach().cpu().numpy()

            for i, p in enumerate(paths):
                xai_results[os.path.basename(p)] = {
                    'true_label': labels[i].item(),
                    'pred_label': preds[i].item(),
                    'view_weights': v_w[i],         
                    'edge_attention': e_w[i],       
                    'integrated_grads': attr[i],    
                    'original_R': x_init[i].cpu().numpy()
                }

        np.save(os.path.join(current_save_dir, "xai_diagnostics.npy"), xai_results)
        print(f"XAI results saved to xai_diagnostics.npy successfully.")

        del model, optimizer, criterion, scheduler, wrapper_model, ig
        torch.cuda.empty_cache()

if __name__ == "__main__":
    main()