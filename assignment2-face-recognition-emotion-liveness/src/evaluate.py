import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, roc_curve

from src.dataset import VerificationDataset, get_transforms
from src.model import ClassificationModel, TripletModel


# ============================================================
# Load models from checkpoint
# ============================================================

def load_classification_model(checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model = ClassificationModel(
        num_classes   = checkpoint["num_classes"],
        embedding_dim = checkpoint["embedding_dim"]
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    print(f"[OK] Classification model loaded from {checkpoint_path}")
    print(f"     num_classes={checkpoint['num_classes']}, "
          f"embedding_dim={checkpoint['embedding_dim']}")
    return model


def load_triplet_model(checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model = TripletModel(
        embedding_dim = checkpoint["embedding_dim"]
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    print(f"[OK] Triplet model loaded from {checkpoint_path}")
    print(f"     embedding_dim={checkpoint['embedding_dim']}")
    return model


# ============================================================
# Compute similarity scores for all pairs
# ============================================================

def compute_scores(model, loader, device, metric="cosine"):
    """
    Run model on all verification pairs.
    Returns (scores, labels) arrays.

    metric: "cosine" or "euclidean"
    """
    all_scores = []
    all_labels = []

    with torch.no_grad():
        for img1, img2, labels in tqdm(loader, desc=f"  Computing {metric} scores"):
            img1 = img1.to(device)
            img2 = img2.to(device)

            # Get embeddings
            emb1 = model.get_embedding(img1)   # [batch, 512]
            emb2 = model.get_embedding(img2)   # [batch, 512]

            if metric == "cosine":
                # Cosine similarity: range [-1, 1], higher = more similar
                scores = F.cosine_similarity(emb1, emb2, dim=1)
            else:
                # Euclidean distance: lower = more similar
                # Negate so higher score = more similar (consistent with cosine)
                scores = -torch.norm(emb1 - emb2, p=2, dim=1)

            all_scores.extend(scores.cpu().numpy())
            all_labels.extend(labels.numpy())

    return np.array(all_scores), np.array(all_labels)


# ============================================================
# Evaluate one model with one metric
# ============================================================

def evaluate_model(model, loader, device, model_name, metric="cosine"):
    scores, labels = compute_scores(model, loader, device, metric)
    auc = roc_auc_score(labels, scores)
    fpr, tpr, thresholds = roc_curve(labels, scores)
    print(f"  [{model_name} | {metric}] AUC = {auc:.4f}")
    return auc, fpr, tpr


# ============================================================
# Main evaluation
# ============================================================

def evaluate():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    # --- Load verification dataset ---
    print("Loading verification dataset...")
    transform = get_transforms(is_train=False)

    val_dataset = VerificationDataset(
        pairs_file = "data/verification_pairs_val.txt",
        data_dir   = "data",
        transform  = transform
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size  = 64,
        shuffle     = False,
        num_workers = 0,
        pin_memory  = True
    )

    # --- Load models ---
    print("\nLoading models...")
    cls_model = load_classification_model(
        "models/classification_best.pth", device
    )
    tri_model = load_triplet_model(
        "models/triplet_best.pth", device
    )

    # --- Evaluate all combinations ---
    print("\nEvaluating...\n")
    results = {}

    # Classification + Cosine
    auc, fpr, tpr = evaluate_model(
        cls_model, val_loader, device,
        "Classification", "cosine"
    )
    results["Classification + Cosine"] = (auc, fpr, tpr)

    # Classification + Euclidean
    auc, fpr, tpr = evaluate_model(
        cls_model, val_loader, device,
        "Classification", "euclidean"
    )
    results["Classification + Euclidean"] = (auc, fpr, tpr)

    # Triplet + Cosine
    auc, fpr, tpr = evaluate_model(
        tri_model, val_loader, device,
        "Triplet", "cosine"
    )
    results["Triplet + Cosine"] = (auc, fpr, tpr)

    # Triplet + Euclidean
    auc, fpr, tpr = evaluate_model(
        tri_model, val_loader, device,
        "Triplet", "euclidean"
    )
    results["Triplet + Euclidean"] = (auc, fpr, tpr)

    # --- Print summary table ---
    print("\n" + "="*50)
    print(f"{'Method':<35} | {'AUC':>6}")
    print("-"*50)
    for name, (auc, _, _) in sorted(results.items(),
                                     key=lambda x: x[1][0],
                                     reverse=True):
        print(f"{name:<35} | {auc:.4f}")
    print("="*50)

    best_name = max(results, key=lambda x: results[x][0])
    print(f"\nBest method: {best_name} (AUC = {results[best_name][0]:.4f})")

    # --- Plot ROC curves ---
    plot_roc_curves(results)

    return results


# ============================================================
# Plot ROC curves for all methods
# ============================================================

def plot_roc_curves(results):
    colors = {
        "Classification + Cosine"    : ("blue",   "-"),
        "Classification + Euclidean" : ("blue",   "--"),
        "Triplet + Cosine"           : ("orange", "-"),
        "Triplet + Euclidean"        : ("orange", "--"),
    }

    plt.figure(figsize=(8, 6))

    for name, (auc, fpr, tpr) in results.items():
        color, linestyle = colors.get(name, ("gray", "-"))
        plt.plot(fpr, tpr,
                 color=color,
                 linestyle=linestyle,
                 label=f"{name} (AUC={auc:.4f})")

    # Random baseline
    plt.plot([0, 1], [0, 1], "k--", alpha=0.3, label="Random (AUC=0.5000)")

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves — Face Verification")
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("models/roc_curves.png", dpi=150)
    plt.show()
    print("\nROC curves saved to models/roc_curves.png")


if __name__ == "__main__":
    evaluate()