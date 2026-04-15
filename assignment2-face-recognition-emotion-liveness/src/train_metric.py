import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.dataset import TripletDataset, get_transforms
from src.model import TripletModel, TripletLoss


# ============================================================
# Configuration
# ============================================================

CONFIG = {
    "train_dir"     : "data/classification_data/train_data",
    "save_dir"      : "models",
    "embedding_dim" : 512,
    "num_epochs"    : 20,
    "batch_size"    : 64,
    "learning_rate" : 1e-3,
    "weight_decay"  : 1e-4,
    "triplet_margin": 0.5,
    "num_workers"   : 2,
    "max_people"    : 500,
}


# ============================================================
# Train one epoch
# ============================================================

def train_one_epoch(model, loader, optimizer, criterion, device, epoch):
    model.train()
    total_loss    = 0.0
    valid_triplets = 0   # triplets where loss > 0 (hard triplets)
    total_triplets = 0

    pbar = tqdm(loader, desc=f"Epoch {epoch} [Train]", leave=False)

    for anchor, positive, negative in pbar:
        anchor   = anchor.to(device)
        positive = positive.to(device)
        negative = negative.to(device)

        optimizer.zero_grad()

        # Forward pass — get 3 embeddings
        emb_a, emb_p, emb_n = model(anchor, positive, negative)

        # Compute triplet loss
        loss = criterion(emb_a, emb_p, emb_n)

        # Count how many triplets are "hard" (loss > 0)
        with torch.no_grad():
            d_pos = torch.norm(emb_a - emb_p, p=2, dim=1)
            d_neg = torch.norm(emb_a - emb_n, p=2, dim=1)
            hard  = (d_pos - d_neg + CONFIG["triplet_margin"] > 0).sum().item()
            valid_triplets += hard
            total_triplets += anchor.size(0)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        pbar.set_postfix({
            "loss"      : f"{loss.item():.4f}",
            "hard_ratio": f"{hard}/{anchor.size(0)}"
        })

    avg_loss   = total_loss / len(loader)
    hard_ratio = valid_triplets / max(total_triplets, 1)
    return avg_loss, hard_ratio


# ============================================================
# Validate — compute average distance gap
# ============================================================

def validate(model, loader, device, epoch):
    model.eval()
    total_d_pos = 0.0
    total_d_neg = 0.0
    total       = 0

    pbar = tqdm(loader, desc=f"Epoch {epoch} [Val]  ", leave=False)

    with torch.no_grad():
        for anchor, positive, negative in pbar:
            anchor   = anchor.to(device)
            positive = positive.to(device)
            negative = negative.to(device)

            emb_a, emb_p, emb_n = model(anchor, positive, negative)

            d_pos = torch.norm(emb_a - emb_p, p=2, dim=1).mean().item()
            d_neg = torch.norm(emb_a - emb_n, p=2, dim=1).mean().item()

            total_d_pos += d_pos
            total_d_neg += d_neg
            total       += 1

            pbar.set_postfix({
                "d_pos": f"{d_pos:.3f}",
                "d_neg": f"{d_neg:.3f}",
                "gap"  : f"{d_neg - d_pos:.3f}"
            })

    avg_d_pos = total_d_pos / max(total, 1)
    avg_d_neg = total_d_neg / max(total, 1)
    gap       = avg_d_neg - avg_d_pos   # larger gap = better separation
    return avg_d_pos, avg_d_neg, gap


# ============================================================
# Main training loop
# ============================================================

def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    os.makedirs(CONFIG["save_dir"], exist_ok=True)

    # Dataset
    print("\nLoading dataset...")
    train_dataset = TripletDataset(
        data_dir   = CONFIG["train_dir"],
        transform  = get_transforms(is_train=True),
        max_people = CONFIG["max_people"]
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size              = CONFIG["batch_size"],
        shuffle                 = True,
        num_workers             = CONFIG["num_workers"],
        pin_memory              = True,
        persistent_workers      = False,
        multiprocessing_context = "spawn"
    )

    # Use a small subset of train data for validation
    val_dataset = TripletDataset(
        data_dir   = CONFIG["train_dir"],
        transform  = get_transforms(is_train=False),
        max_people = 50    # 50 people for quick validation
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size              = CONFIG["batch_size"],
        shuffle                 = False,
        num_workers             = CONFIG["num_workers"],
        pin_memory              = True,
        persistent_workers      = False,
        multiprocessing_context = "spawn"
    )

    # Model
    print("\nBuilding Triplet model...")
    model     = TripletModel(embedding_dim=CONFIG["embedding_dim"]).to(device)
    criterion = TripletLoss(margin=CONFIG["triplet_margin"])
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr           = CONFIG["learning_rate"],
        weight_decay = CONFIG["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=3
    )

    # --------------------------------------------------------
    # Training loop
    # --------------------------------------------------------
    print("\nStarting Triplet training...\n")
    print(f"{'Epoch':>6} | {'Loss':>8} | {'Hard%':>6} | "
          f"{'d_pos':>6} | {'d_neg':>6} | {'Gap':>6} | {'LR':>8}")
    print("-" * 65)

    best_gap = -float("inf")
    history  = {
        "loss": [], "hard_ratio": [],
        "d_pos": [], "d_neg": [], "gap": []
    }

    for epoch in range(1, CONFIG["num_epochs"] + 1):

        train_loss, hard_ratio = train_one_epoch(
            model, train_loader, optimizer, criterion, device, epoch
        )
        d_pos, d_neg, gap = validate(
            model, val_loader, device, epoch
        )

        scheduler.step(gap)

        history["loss"].append(train_loss)
        history["hard_ratio"].append(hard_ratio)
        history["d_pos"].append(d_pos)
        history["d_neg"].append(d_neg)
        history["gap"].append(gap)

        current_lr = optimizer.param_groups[0]["lr"]
        print(f"{epoch:>6} | {train_loss:>8.4f} | {hard_ratio:>6.3f} | "
              f"{d_pos:>6.3f} | {d_neg:>6.3f} | {gap:>6.3f} | {current_lr:>8.6f}")

        # Save best model (largest gap = best separation)
        if gap > best_gap:
            best_gap  = gap
            save_path = os.path.join(CONFIG["save_dir"], "triplet_best.pth")
            torch.save({
                "epoch"            : epoch,
                "model_state_dict" : model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "gap"              : gap,
                "embedding_dim"    : CONFIG["embedding_dim"],
            }, save_path)
            print(f"         --> Best model saved (gap: {gap:.4f})")

    # Save final model
    torch.save({
        "epoch"           : CONFIG["num_epochs"],
        "model_state_dict": model.state_dict(),
        "embedding_dim"   : CONFIG["embedding_dim"],
    }, os.path.join(CONFIG["save_dir"], "triplet_final.pth"))

    print(f"\nTraining complete!")
    print(f"Best gap  : {best_gap:.4f}")
    print(f"Models saved to: {CONFIG['save_dir']}/")

    return history


# ============================================================
# Plot training curves
# ============================================================

def plot_history(history):
    import matplotlib.pyplot as plt

    epochs = range(1, len(history["loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    # Loss
    ax1.plot(epochs, history["loss"], label="Train Loss", color="blue")
    ax1.set_title("Triplet — Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend()
    ax1.grid(True)

    # Distance gap
    ax2.plot(epochs, history["d_pos"], label="d(anchor, positive)", color="orange")
    ax2.plot(epochs, history["d_neg"], label="d(anchor, negative)", color="green")
    ax2.plot(epochs, history["gap"],   label="Gap (neg - pos)",     color="red", linestyle="--")
    ax2.set_title("Triplet — Distance Gap")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Distance")
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    plt.savefig("models/triplet_training_curves.png", dpi=150)
    plt.show()
    print("Training curves saved to models/triplet_training_curves.png")


if __name__ == "__main__":
    history = train()
    plot_history(history)