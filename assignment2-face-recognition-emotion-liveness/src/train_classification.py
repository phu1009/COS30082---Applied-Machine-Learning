import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.dataset import ClassificationDataset, get_transforms
from src.model import ClassificationModel


# ============================================================
# Configuration
# ============================================================

CONFIG = {
    "train_dir"     : "data/classification_data/train_data",
    "val_dir"       : "data/classification_data/val_data",
    "save_dir"      : "models",
    "embedding_dim" : 512,
    "num_epochs"    : 20,
    "batch_size"    : 64,       # safe for RTX 3050 4GB
    "learning_rate" : 1e-3,
    "weight_decay"  : 1e-4,
    "num_workers"   : 2,      # fix from 4 -> 2 ( fix Windows shared memory issue )
    "max_people"    : 500,   
}


# ============================================================
# Training one epoch
# ============================================================

def train_one_epoch(model, loader, optimizer, criterion, device, epoch):
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    pbar = tqdm(loader, desc=f"Epoch {epoch} [Train]", leave=False)

    for imgs, labels in pbar:
        imgs   = imgs.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        # Forward pass
        logits = model(imgs)

        # Compute loss
        loss = criterion(logits, labels)

        # Backward pass
        loss.backward()
        optimizer.step()

        # Track metrics
        preds = logits.argmax(dim=1)
        total_correct += (preds == labels).sum().item()
        total_samples += labels.size(0)
        total_loss    += loss.item()

        # Update progress bar
        pbar.set_postfix({
            "loss": f"{loss.item():.4f}",
            "acc" : f"{total_correct/total_samples:.3f}"
        })

    avg_loss = total_loss / len(loader)
    accuracy = total_correct / total_samples
    return avg_loss, accuracy


# ============================================================
# Validation one epoch
# ============================================================

def validate(model, loader, criterion, device, epoch):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    pbar = tqdm(loader, desc=f"Epoch {epoch} [Val]  ", leave=False)

    with torch.no_grad():
        for imgs, labels in pbar:
            imgs   = imgs.to(device)
            labels = labels.to(device)

            logits = model(imgs)
            loss   = criterion(logits, labels)

            preds = logits.argmax(dim=1)
            total_correct += (preds == labels).sum().item()
            total_samples += labels.size(0)
            total_loss    += loss.item()

            pbar.set_postfix({
                "loss": f"{loss.item():.4f}",
                "acc" : f"{total_correct/total_samples:.3f}"
            })

    avg_loss = total_loss / len(loader)
    accuracy = total_correct / total_samples
    return avg_loss, accuracy


# ============================================================
# Main training loop
# ============================================================

def train():
    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Create save directory
    os.makedirs(CONFIG["save_dir"], exist_ok=True)

    # Datasets
    print("\nLoading datasets...")
    train_dataset = ClassificationDataset(
        data_dir  = CONFIG["train_dir"],
        transform = get_transforms(is_train=True),
        max_people= CONFIG["max_people"]
    )
    val_dataset = ClassificationDataset(
        data_dir  = CONFIG["val_dir"],
        transform = get_transforms(is_train=False),
        max_people= CONFIG["max_people"]
    )

    # DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size  = CONFIG["batch_size"],
        shuffle     = True,
        num_workers = CONFIG["num_workers"],
        pin_memory  = True,    # faster GPU transfer
        persistent_workers= False,  # fix from True -> False ( fix Windows shared memory issue )
        multiprocessing_context = "spawn"
        )
    val_loader = DataLoader(
        val_dataset,
        batch_size  = CONFIG["batch_size"],
        shuffle     = False,
        num_workers = CONFIG["num_workers"],
        pin_memory  = True,
        persistent_workers= False,
        multiprocessing_context = "spawn"
    )

    # Model
    print(f"\nBuilding model ({train_dataset.num_classes} classes)...")
    model = ClassificationModel(
        num_classes   = train_dataset.num_classes,
        embedding_dim = CONFIG["embedding_dim"]
    ).to(device)

    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr           = CONFIG["learning_rate"],
        weight_decay = CONFIG["weight_decay"]
    )

    # Learning rate scheduler: reduce LR when val loss stops improving
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3, verbose=True
    )

    # --------------------------------------------------------
    # Training loop
    # --------------------------------------------------------
    print("\nStarting training...\n")
    print(f"{'Epoch':>6} | {'Train Loss':>10} | {'Train Acc':>9} | "
          f"{'Val Loss':>8} | {'Val Acc':>7} | {'LR':>8}")
    print("-" * 65)

    best_val_loss = float("inf")
    history = {"train_loss": [], "train_acc": [],
               "val_loss":   [], "val_acc":   []}

    for epoch in range(1, CONFIG["num_epochs"] + 1):

        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, criterion, device, epoch
        )
        val_loss, val_acc = validate(
            model, val_loader, criterion, device, epoch
        )

        # Step scheduler
        scheduler.step(val_loss)

        # Save history
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        # Print summary
        current_lr = optimizer.param_groups[0]["lr"]
        print(f"{epoch:>6} | {train_loss:>10.4f} | {train_acc:>9.4f} | "
              f"{val_loss:>8.4f} | {val_acc:>7.4f} | {current_lr:>8.6f}")

        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_path = os.path.join(CONFIG["save_dir"], "classification_best.pth")
            torch.save({
                "epoch"             : epoch,
                "model_state_dict"  : model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss"          : val_loss,
                "val_acc"           : val_acc,
                "num_classes"       : train_dataset.num_classes,
                "identity_to_label" : train_dataset.identity_to_label,
                "label_to_identity" : train_dataset.label_to_identity,
                "embedding_dim"     : CONFIG["embedding_dim"],
            }, save_path)
            print(f"         --> Best model saved (val_loss: {val_loss:.4f})")

    # Save final model
    torch.save({
        "epoch"             : CONFIG["num_epochs"],
        "model_state_dict"  : model.state_dict(),
        "num_classes"       : train_dataset.num_classes,
        "identity_to_label" : train_dataset.identity_to_label,
        "label_to_identity" : train_dataset.label_to_identity,
        "embedding_dim"     : CONFIG["embedding_dim"],
    }, os.path.join(CONFIG["save_dir"], "classification_final.pth"))

    print("\nTraining complete!")
    print(f"Best val loss : {best_val_loss:.4f}")
    print(f"Models saved to: {CONFIG['save_dir']}/")

    return history


# ============================================================
# Plot training curves
# ============================================================

def plot_history(history):
    import matplotlib.pyplot as plt

    epochs = range(1, len(history["train_loss"]) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    # Loss curve
    ax1.plot(epochs, history["train_loss"], label="Train Loss")
    ax1.plot(epochs, history["val_loss"],   label="Val Loss")
    ax1.set_title("Classification — Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend()
    ax1.grid(True)

    # Accuracy curve
    ax2.plot(epochs, history["train_acc"], label="Train Acc")
    ax2.plot(epochs, history["val_acc"],   label="Val Acc")
    ax2.set_title("Classification — Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    plt.savefig("models/classification_training_curves.png", dpi=150)
    plt.show()
    print("Training curves saved to models/classification_training_curves.png")


if __name__ == "__main__":
    history = train()
    plot_history(history)