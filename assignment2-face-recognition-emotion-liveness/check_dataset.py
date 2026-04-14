from src.dataset import ClassificationDataset, TripletDataset, get_transforms

# --- Test Classification Dataset ---
print("=" * 50)
print("Testing ClassificationDataset...")
train_dataset = ClassificationDataset(
    data_dir="data/classification_data/train_data",
    transform=get_transforms(is_train=True),
    max_people=100  # load only 100 people for quick test
)

img, label = train_dataset[0]
print(f"Image shape  : {img.shape}")    # expected: torch.Size([3, 112, 112])
print(f"Label        : {label}")
print(f"Num classes  : {train_dataset.num_classes}")

# --- Test Triplet Dataset ---
print()
print("=" * 50)
print("Testing TripletDataset...")
triplet_dataset = TripletDataset(
    data_dir="data/classification_data/train_data",
    transform=get_transforms(is_train=True),
    max_people=100
)

anchor, positive, negative = triplet_dataset[0]
print(f"Anchor shape  : {anchor.shape}")
print(f"Positive shape: {positive.shape}")
print(f"Negative shape: {negative.shape}")

print()
print("All dataset checks passed! Ready to train.")