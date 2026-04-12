import os

train_dir = "data/classification_data/train_data"
identities = os.listdir(train_dir)
print(f"Number of identities: {len(identities)}")
print(f"Example of first 5 identities: {identities[:5]}")

# Count total number of images
total = sum(len(os.listdir(os.path.join(train_dir, p))) for p in identities)
print(f"Total number of training images: {total}")
