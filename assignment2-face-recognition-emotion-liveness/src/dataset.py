import os
import random
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as transforms


# ============================================================
# Transforms
# ============================================================

def get_transforms(is_train=True):
    """
    Returns image transforms.
    - Train: augmentation to improve generalization
    - Val/Test: only resize + normalize
    """
    if is_train:
        return transforms.Compose([
            transforms.Resize((112, 112)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
            transforms.RandomRotation(degrees=10),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5],
                                 std=[0.5, 0.5, 0.5])
        ])
    else:
        return transforms.Compose([
            transforms.Resize((112, 112)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5],
                                 std=[0.5, 0.5, 0.5])
        ])


# ============================================================
# Classification Dataset (Approach 1)
# ============================================================

class ClassificationDataset(Dataset):
    """
    Loads images from directory where each subfolder = one identity.
    Returns (image, label) pairs for classification training.
    """
    def __init__(self, data_dir, transform=None, max_people=None):
        self.data_dir = data_dir
        self.transform = transform
        self.samples = []   # list of (img_path, label)

        # Get all identity folders
        all_identities = sorted(os.listdir(data_dir))

        # Limit number of identities (useful for quick testing)
        if max_people:
            all_identities = all_identities[:max_people]

        # Create mapping: folder name -> integer label
        # e.g. 'n000003' -> 0, 'n000010' -> 1, ...
        self.identity_to_label = {
            name: idx for idx, name in enumerate(all_identities)
        }
        self.label_to_identity = {
            idx: name for name, idx in self.identity_to_label.items()
        }
        self.num_classes = len(all_identities)

        # Collect all image paths
        for identity in all_identities:
            identity_dir = os.path.join(data_dir, identity)
            if not os.path.isdir(identity_dir):
                continue
            label = self.identity_to_label[identity]
            for img_name in os.listdir(identity_dir):
                if img_name.lower().endswith(('.jpg', '.jpeg', '.png')):
                    img_path = os.path.join(identity_dir, img_name)
                    self.samples.append((img_path, label))

        print(f"[ClassificationDataset] {len(self.samples)} images, "
              f"{self.num_classes} identities | {data_dir}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        img = Image.open(img_path).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, label


# ============================================================
# Triplet Dataset (Approach 2 - Metric Learning)
# ============================================================

class TripletDataset(Dataset):
    """
    Returns triplets (anchor, positive, negative) for triplet loss training.
    - anchor + positive: same identity
    - negative: different identity
    """
    def __init__(self, data_dir, transform=None, max_people=None):
        self.transform = transform

        # Group images by identity: {identity: [path1, path2, ...]}
        self.identity_to_imgs = {}

        all_identities = sorted(os.listdir(data_dir))
        if max_people:
            all_identities = all_identities[:max_people]

        for identity in all_identities:
            identity_dir = os.path.join(data_dir, identity)
            if not os.path.isdir(identity_dir):
                continue
            imgs = [
                os.path.join(identity_dir, f)
                for f in os.listdir(identity_dir)
                if f.lower().endswith(('.jpg', '.jpeg', '.png'))
            ]
            # Need at least 2 images per identity (anchor + positive)
            if len(imgs) >= 2:
                self.identity_to_imgs[identity] = imgs

        self.identities = list(self.identity_to_imgs.keys())
        self.num_classes = len(self.identities)
        self.total = sum(len(v) for v in self.identity_to_imgs.values())

        print(f"[TripletDataset] {self.total} images, "
              f"{self.num_classes} identities | {data_dir}")

    def __len__(self):
        return self.total

    def __getitem__(self, idx):
        # Randomly pick anchor identity
        anchor_identity = random.choice(self.identities)
        imgs = self.identity_to_imgs[anchor_identity]

        # Pick 2 different images from same identity
        anchor_path, positive_path = random.sample(imgs, 2)

        # Pick a different identity for negative
        negative_identity = random.choice(
            [i for i in self.identities if i != anchor_identity]
        )
        negative_path = random.choice(self.identity_to_imgs[negative_identity])

        anchor   = self._load(anchor_path)
        positive = self._load(positive_path)
        negative = self._load(negative_path)

        return anchor, positive, negative

    def _load(self, path):
        img = Image.open(path).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img


# ============================================================
# Verification Dataset (for AUC evaluation)
# ============================================================

class VerificationDataset(Dataset):
    """
    Reads verification_pairs_val.txt for AUC evaluation.
    Each line: img1_path  img2_path  label (1=same person, 0=different)
    """
    def __init__(self, pairs_file, data_dir, transform=None):
        self.pairs = []
        self.transform = transform

        with open(pairs_file, 'r') as f:
            for line in f.readlines():
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) == 3:
                    img1, img2, label = parts
                    img1_full = os.path.join(data_dir, img1)
                    img2_full = os.path.join(data_dir, img2)
                    self.pairs.append((img1_full, img2_full, int(label)))

        print(f"[VerificationDataset] {len(self.pairs)} pairs | {pairs_file}")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        img1_path, img2_path, label = self.pairs[idx]
        img1 = Image.open(img1_path).convert('RGB')
        img2 = Image.open(img2_path).convert('RGB')
        if self.transform:
            img1 = self.transform(img1)
            img2 = self.transform(img2)
        return img1, img2, label