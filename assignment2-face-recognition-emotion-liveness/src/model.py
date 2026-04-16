import torch
import torch.nn as nn
import torchvision.models as models
import torch.nn.functional as F


# ============================================================
# Face Embedding Network (shared backbone for both approaches)
# ============================================================

class FaceEmbeddingNet(nn.Module):
    """
    CNN backbone that extracts a compact face embedding vector.
    Uses pretrained ResNet-18 as feature extractor.
    Output: L2-normalized embedding vector of size embedding_dim.
    """
    def __init__(self, embedding_dim=512):
        super(FaceEmbeddingNet, self).__init__()

        # Load pretrained ResNet-18
        resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

        # Remove the final classification layer (fc)
        # Keep everything up to the average pooling layer
        self.backbone = nn.Sequential(*list(resnet.children())[:-1])

        # Add custom embedding head
        self.embedding_head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512, embedding_dim),
            nn.BatchNorm1d(embedding_dim)
        )

    def forward(self, x):
        # Extract features from backbone
        features = self.backbone(x)          # [batch, 512, 1, 1]

        # Project to embedding space
        embedding = self.embedding_head(features)  # [batch, embedding_dim]

        # L2 normalize so all embeddings lie on a unit hypersphere
        embedding = F.normalize(embedding, p=2, dim=1)

        return embedding


# ============================================================
# Approach 1 — Classification Model (Softmax)
# ============================================================

class ClassificationModel(nn.Module):
    """
    Wraps FaceEmbeddingNet with a softmax classifier.
    Used for classification-based training (Approach 1).

    During training  : returns class logits
    During inference : returns face embedding (for verification)
    """
    def __init__(self, num_classes, embedding_dim=512):
        super(ClassificationModel, self).__init__()
        self.embedding_net = FaceEmbeddingNet(embedding_dim)
        self.classifier = nn.Linear(embedding_dim, num_classes)

    def forward(self, x, return_embedding=False):
        embedding = self.embedding_net(x)

        if return_embedding:
            # Inference mode: return embedding for face verification
            return embedding

        # Training mode: return logits for cross-entropy loss
        logits = self.classifier(embedding)
        return logits

    def get_embedding(self, x):
        """Shortcut to get embedding directly."""
        return self.embedding_net(x)


# ============================================================
# Approach 2 — Triplet Loss (Metric Learning)
# ============================================================

class TripletModel(nn.Module):
    """
    Uses FaceEmbeddingNet directly with triplet loss.
    No classifier head needed.
    """
    def __init__(self, embedding_dim=512):
        super(TripletModel, self).__init__()
        self.embedding_net = FaceEmbeddingNet(embedding_dim)

    def forward(self, anchor, positive, negative):
        """
        Takes a triplet and returns three embeddings.
        Used during training.
        """
        emb_anchor   = self.embedding_net(anchor)
        emb_positive = self.embedding_net(positive)
        emb_negative = self.embedding_net(negative)
        return emb_anchor, emb_positive, emb_negative

    def get_embedding(self, x):
        """Get embedding for a single image. Used during inference."""
        return self.embedding_net(x)


# ============================================================
# Triplet Loss Function
# ============================================================

class TripletLoss(nn.Module):
    """
    Triplet loss with margin.

    Loss = max(0, d(anchor, positive) - d(anchor, negative) + margin)

    Goal:
    - Minimize distance between anchor and positive (same person)
    - Maximize distance between anchor and negative (different person)
    """
    def __init__(self, margin=0.5):
        super(TripletLoss, self).__init__()
        self.margin = margin

    def forward(self, anchor, positive, negative):
        # Euclidean distance
        d_positive = torch.norm(anchor - positive, p=2, dim=1)  # [batch]
        d_negative = torch.norm(anchor - negative, p=2, dim=1)  # [batch]

        # Triplet loss
        losses = torch.clamp(d_positive - d_negative + self.margin, min=0.0)

        return losses.mean()


# ============================================================
# Quick model summary
# ============================================================

if __name__ == "__main__":
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Dummy batch: 4 images, 3 channels, 112x112
    dummy = torch.randn(4, 3, 112, 112).to(device)

    # Test Classification Model
    print("\n--- Classification Model ---")
    cls_model = ClassificationModel(num_classes=4000, embedding_dim=512).to(device)
    logits = cls_model(dummy)
    embeddings = cls_model(dummy, return_embedding=True)
    print(f"Input shape     : {dummy.shape}")
    print(f"Logits shape    : {logits.shape}")        # [4, 4000]
    print(f"Embedding shape : {embeddings.shape}")    # [4, 512]

    # Test Triplet Model
    print("\n--- Triplet Model ---")
    tri_model = TripletModel(embedding_dim=512).to(device)
    a, p, n = tri_model(dummy, dummy, dummy)
    print(f"Anchor emb shape: {a.shape}")             # [4, 512]

    # Test Triplet Loss
    print("\n--- Triplet Loss ---")
    criterion = TripletLoss(margin=0.5)
    loss = criterion(a, p, n)
    print(f"Triplet loss (dummy): {loss.item():.4f}")  # should be ~0 (same input)

    print("\nModel checks passed!")