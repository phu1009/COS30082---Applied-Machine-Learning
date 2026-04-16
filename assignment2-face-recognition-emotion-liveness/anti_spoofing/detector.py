import os
import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as transforms
import torchvision.models as models
from PIL import Image


# ============================================================
# Method 1: Texture Analysis (LBP-based)
# Detects flat/printed faces by analyzing skin texture patterns
# ============================================================

class TextureAnalyzer:
    """
    Uses Local Binary Patterns (LBP) to detect printed photos.
    Real faces have richer micro-texture variation than flat photos/screens.
    """

    def analyze(self, face_img):
        """
        Args:
            face_img: BGR numpy array (face region only)

        Returns:
            score (float): higher = more likely real
        """
        if face_img is None or face_img.size == 0:
            return 0.0

        gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (64, 64))

        lbp = self._compute_lbp(gray)

        hist, _ = np.histogram(lbp.ravel(), bins=256, range=(0, 256))
        hist = hist.astype(np.float32)
        hist /= (hist.sum() + 1e-7)

        # Higher entropy often means richer local texture
        entropy = -np.sum(hist * np.log2(hist + 1e-7))

        # Normalize to [0, 1]
        score = min(entropy / 6.0, 1.0)
        return float(score)

    def _compute_lbp(self, gray):
        """Simple 8-neighbor LBP implementation."""
        h, w = gray.shape
        lbp = np.zeros_like(gray, dtype=np.uint8)
        radius = 1

        for i in range(radius, h - radius):
            for j in range(radius, w - radius):
                center = gray[i, j]
                code = 0

                neighbors = [
                    gray[i - 1, j - 1], gray[i - 1, j], gray[i - 1, j + 1],
                    gray[i,     j + 1],
                    gray[i + 1, j + 1], gray[i + 1, j], gray[i + 1, j - 1],
                    gray[i,     j - 1]
                ]

                for k, n in enumerate(neighbors):
                    if n >= center:
                        code |= (1 << k)

                lbp[i, j] = code

        return lbp


# ============================================================
# Method 2: Reflection / Screen Heuristic Analysis
# Real faces reflect light differently than flat photos/screens
# ============================================================

class ReflectionAnalyzer:
    """
    Detects screen/phone spoofing using brightness, local variance,
    edge density, and brightness uniformity.

    This is still heuristic, but stronger than a simple bright-pixel rule.
    """

    def analyze(self, face_img):
        """
        Returns:
            score (float): higher = more likely real
        """
        if face_img is None or face_img.size == 0:
            return 0.0

        gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (128, 128))

        # 1) Bright highlight ratio
        _, bright_mask = cv2.threshold(gray, 210, 255, cv2.THRESH_BINARY)
        bright_ratio = bright_mask.sum() / (255.0 * gray.size)

        # 2) Local variance after blur subtraction
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        variance = np.var(gray.astype(np.float32) - blur.astype(np.float32))
        norm_var = min(variance / 120.0, 1.0)

        # 3) Edge density
        edge_map = cv2.Canny(gray, 80, 160)
        edge_ratio = float(np.mean(edge_map > 0))

        # 4) Uniformity of intensity
        # High uniformity can indicate a displayed image on screen
        std_intensity = float(np.std(gray.astype(np.float32)))
        uniform_score = 1.0 - min(std_intensity / 70.0, 1.0)

        # Penalize likely phone/screen traits
        spoof_penalty = 0.0
        if bright_ratio > 0.18:
            spoof_penalty += 0.25
        if uniform_score > 0.55:
            spoof_penalty += 0.20
        if edge_ratio < 0.03:
            spoof_penalty += 0.10

        # Base score: real faces tend to have more non-uniformity
        score = 0.35 + 0.45 * norm_var + 0.20 * edge_ratio
        score -= spoof_penalty

        return float(np.clip(score, 0.0, 1.0))


# ============================================================
# Method 3: Deep Learning Classifier
# MobileNetV2-based binary classifier (real vs spoof)
# ============================================================

class DeepSpoofDetector:
    """
    Deep learning based liveness detector.

    If model_path is provided and valid, it loads custom trained weights.
    Otherwise, the deep branch remains unavailable.
    """

    def __init__(self, model_path=None):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
        self.model = self._build_model()
        self.is_loaded = False

        if model_path and os.path.exists(model_path):
            self._load(model_path)

    def _build_model(self):
        net = models.mobilenet_v2(
            weights=models.MobileNet_V2_Weights.DEFAULT
        )
        net.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(net.last_channel, 128),
            nn.ReLU(),
            nn.Linear(128, 2)
        )
        return net.to(self.device)

    def _load(self, path):
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()
        self.is_loaded = True
        print(f"[DeepSpoofDetector] Loaded from {path}")

    def predict(self, face_img):
        """
        Returns:
            (is_real, confidence)
        """
        if face_img is None:
            return False, 0.0

        if isinstance(face_img, np.ndarray):
            face_img = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
            face_img = Image.fromarray(face_img)

        tensor = self.transform(face_img).unsqueeze(0).to(self.device)

        self.model.eval()
        with torch.no_grad():
            logits = self.model(tensor)
            probs = torch.softmax(logits, dim=1)
            pred = probs.argmax(1).item()
            conf = probs[0][pred].item()

        return (pred == 1), conf


# ============================================================
# LivenessDetector — Ensemble
# ============================================================

class LivenessDetector:
    """
    Combines multiple methods for liveness detection:

    1. Texture Analysis
    2. Reflection Analysis
    3. Deep Learning (optional if trained model exists)

    Final decision = weighted or fallback fusion score.
    """

    def __init__(self, model_path=None):
        self.texture = TextureAnalyzer()
        self.reflection = ReflectionAnalyzer()
        self.deep = DeepSpoofDetector(model_path)

        # Slightly stricter threshold for anti-spoofing
        self.threshold = 0.60

    def predict(self, face_img):
        """
        Args:
            face_img: BGR numpy array (face crop from OpenCV)

        Returns:
            is_real (bool)
            confidence (float)
            details (dict)
        """
        if face_img is None or face_img.size == 0:
            return False, 0.0, {
                "texture": 0.0,
                "reflection": 0.0,
                "deep": -1.0,
                "final": 0.0,
            }

        texture_score = self.texture.analyze(face_img)
        reflection_score = self.reflection.analyze(face_img)

        if self.deep.is_loaded:
            is_real_deep, deep_conf = self.deep.predict(face_img)
            deep_score = deep_conf if is_real_deep else (1.0 - deep_conf)

            # When deep model exists, trust it more
            final_score = (
                0.25 * texture_score +
                0.25 * reflection_score +
                0.50 * deep_score
            )
        else:
            # No trained deep model yet
            deep_score = -1.0

            # Heuristic fallback
            final_score = (
                0.45 * texture_score +
                0.55 * reflection_score
            )

        final_score = float(np.clip(final_score, 0.0, 1.0))
        is_real = final_score >= self.threshold

        details = {
            "texture": round(float(texture_score), 3),
            "reflection": round(float(reflection_score), 3),
            "deep": round(float(deep_score), 3),
            "final": round(float(final_score), 3),
        }

        return is_real, final_score, details

    def predict_frame(self, frame, face_bbox=None):
        """
        Convenience method: takes full frame + optional bbox.

        Args:
            frame: full BGR frame from webcam
            face_bbox: (x, y, w, h) or None

        Returns:
            is_real, confidence, details, label_text, color
        """
        if frame is None or frame.size == 0:
            return False, 0.0, {}, "NO FRAME", (0, 0, 255)

        if face_bbox is not None:
            x, y, w, h = face_bbox

            x = max(0, x)
            y = max(0, y)
            w = max(1, w)
            h = max(1, h)

            x2 = min(frame.shape[1], x + w)
            y2 = min(frame.shape[0], y + h)

            face_crop = frame[y:y2, x:x2]
        else:
            face_crop = frame

        if face_crop is None or face_crop.size == 0:
            return False, 0.0, {}, "INVALID FACE CROP", (0, 0, 255)

        is_real, conf, details = self.predict(face_crop)

        label = f"REAL ({conf:.2f})" if is_real else f"SPOOF ({conf:.2f})"
        color = (0, 255, 0) if is_real else (0, 0, 255)

        return is_real, conf, details, label, color