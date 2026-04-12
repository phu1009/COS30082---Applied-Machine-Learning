import os
import re
import cv2
import torch
import torch.nn.functional as F
from PIL import Image


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def sanitize_identity_name(name: str) -> str:
    """
    Convert user input into a safe folder name.
    Example:
        'Nguyen Van A' -> 'nguyen_van_a'
    """
    name = name.strip().lower()
    name = re.sub(r"\s+", "_", name)
    name = re.sub(r"[^a-zA-Z0-9_]", "", name)
    return name


def make_unique_identity_name(base_dir, desired_name):
    """
    If desired_name already exists, append _2, _3, ...
    """
    ensure_dir(base_dir)

    if not os.path.exists(os.path.join(base_dir, desired_name)):
        return desired_name

    idx = 2
    while True:
        candidate = f"{desired_name}_{idx}"
        if not os.path.exists(os.path.join(base_dir, candidate)):
            return candidate
        idx += 1


def generate_face_variants(face_bgr, img_size=(112, 112)):
    """
    Generate a few slightly different variants from one face crop
    to make registration more robust than saving identical copies.
    """
    if face_bgr is None or face_bgr.size == 0:
        return []

    base = cv2.resize(face_bgr, img_size)
    variants = []

    # 1. original
    variants.append(base)

    # 2. horizontal flip
    variants.append(cv2.flip(base, 1))

    # 3. brighter
    brighter = cv2.convertScaleAbs(base, alpha=1.08, beta=8)
    variants.append(brighter)

    # 4. darker
    darker = cv2.convertScaleAbs(base, alpha=0.92, beta=-8)
    variants.append(darker)

    # 5. slight blur
    blurred = cv2.GaussianBlur(base, (3, 3), 0)
    variants.append(blurred)

    return variants


def save_registered_face_samples(face_bgr, save_dir, identity_name, img_size=(112, 112)):
    identity_dir = os.path.join(save_dir, identity_name)
    ensure_dir(identity_dir)

    variants = generate_face_variants(face_bgr, img_size=img_size)

    saved_paths = []
    for i, img in enumerate(variants):
        filename = f"{identity_name}_{i+1:02d}.jpg"
        path = os.path.join(identity_dir, filename)
        cv2.imwrite(path, img)
        saved_paths.append(path)

    return identity_dir, saved_paths


def compute_identity_embedding(model, image_paths, transform, device):
    embeddings = []

    with torch.no_grad():
        for img_path in image_paths:
            img = Image.open(img_path).convert("RGB")
            tensor = transform(img).unsqueeze(0).to(device)

            emb = model.get_embedding(tensor)
            emb = F.normalize(emb, dim=1)
            embeddings.append(emb)

    if len(embeddings) == 0:
        return None

    mean_emb = torch.mean(torch.cat(embeddings, dim=0), dim=0, keepdim=True)
    mean_emb = F.normalize(mean_emb, dim=1)
    return mean_emb


def register_new_identity(face_bgr, model, transform, device, gallery, register_dir, custom_name=None):
    """
    Create a new identity folder, save samples, compute embedding,
    and add to in-memory gallery.

    Returns:
        identity_name, identity_dir
    """
    if custom_name is None or custom_name.strip() == "":
        raise ValueError("Identity name cannot be empty.")

    safe_name = sanitize_identity_name(custom_name)
    if safe_name == "":
        raise ValueError("Identity name is invalid after sanitization.")

    identity_name = make_unique_identity_name(register_dir, safe_name)

    identity_dir, saved_paths = save_registered_face_samples(
        face_bgr=face_bgr,
        save_dir=register_dir,
        identity_name=identity_name,
        img_size=(112, 112)
    )

    mean_emb = compute_identity_embedding(model, saved_paths, transform, device)
    if mean_emb is None:
        raise RuntimeError("Failed to compute embedding for registered identity.")

    gallery[identity_name] = mean_emb.to(device)
    return identity_name, identity_dir