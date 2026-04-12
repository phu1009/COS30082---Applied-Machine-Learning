import sys

print("="*50)
print("Checking libraries...")
print("="*50)

# PyTorch + GPU
import torch
print(f"[OK] PyTorch       : {torch.__version__}")
print(f"[OK] GPU available : {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"[OK] GPU name      : {torch.cuda.get_device_name(0)}")
    print(f"[OK] VRAM          : {torch.cuda.get_device_properties(0).total_memory // 1024**3} GB")

# OpenCV
import cv2
print(f"[OK] OpenCV        : {cv2.__version__}")

# Scikit-learn
import sklearn
print(f"[OK] Scikit-learn  : {sklearn.__version__}")

# Matplotlib
import matplotlib
print(f"[OK] Matplotlib    : {matplotlib.__version__}")

# Pillow
import PIL
print(f"[OK] Pillow        : {PIL.__version__}")

# MTCNN (facenet-pytorch)
from facenet_pytorch import MTCNN
print(f"[OK] MTCNN         : Ready")

# FER
from fer import FER
print(f"[OK] FER           : Ready")

print("="*50)
print("All libraries are ready! Let's start coding.")
print("="*50)