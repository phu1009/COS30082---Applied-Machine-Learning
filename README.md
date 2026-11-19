# COS30082 – Applied Machine Learning

Assignments for **COS30082 Applied Machine Learning** at Swinburne University of Technology (Hanoi), Semester 1 2026 (March – April 2026).

## 1. Image Classification ([`assignment1-image-classification`](assignment1-image-classification)) – Mar 2026
TensorFlow/Keras pipeline trained on a Kaggle image dataset (train/val/test split with `splitfolders`, `ImageDataGenerator` augmentation):
- **Model A** – CNN trained from scratch
- **Model B** – transfer learning on **MobileNetV2**, then fine-tuning with the base unfrozen at a very low learning rate
- Early stopping, top-1 accuracy, per-class accuracy and confusion matrix for comparison
- Files: `image_classification.py`, the Kaggle notebook `image-classification.ipynb`, and the report (`.docx`)

## 2. Face Recognition Attendance with Emotion & Liveness Detection ([`assignment2-face-recognition-emotion-liveness`](assignment2-face-recognition-emotion-liveness)) – Apr 2026
Real-time webcam attendance system (`main.py`) built with PyTorch and OpenCV:
- **Face verification** with a **ResNet-18** embedding network, trained two ways and compared: classification (softmax) vs. **metric learning with triplet loss** (`src/train_classification.py`, `src/train_metric.py`)
- Evaluation with ROC curves / AUC on verification pairs (`src/evaluate.py`, `models/*.png`)
- **Anti-spoofing / liveness**: MobileNetV2 real-vs-spoof classifier with its own data-collection and training scripts (`anti_spoofing/`)
- **Emotion recognition** with DeepFace (`emotion/detector.py`)
- New-identity registration from the webcam (`src/register_utils.py`) and CSV attendance logging (`src/attendance_logger.py`)
- Report: `facial_recognition_report.docx`

## Tech stack
Python · TensorFlow/Keras · PyTorch/torchvision · OpenCV · DeepFace · scikit-learn · NumPy · Matplotlib

## Notes
- Datasets, trained weights (`*.pth`, ~380 MB), logs and the demo video are not committed because of their size; training scripts regenerate the models.
- Commit dates reflect the original file modification dates of the coursework; the content was published on GitHub in November 2026.
