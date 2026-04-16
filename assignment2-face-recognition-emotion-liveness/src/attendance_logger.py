import os
import csv
from datetime import datetime


def ensure_parent_dir(file_path):
    parent = os.path.dirname(file_path)
    if parent:
        os.makedirs(parent, exist_ok=True)


def init_attendance_log(csv_path):
    ensure_parent_dir(csv_path)

    if not os.path.exists(csv_path):
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["timestamp", "identity", "emotion", "liveness"])


def append_attendance(csv_path, identity, emotion, liveness):
    init_attendance_log(csv_path)

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([timestamp, identity, emotion, liveness])