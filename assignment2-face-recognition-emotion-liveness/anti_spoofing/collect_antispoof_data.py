import os
import cv2
import time

# Instructions: 
#   r: Switch to real mode
#   s: Switch to spoof mode
#   c: Take a single photo
#   a: Turn auto capture on/off
#   q: Exit


# ==============================
# Config
# ==============================
BASE_DIR = "data/anti_spoofing"
TRAIN_RATIO = 0.8
IMG_SIZE = 224
SAVE_INTERVAL = 0.5  # seconds between saves

# labels
LABELS = {
    "r": ("1_real", "REAL"),
    "s": ("0_spoof", "SPOOF")
}


# ==============================
# Create folders
# ==============================
def make_dirs():
    for split in ["train", "val"]:
        for cls in ["0_spoof", "1_real"]:
            os.makedirs(os.path.join(BASE_DIR, split, cls), exist_ok=True)


# ==============================
# Helper: decide train/val
# ==============================
def choose_split(counter):
    # simple 80/20 split by counter
    return "train" if (counter % 10) < int(TRAIN_RATIO * 10) else "val"


# ==============================
# Main
# ==============================
def main():
    make_dirs()

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Cannot open webcam.")
        return

    current_label_key = "r"   # default = real
    last_save_time = 0
    counters = {
        "0_spoof": 0,
        "1_real": 0
    }

    print("=== Anti-Spoofing Data Collection ===")
    print("Controls:")
    print("  r = switch to REAL mode")
    print("  s = switch to SPOOF mode")
    print("  c = capture one image now")
    print("  a = toggle auto-capture on/off")
    print("  q = quit")
    print()

    auto_capture = False

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        display = frame.copy()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(100, 100)
        )

        face_crop = None
        bbox = None

        if len(faces) > 0:
            # take biggest face
            x, y, w, h = max(faces, key=lambda b: b[2] * b[3])

            pad = int(0.15 * max(w, h))
            x1 = max(0, x - pad)
            y1 = max(0, y - pad)
            x2 = min(frame.shape[1], x + w + pad)
            y2 = min(frame.shape[0], y + h + pad)

            bbox = (x1, y1, x2, y2)
            face_crop = frame[y1:y2, x1:x2]

            cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 0), 2)

        class_dir, label_text = LABELS[current_label_key]
        current_count = counters[class_dir]

        cv2.putText(display, f"Mode: {label_text}", (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
        cv2.putText(display, f"Saved {class_dir}: {current_count}", (20, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(display, f"Auto capture: {'ON' if auto_capture else 'OFF'}", (20, 105),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(display, "r=REAL  s=SPOOF  c=Capture  a=Auto  q=Quit", (20, 140),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)

        # auto capture
        if auto_capture and face_crop is not None:
            now = time.time()
            if now - last_save_time >= SAVE_INTERVAL:
                counters[class_dir] += 1
                split = choose_split(counters[class_dir])

                save_dir = os.path.join(BASE_DIR, split, class_dir)
                filename = f"{class_dir}_{counters[class_dir]:05d}.jpg"
                save_path = os.path.join(save_dir, filename)

                resized = cv2.resize(face_crop, (IMG_SIZE, IMG_SIZE))
                cv2.imwrite(save_path, resized)

                last_save_time = now
                print(f"[SAVED] {save_path}")

        cv2.imshow("Collect Anti-Spoofing Data", display)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break
        elif key == ord("r"):
            current_label_key = "r"
            print("Switched to REAL mode")
        elif key == ord("s"):
            current_label_key = "s"
            print("Switched to SPOOF mode")
        elif key == ord("a"):
            auto_capture = not auto_capture
            print(f"Auto capture = {auto_capture}")
        elif key == ord("c"):
            if face_crop is not None:
                counters[class_dir] += 1
                split = choose_split(counters[class_dir])

                save_dir = os.path.join(BASE_DIR, split, class_dir)
                filename = f"{class_dir}_{counters[class_dir]:05d}.jpg"
                save_path = os.path.join(save_dir, filename)

                resized = cv2.resize(face_crop, (IMG_SIZE, IMG_SIZE))
                cv2.imwrite(save_path, resized)

                print(f"[SAVED] {save_path}")
            else:
                print("No face detected, cannot save.")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()