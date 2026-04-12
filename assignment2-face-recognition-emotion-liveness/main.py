import os
import sys
import time

import cv2
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.dataset import get_transforms
from src.model import ClassificationModel
from anti_spoofing.detector import LivenessDetector
from emotion.detector import EmotionDetector
from src.register_utils import register_new_identity
from src.attendance_logger import init_attendance_log, append_attendance


CONFIG = {
    "recognition_model_path": "models/classification_best.pth",

    # runtime database
    "gallery_dir": "data/registered_faces",
    "gallery_images_per_identity": 10,
    "gallery_max_identities": None,

    # open-set recognition
    "recognition_threshold": 0.80,
    "recognition_margin": 0.03,

    # temporal smoothing
    "known_frames_required": 3,
    "unknown_frames_required": 2,

    # anti-spoof
    "anti_spoof_model_path": "models/anti_spoof_best.pth",

    # emotion
    "emotion_every_n_frames": 5,

    # registration
    "register_dir": "data/registered_faces",
    "allow_register": True,

    # attendance log
    "attendance_log_path": "logs/attendance_log.csv",
    "attendance_cooldown_seconds": 10,

    # webcam / face detection
    "camera_index": 0,
    "min_face_size": 100,
    "face_padding_ratio": 0.15,

    # device
    "device": "cuda" if torch.cuda.is_available() else "cpu",
}


def load_recognition_model(checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location=device)

    model = ClassificationModel(
        num_classes=checkpoint["num_classes"],
        embedding_dim=checkpoint["embedding_dim"]
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print(f"[OK] Recognition model loaded from {checkpoint_path}")
    print(
        f"     num_classes={checkpoint['num_classes']}, "
        f"embedding_dim={checkpoint['embedding_dim']}"
    )
    return model


def list_identity_images(identity_dir):
    valid_ext = (".jpg", ".jpeg", ".png")
    return [
        os.path.join(identity_dir, f)
        for f in sorted(os.listdir(identity_dir))
        if f.lower().endswith(valid_ext)
    ]


def build_gallery(
    model,
    data_dir,
    transform,
    device,
    max_images_per_identity=10,
    max_identities=None
):
    gallery = {}

    os.makedirs(data_dir, exist_ok=True)

    identities = sorted(os.listdir(data_dir))
    identities = [x for x in identities if os.path.isdir(os.path.join(data_dir, x))]

    if max_identities is not None:
        identities = identities[:max_identities]

    print(f"[INFO] Building runtime gallery from {data_dir}")
    print(f"[INFO] Found {len(identities)} registered identities")

    with torch.no_grad():
        for identity in identities:
            identity_dir = os.path.join(data_dir, identity)
            image_paths = list_identity_images(identity_dir)

            if len(image_paths) == 0:
                continue

            image_paths = image_paths[:max_images_per_identity]

            embeddings = []
            for img_path in image_paths:
                img = Image.open(img_path).convert("RGB")
                tensor = transform(img).unsqueeze(0).to(device)

                emb = model.get_embedding(tensor)
                emb = F.normalize(emb, dim=1)
                embeddings.append(emb)

            if embeddings:
                mean_emb = torch.mean(torch.cat(embeddings, dim=0), dim=0, keepdim=True)
                mean_emb = F.normalize(mean_emb, dim=1)
                gallery[identity] = mean_emb

    print(f"[OK] Runtime gallery ready")
    print(f"     total identities: {len(gallery)}")
    return gallery


def recognize_face(model, face_bgr, transform, gallery, device, threshold=0.80, margin=0.03):
    if face_bgr is None or face_bgr.size == 0:
        return "Unknown", 0.0, -1.0

    if len(gallery) == 0:
        return "Unknown", 0.0, -1.0

    face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
    face_pil = Image.fromarray(face_rgb)

    with torch.no_grad():
        tensor = transform(face_pil).unsqueeze(0).to(device)
        emb = model.get_embedding(tensor)
        emb = F.normalize(emb, dim=1)

        scores = []
        for identity, gallery_emb in gallery.items():
            score = F.cosine_similarity(emb, gallery_emb, dim=1).item()
            scores.append((identity, score))

    if not scores:
        return "Unknown", 0.0, -1.0

    scores.sort(key=lambda x: x[1], reverse=True)

    best_name, best_score = scores[0]
    second_best_score = scores[1][1] if len(scores) > 1 else -1.0

    if best_score < threshold:
        return "Unknown", best_score, second_best_score

    if second_best_score >= 0 and (best_score - second_best_score) < margin:
        return "Unknown", best_score, second_best_score

    return best_name, best_score, second_best_score


def largest_face(faces):
    return max(faces, key=lambda b: b[2] * b[3])


def pad_bbox(x, y, w, h, frame_shape, pad_ratio=0.15):
    pad = int(pad_ratio * max(w, h))

    x1 = max(0, x - pad)
    y1 = max(0, y - pad)
    x2 = min(frame_shape[1], x + w + pad)
    y2 = min(frame_shape[0], y + h + pad)

    return x1, y1, x2, y2


def draw_text(frame, text, org, color, scale=0.7, thickness=2):
    cv2.putText(
        frame,
        text,
        org,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        thickness,
        cv2.LINE_AA
    )


def main():
    device = torch.device(CONFIG["device"])
    print(f"Device: {device}")

    recognition_transform = get_transforms(is_train=False)

    recognition_model = load_recognition_model(
        CONFIG["recognition_model_path"],
        device
    )

    gallery = build_gallery(
        model=recognition_model,
        data_dir=CONFIG["gallery_dir"],
        transform=recognition_transform,
        device=device,
        max_images_per_identity=CONFIG["gallery_images_per_identity"],
        max_identities=CONFIG["gallery_max_identities"]
    )

    anti_spoof_path = CONFIG["anti_spoof_model_path"]
    if os.path.exists(anti_spoof_path):
        liveness_detector = LivenessDetector(anti_spoof_path)
        print(f"[OK] Anti-spoof model loaded from {anti_spoof_path}")
    else:
        liveness_detector = LivenessDetector()
        print("[WARN] Anti-spoof model not found. Using fallback heuristic detector.")

    emotion_detector = EmotionDetector()
    print("[OK] Emotion detector initialized")

    os.makedirs(CONFIG["register_dir"], exist_ok=True)

    init_attendance_log(CONFIG["attendance_log_path"])
    last_attendance_times = {}

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    cap = cv2.VideoCapture(CONFIG["camera_index"])
    if not cap.isOpened():
        print("[ERROR] Cannot open webcam.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    frame_count = 0

    last_emotion_label = "Unknown"
    last_emotion_conf = 0.0

    displayed_name = "Unknown"
    displayed_similarity = 0.0
    displayed_second_similarity = -1.0

    current_candidate_name = None
    current_candidate_count = 0
    unknown_streak = 0

    current_face_crop = None
    current_is_real = False

    status_message = ""
    status_color = (255, 255, 255)
    status_frames_left = 0

    # inline registration state
    register_mode = False
    typed_name = ""

    print("System started.")
    print("Press Q to quit.")
    print("Press R to register when the face is REAL and Unknown.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        display = frame.copy()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(CONFIG["min_face_size"], CONFIG["min_face_size"])
        )

        if len(faces) == 0:
            draw_text(display, "No face detected", (20, 40), (0, 0, 255), 0.9, 2)
            current_candidate_name = None
            current_candidate_count = 0
            unknown_streak = 0
            current_face_crop = None
            current_is_real = False
            last_emotion_label = "Unknown"
            last_emotion_conf = 0.0
            displayed_name = "Unknown"
            displayed_similarity = 0.0
            displayed_second_similarity = -1.0

        else:
            x, y, w, h = largest_face(faces)
            x1, y1, x2, y2 = pad_bbox(
                x, y, w, h,
                frame.shape,
                pad_ratio=CONFIG["face_padding_ratio"]
            )

            bbox = (x1, y1, x2 - x1, y2 - y1)

            is_real, live_conf, details, live_label, live_color = liveness_detector.predict_frame(
                frame,
                face_bbox=bbox
            )

            cv2.rectangle(display, (x1, y1), (x2, y2), live_color, 2)

            draw_text(display, f"Liveness: {live_label}", (20, 40), live_color, 0.9, 2)
            draw_text(display, f"Texture: {details.get('texture', 0):.2f}", (20, 80), (255, 255, 255), 0.6, 1)
            draw_text(display, f"Reflect: {details.get('reflection', 0):.2f}", (20, 110), (255, 255, 255), 0.6, 1)

            deep_score = details.get("deep", -1)
            deep_text = "N/A" if deep_score < 0 else f"{deep_score:.2f}"
            draw_text(display, f"Deep: {deep_text}", (20, 140), (255, 255, 255), 0.6, 1)
            draw_text(display, f"Final: {details.get('final', 0):.2f}", (20, 170), (255, 255, 255), 0.6, 1)

            if is_real:
                face_crop = frame[y1:y2, x1:x2]
                current_face_crop = face_crop.copy()
                current_is_real = True

                pred_name, similarity, second_similarity = recognize_face(
                    recognition_model,
                    face_crop,
                    recognition_transform,
                    gallery,
                    device,
                    threshold=CONFIG["recognition_threshold"],
                    margin=CONFIG["recognition_margin"]
                )

                if frame_count % CONFIG["emotion_every_n_frames"] == 0:
                    last_emotion_label, last_emotion_conf = emotion_detector.predict(face_crop)

                if pred_name == "Unknown":
                    unknown_streak += 1
                    current_candidate_name = None
                    current_candidate_count = 0

                    if unknown_streak >= CONFIG["unknown_frames_required"]:
                        displayed_name = "Unknown"
                        displayed_similarity = similarity
                        displayed_second_similarity = second_similarity
                else:
                    unknown_streak = 0

                    if pred_name == current_candidate_name:
                        current_candidate_count += 1
                    else:
                        current_candidate_name = pred_name
                        current_candidate_count = 1

                    if current_candidate_count >= CONFIG["known_frames_required"]:
                        displayed_name = pred_name
                        displayed_similarity = similarity
                        displayed_second_similarity = second_similarity

                gap_now = similarity - second_similarity if second_similarity >= 0 else similarity
                gap_display = (
                    displayed_similarity - displayed_second_similarity
                    if displayed_second_similarity >= 0 else displayed_similarity
                )

                name_color = (0, 255, 0) if displayed_name != "Unknown" else (0, 255, 255)

                draw_text(display, f"{displayed_name} ({displayed_similarity:.2f})",
                          (x1, max(30, y1 - 10)), name_color, 0.7, 2)

                draw_text(display, f"Emotion: {last_emotion_label} ({last_emotion_conf:.2f})",
                          (20, 200), (255, 255, 0), 0.6, 2)

                draw_text(display,
                          f"Rec score: {similarity:.2f} | second: {second_similarity:.2f} | gap: {gap_now:.2f}",
                          (20, 230), (220, 220, 220), 0.55, 1)

                draw_text(display,
                          f"Displayed gap: {gap_display:.2f}",
                          (20, 255), (220, 220, 220), 0.55, 1)

                if displayed_name == "Unknown":
                    draw_text(display, "Unknown face - please register",
                              (20, 285), (0, 255, 255), 0.65, 2)
                    draw_text(display, "Press R to start typing name",
                              (20, 315), (0, 255, 255), 0.6, 2)
                else:
                    now = time.time()
                    last_time = last_attendance_times.get(displayed_name, 0)

                    if now - last_time >= CONFIG["attendance_cooldown_seconds"]:
                        try:
                            append_attendance(
                                csv_path=CONFIG["attendance_log_path"],
                                identity=displayed_name,
                                emotion=last_emotion_label,
                                liveness="REAL"
                            )
                            last_attendance_times[displayed_name] = now

                            status_message = f"Attendance marked for {displayed_name}"
                            status_color = (0, 255, 0)
                            status_frames_left = 60
                        except PermissionError:
                            status_message = "Attendance log is open. Close the CSV file."
                            status_color = (0, 0, 255)
                            status_frames_left = 120
                            print("[WARN] Cannot write attendance log because the CSV file is currently open.")

            else:
                current_face_crop = None
                current_is_real = False
                last_emotion_label = "Unknown"
                last_emotion_conf = 0.0
                displayed_name = "Unknown"
                displayed_similarity = 0.0
                displayed_second_similarity = -1.0
                current_candidate_name = None
                current_candidate_count = 0
                unknown_streak = 0

                draw_text(display, "Access Denied - Spoof detected",
                          (x1, max(30, y1 - 10)), (0, 0, 255), 0.7, 2)

                draw_text(display, "Emotion: blocked for spoof face",
                          (20, 200), (0, 0, 255), 0.6, 2)

        if register_mode:
            draw_text(display, "REGISTER MODE", (20, 350), (0, 255, 255), 0.8, 2)
            draw_text(display, f"Type name: {typed_name}", (20, 385), (0, 255, 255), 0.7, 2)
            draw_text(display, "Enter = confirm | Backspace = delete | Esc = cancel",
                      (20, 415), (200, 200, 200), 0.55, 1)

        if status_frames_left > 0 and status_message:
            draw_text(display, status_message, (20, 450), status_color, 0.7, 2)
            status_frames_left -= 1

        draw_text(display, "Press Q to quit", (20, 480), (200, 200, 200), 0.6, 1)

        cv2.imshow("Face Recognition + Anti-Spoofing", display)

        key = cv2.waitKey(1) & 0xFF

        if register_mode:
            if key == 27:  # ESC
                register_mode = False
                typed_name = ""
                status_message = "Registration cancelled"
                status_color = (0, 255, 255)
                status_frames_left = 60

            elif key in (13, 10):  # Enter
                if typed_name.strip() == "":
                    status_message = "Registration failed: empty name"
                    status_color = (0, 0, 255)
                    status_frames_left = 90
                elif not (CONFIG["allow_register"] and current_is_real and displayed_name == "Unknown" and current_face_crop is not None):
                    status_message = "Registration failed: no valid Unknown real face"
                    status_color = (0, 0, 255)
                    status_frames_left = 90
                else:
                    try:
                        new_identity, saved_dir = register_new_identity(
                            face_bgr=current_face_crop,
                            model=recognition_model,
                            transform=recognition_transform,
                            device=device,
                            gallery=gallery,
                            register_dir=CONFIG["register_dir"],
                            custom_name=typed_name
                        )

                        displayed_name = new_identity
                        displayed_similarity = 1.0
                        displayed_second_similarity = 0.0
                        current_candidate_name = new_identity
                        current_candidate_count = CONFIG["known_frames_required"]
                        unknown_streak = 0

                        status_message = f"Registered new identity: {new_identity}"
                        status_color = (0, 255, 0)
                        status_frames_left = 90

                        print(f"[OK] Registered new identity: {new_identity}")
                        print(f"     saved to: {saved_dir}")

                    except Exception as e:
                        status_message = "Registration failed"
                        status_color = (0, 0, 255)
                        status_frames_left = 90
                        print(f"[ERROR] Registration failed: {e}")

                register_mode = False
                typed_name = ""

            elif key == 8:  # Backspace
                typed_name = typed_name[:-1]

            elif 32 <= key <= 126:  # printable ASCII
                if len(typed_name) < 30:
                    typed_name += chr(key)

            continue

        if key == ord("q"):
            break

        elif key == ord("r"):
            if CONFIG["allow_register"] and current_is_real and displayed_name == "Unknown" and current_face_crop is not None:
                register_mode = True
                typed_name = ""
                status_message = "Type name and press Enter"
                status_color = (0, 255, 255)
                status_frames_left = 90
            else:
                status_message = "Registration only works for REAL + Unknown face"
                status_color = (0, 0, 255)
                status_frames_left = 90

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()