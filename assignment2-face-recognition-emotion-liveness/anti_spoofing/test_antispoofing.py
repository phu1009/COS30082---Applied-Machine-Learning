import cv2
import sys
sys.path.append('.')

from anti_spoofing.detector import LivenessDetector


detector = LivenessDetector("models/anti_spoof_best.pth")

# OpenCV face detector
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

cap = cv2.VideoCapture(0)

print("Anti-spoofing test started.")
print("- Point camera at your REAL face")
print("- Then try showing a PHOTO on phone/printed")
print("Press Q to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(100, 100)
    )

    if len(faces) == 0:
        cv2.putText(frame, "No face detected", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
    else:
        # biggest face (most likely the main subject)
        x, y, w, h = max(faces, key=lambda b: b[2] * b[3])

        # add padding around face for better analysis 
        pad = int(0.15 * max(w, h))
        x1 = max(0, x - pad)
        y1 = max(0, y - pad)
        x2 = min(frame.shape[1], x + w + pad)
        y2 = min(frame.shape[0], y + h + pad)

        bbox = (x1, y1, x2 - x1, y2 - y1)

        is_real, conf, details, label, color = detector.predict_frame(
            frame, face_bbox=bbox
        )

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        cv2.putText(frame, label, (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
        cv2.putText(frame, f"Texture: {details.get('texture', 0):.2f}",
                    (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1)
        cv2.putText(frame, f"Reflect: {details.get('reflection', 0):.2f}",
                    (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1)

        deep_score = details.get('deep', -1)
        deep_text = "N/A" if deep_score < 0 else f"{deep_score:.2f}"
        cv2.putText(frame, f"Deep:    {deep_text}",
                    (20, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1)

        cv2.putText(frame, f"Final:   {details.get('final', 0):.2f}",
                    (20, 170), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1)

    cv2.imshow("Liveness Detection Test", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()