import cv2
from deepface import DeepFace


class EmotionDetector:
    def __init__(self):
        self.last_label = "Unknown"
        self.last_conf = 0.0

    def predict(self, face_bgr):
        """
        Input:
            face_bgr: cropped face in BGR format (OpenCV image)

        Returns:
            label (str), confidence (float)
        """
        if face_bgr is None or face_bgr.size == 0:
            return "Unknown", 0.0

        try:
            result = DeepFace.analyze(
                img_path=face_bgr,
                actions=["emotion"],
                enforce_detection=False,
                detector_backend="opencv",
                silent=True
            )

            # DeepFace may return a dict or a list
            if isinstance(result, list):
                result = result[0]

            label = result.get("dominant_emotion", "Unknown")
            emotions = result.get("emotion", {})
            conf = float(emotions.get(label, 0.0)) / 100.0

            self.last_label = label.capitalize()
            self.last_conf = conf
            return self.last_label, self.last_conf

        except Exception:
            return self.last_label, self.last_conf