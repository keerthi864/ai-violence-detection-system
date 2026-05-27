import cv2
from detector import detect_violence
from datetime import datetime
from alert_system import send_alert
import os

class VideoCamera:
    def __init__(self):
        self.video = cv2.VideoCapture(0)

        self.video.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.video.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        self.alert_sent = False
        self.screenshot_dir = "screenshots"

        if not os.path.exists(self.screenshot_dir):
            os.makedirs(self.screenshot_dir)

    def __del__(self):
        self.video.release()

    def get_frame(self):
        success, frame = self.video.read()

        if not success or frame is None:
            return b''

        # Flip frame
        frame = cv2.flip(frame, 1)

        # Resize for AI model
        resized_frame = cv2.resize(frame, (224, 224))

        # Detect violence
        # Detect violence
        label, confidence = detect_violence(resized_frame)

        # Display label
        color = (0, 0, 255) if label == "Violence" else (0, 255, 0)

        cv2.putText(
            frame,
            f"{label} ({confidence:.2f})",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            color,
            2
        )

        # Alert logic
        if label == "Violence":
            if not self.alert_sent:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filepath = os.path.join(self.screenshot_dir, f"{timestamp}.jpg")

                cv2.imwrite(filepath, frame)

                # send_alert()   # Optional

                self.alert_sent = True
        else:
            self.alert_sent = False

        # Encode frame
        ret, jpeg = cv2.imencode('.jpg', frame)

        return jpeg.tobytes()