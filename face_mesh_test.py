import cv2
import mediapipe as mp
import math
import pygame

# Initialize alarm
pygame.mixer.init()

alarm_playing = False

mp_face_mesh = mp.solutions.face_mesh

face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

cap = cv2.VideoCapture(0)

LEFT_EYE_LEFT = 33
LEFT_EYE_RIGHT = 133
LEFT_EYE_TOP = 159
LEFT_EYE_BOTTOM = 145

closed_frames = 0
THRESHOLD = 0.20

while True:

    success, frame = cap.read()

    if not success:
        break

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = face_mesh.process(rgb_frame)

    if results.multi_face_landmarks:

        h, w, _ = frame.shape

        for face_landmarks in results.multi_face_landmarks:

            left_point = face_landmarks.landmark[LEFT_EYE_LEFT]
            right_point = face_landmarks.landmark[LEFT_EYE_RIGHT]
            top_point = face_landmarks.landmark[LEFT_EYE_TOP]
            bottom_point = face_landmarks.landmark[LEFT_EYE_BOTTOM]

            lx = int(left_point.x * w)
            ly = int(left_point.y * h)

            rx = int(right_point.x * w)
            ry = int(right_point.y * h)

            tx = int(top_point.x * w)
            ty = int(top_point.y * h)

            bx = int(bottom_point.x * w)
            by = int(bottom_point.y * h)

            horizontal = math.hypot(rx - lx, ry - ly)
            vertical = math.hypot(tx - bx, ty - by)

            ratio = vertical / horizontal

            cv2.putText(
                frame,
                f"Ratio: {ratio:.4f}",
                (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

            if ratio < THRESHOLD:
                closed_frames += 1
            else:
                closed_frames = 0

                if alarm_playing:
                    pygame.mixer.music.stop()
                    alarm_playing = False

            if closed_frames > 30:

                cv2.putText(
                    frame,
                    "SLEEP DETECTED!",
                    (20, 100),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    3
                )

                if not alarm_playing:
                    pygame.mixer.music.load("alarm.mp3")
                    pygame.mixer.music.play(-1)
                    alarm_playing = True

            else:

                cv2.putText(
                    frame,
                    "AWAKE",
                    (20, 100),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    3
                )

    cv2.imshow("Sleep Alarm Detector", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

pygame.mixer.music.stop()
cap.release()
cv2.destroyAllWindows()