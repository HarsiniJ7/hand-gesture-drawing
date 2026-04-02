import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import urllib.request
import os

MODEL_PATH = "hand_landmarker.task"
if not os.path.exists(MODEL_PATH):
    print("Downloading hand landmarker model...")
    url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
    urllib.request.urlretrieve(url, MODEL_PATH)
    print("Download complete.")

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

canvas = None
prev_x, prev_y = 0, 0
thickness = 5

color_list = [
    ((0, 0, 255), "Red"),
    ((0, 255, 0), "Green"),
    ((255, 0, 0), "Blue"),
    ((255, 0, 255), "Purple"),
    ((0, 255, 255), "Yellow"),
    ((255, 255, 255), "White"),
]
color_idx = 0
color = color_list[0][0]

# Track palm x positions over frames for swipe detection
palm_x_history = []
thumbs_up_cooldown = 0
erase_cooldown = 0

latest_result = None

def result_callback(result, output_image, timestamp_ms):
    global latest_result
    latest_result = result

options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=vision.RunningMode.LIVE_STREAM,
    num_hands=1,
    min_hand_detection_confidence=0.7,
    min_tracking_confidence=0.5,
    result_callback=result_callback,
)

def fingers_up(lm):
    fingers = []
    # Thumb: compare tip x vs ip x (works for right hand in mirrored view)
    fingers.append(1 if lm[4].x < lm[3].x else 0)
    # Index, Middle, Ring, Pinky
    for tip in [8, 12, 16, 20]:
        fingers.append(1 if lm[tip].y < lm[tip - 2].y else 0)
    return fingers

def is_thumbs_up(lm, fingers):
    # Thumb up, all other fingers down
    return fingers[0] == 1 and sum(fingers[1:]) == 0

def is_open_palm(fingers):
    # All 5 fingers up
    return sum(fingers) >= 4

def is_index_only(fingers):
    # Only index finger up
    return fingers[1] == 1 and fingers[0] == 0 and sum(fingers[2:]) == 0

def draw_hand_landmarks(frame, lm, w, h):
    connections = [
        (0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),
        (5,9),(9,10),(10,11),(11,12),(9,13),(13,14),(14,15),
        (15,16),(13,17),(17,18),(18,19),(19,20),(0,17)
    ]
    pts = [(int(l.x * w), int(l.y * h)) for l in lm]
    for a, b in connections:
        cv2.line(frame, pts[a], pts[b], (0, 255, 0), 2)
    for p in pts:
        cv2.circle(frame, p, 4, (255, 0, 0), -1)

timestamp = 0
gesture_text = ""

with vision.HandLandmarker.create_from_options(options) as landmarker:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape

        if canvas is None:
            canvas = np.zeros_like(frame)

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        timestamp += 1
        landmarker.detect_async(mp_image, timestamp)

        if thumbs_up_cooldown > 0:
            thumbs_up_cooldown -= 1
        if erase_cooldown > 0:
            erase_cooldown -= 1

        if latest_result and latest_result.hand_landmarks:
            lm = latest_result.hand_landmarks[0]
            draw_hand_landmarks(frame, lm, w, h)

            fingers = fingers_up(lm)
            ix = int(lm[8].x * w)
            iy = int(lm[8].y * h)
            palm_x = int(lm[0].x * w)

            # INDEX FINGER ONLY → Draw
            if is_index_only(fingers):
                gesture_text = f"DRAWING ({color_list[color_idx][1]})"
                if prev_x == 0 and prev_y == 0:
                    prev_x, prev_y = ix, iy
                cv2.line(canvas, (prev_x, prev_y), (ix, iy), color, thickness)
                prev_x, prev_y = ix, iy
                cv2.circle(frame, (ix, iy), 10, color, -1)
                palm_x_history.clear()

            # THUMBS UP → Cycle color
            elif is_thumbs_up(lm, fingers) and thumbs_up_cooldown == 0:
                color_idx = (color_idx + 1) % len(color_list)
                color = color_list[color_idx][0]
                gesture_text = f"COLOR: {color_list[color_idx][1]}"
                thumbs_up_cooldown = 30  # ~1 sec cooldown to avoid rapid switching
                prev_x, prev_y = 0, 0
                palm_x_history.clear()

            # OPEN PALM → Detect swipe to erase
            elif is_open_palm(fingers):
                gesture_text = "OPEN PALM - Swipe to ERASE"
                palm_x_history.append(palm_x)
                if len(palm_x_history) > 15:
                    palm_x_history.pop(0)
                if len(palm_x_history) >= 5 and erase_cooldown == 0:
                    total_dx = abs(palm_x_history[-1] - palm_x_history[0])
                    if total_dx > 40:
                        canvas = np.zeros_like(frame)
                        gesture_text = "ERASED!"
                        palm_x_history.clear()
                        erase_cooldown = 30
                prev_x, prev_y = 0, 0

            else:
                gesture_text = ""
                prev_x, prev_y = 0, 0
                palm_x_history.clear()
        else:
            prev_x, prev_y = 0, 0
            palm_x_history.clear()

        # Merge canvas onto frame
        gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)
        mask_inv = cv2.bitwise_not(mask)
        frame = cv2.bitwise_and(frame, frame, mask=mask_inv)
        frame = cv2.bitwise_or(frame, canvas)

        # Show current color swatch
        cv2.rectangle(frame, (w - 120, 10), (w - 10, 50), color, -1)
        cv2.putText(frame, color_list[color_idx][1], (w - 115, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

        # Show gesture status
        if gesture_text:
            cv2.putText(frame, gesture_text, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

        cv2.putText(frame, "Index: DRAW | Thumbs up: COLOR | Open palm swipe: ERASE | q: QUIT",
                    (10, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

        cv2.imshow("Hand Drawing", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
