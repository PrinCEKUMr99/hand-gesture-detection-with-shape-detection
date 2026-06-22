import cv2
import mediapipe as mp
import numpy as np

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# ==========================================
# LOAD MEDIAPIPE MODEL
# ==========================================

base_options = python.BaseOptions(
    model_asset_path='hand_landmarker.task'
)

options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1
)

detector = vision.HandLandmarker.create_from_options(options)

# ==========================================
# WEBCAM
# ==========================================

cap = cv2.VideoCapture(0)

# ==========================================
# CANVAS
# ==========================================

canvas = np.zeros((480, 640, 3), dtype=np.uint8)

prev_x, prev_y = 0, 0

draw_color = (0, 255, 0)

# Store drawing points
points = []

# ==========================================
# MAIN LOOP
# ==========================================

while True:

    success, frame = cap.read()

    if not success:
        break

    # Flip frame
    frame = cv2.flip(frame, 1)

    # Resize
    frame = cv2.resize(frame, (640, 480))

    # ==========================================
    # TOOLBAR
    # ==========================================

    # RED
    cv2.rectangle(frame, (0, 0), (160, 60), (0, 0, 255), -1)

    # GREEN
    cv2.rectangle(frame, (160, 0), (320, 60), (0, 255, 0), -1)

    # BLUE
    cv2.rectangle(frame, (320, 0), (480, 60), (255, 0, 0), -1)

    # ERASER
    cv2.rectangle(frame, (480, 0), (640, 60), (0, 0, 0), -1)

    # Text
    cv2.putText(frame, "RED", (40, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (255, 255, 255),
                2)

    cv2.putText(frame, "GREEN", (180, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (255, 255, 255),
                2)

    cv2.putText(frame, "BLUE", (360, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (255, 255, 255),
                2)

    cv2.putText(frame, "ERASER", (500, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (255, 255, 255),
                2)

    # ==========================================
    # CONVERT FRAME
    # ==========================================

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_frame
    )

    # ==========================================
    # DETECT HANDS
    # ==========================================

    detection_result = detector.detect(mp_image)

    # ==========================================
    # PROCESS HAND LANDMARKS
    # ==========================================

    if detection_result.hand_landmarks:

        for hand_landmarks in detection_result.hand_landmarks:

            h, w, _ = frame.shape

            # Landmarks
            index_tip = hand_landmarks[8]
            middle_tip = hand_landmarks[12]

            index_pip = hand_landmarks[6]
            middle_pip = hand_landmarks[10]

            # Coordinates
            ix = int(index_tip.x * w)
            iy = int(index_tip.y * h)

            mx = int(middle_tip.x * w)
            my = int(middle_tip.y * h)

            # Draw fingertips
            cv2.circle(frame, (ix, iy), 10, (255, 0, 255), -1)
            cv2.circle(frame, (mx, my), 10, (0, 255, 255), -1)

            # ==========================================
            # FINGER STATES
            # ==========================================

            index_up = index_tip.y < index_pip.y
            middle_up = middle_tip.y < middle_pip.y

            # ==========================================
            # SELECTION MODE
            # ==========================================

            if index_up and middle_up:

                cv2.putText(frame,
                            "SELECTION MODE",
                            (10, 100),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1,
                            (255, 0, 0),
                            3)

                prev_x, prev_y = 0, 0

                # ==========================================
                # SHAPE DETECTION
                # ==========================================

                if len(points) > 20:

                    pts = np.array(points, dtype=np.int32)

                    contour = pts.reshape((-1, 1, 2))

                    perimeter = cv2.arcLength(contour, True)

                    approx = cv2.approxPolyDP(
                        contour,
                        0.02 * perimeter,
                        True
                    )

                    corners = len(approx)

                    # ==========================================
                    # TRIANGLE
                    # ==========================================

                    if corners == 3:

                        shape = "Triangle"

                        cv2.drawContours(
                            canvas,
                            [approx],
                            0,
                            (0, 255, 255),
                            5
                        )

                    # ==========================================
                    # RECTANGLE
                    # ==========================================

                    elif corners == 4:

                        shape = "Rectangle"

                        x, y, w_box, h_box = cv2.boundingRect(approx)

                        cv2.rectangle(
                            canvas,
                            (x, y),
                            (x + w_box, y + h_box),
                            (255, 255, 0),
                            5
                        )

                    # ==========================================
                    # CIRCLE
                    # ==========================================

                    elif corners > 6:

                        shape = "Circle"

                        (x, y), radius = cv2.minEnclosingCircle(contour)

                        center = (int(x), int(y))

                        radius = int(radius)

                        cv2.circle(
                            canvas,
                            center,
                            radius,
                            (255, 0, 255),
                            5
                        )

                    else:

                        shape = "Unknown"

                    # Show shape name
                    cv2.putText(frame,
                                shape,
                                (10, 150),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                1,
                                (0, 255, 255),
                                3)

                # Clear points
                points = []

                # ==========================================
                # COLOR SELECTION
                # ==========================================

                if iy < 60:

                    # RED
                    if 0 < ix < 160:
                        draw_color = (0, 0, 255)

                    # GREEN
                    elif 160 < ix < 320:
                        draw_color = (0, 255, 0)

                    # BLUE
                    elif 320 < ix < 480:
                        draw_color = (255, 0, 0)

                    # ERASER
                    elif 480 < ix < 640:
                        draw_color = (0, 0, 0)

            # ==========================================
            # DRAW MODE
            # ==========================================

            elif index_up and not middle_up:

                cv2.putText(frame,
                            "DRAW MODE",
                            (10, 100),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1,
                            (0, 255, 0),
                            3)

                # Store points
                points.append((ix, iy))

                # Initialize previous points
                if prev_x == 0 and prev_y == 0:
                    prev_x, prev_y = ix, iy

                # Eraser thickness
                thickness = 20 if draw_color == (0, 0, 0) else 5

                # Draw line
                cv2.line(canvas,
                         (prev_x, prev_y),
                         (ix, iy),
                         draw_color,
                         thickness)

                prev_x, prev_y = ix, iy

            # ==========================================
            # RESET
            # ==========================================

            else:
                prev_x, prev_y = 0, 0

    # ==========================================
    # MERGE CANVAS
    # ==========================================

    frame = cv2.add(frame, canvas)

    # ==========================================
    # SHOW WINDOW
    # ==========================================

    cv2.imshow("AI Virtual Geometric Painter", frame)

    # ==========================================
    # KEYBOARD CONTROLS
    # ==========================================

    key = cv2.waitKey(1)

    # CLEAR SCREEN
    if key == ord('c'):
        canvas = np.zeros((480, 640, 3), dtype=np.uint8)

    # SAVE IMAGE
    if key == ord('s'):
        cv2.imwrite("drawing.png", canvas)
        print("Drawing Saved")

    # QUIT
    if key == ord('q'):
        break

# ==========================================
# RELEASE
# ==========================================

cap.release()
cv2.destroyAllWindows()