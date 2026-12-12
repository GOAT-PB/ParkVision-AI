import cv2
import numpy as np

from util import get_parking_spots_bboxes, empty_or_not

mask_path = "mask_1920_1080.png"

video_path = r"C:\Users\Praveen Balaji\Downloads\Sample video model.mp4"

mask = cv2.imread(mask_path, 0)

if mask is None:
    raise FileNotFoundError("Mask image not found!")

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    raise RuntimeError("Video not found or cannot open!")

ret, frame = cap.read()

if not ret:
    raise RuntimeError("Cannot read video frame!")

height, width = frame.shape[:2]

print("Video resolution:", width, height)
print("Original mask resolution:", mask.shape)

# Match mask resolution with video
mask = cv2.resize(
    mask,
    (width, height),
    interpolation=cv2.INTER_NEAREST
)

# Convert mask into binary image
_, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)

connected_components = cv2.connectedComponentsWithStats(
    mask,
    connectivity=4,
    ltype=cv2.CV_32S
)

spots = get_parking_spots_bboxes(connected_components)

print("Total parking slots:", len(spots))

spots_status = [None] * len(spots)

frame_nmr = 0
step = 30

cv2.namedWindow("Parking Space Detection", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Parking Space Detection", 1280, 720)

while ret:

    # Predict parking status every 30 frames
    if frame_nmr % step == 0:

        for i, spot in enumerate(spots):

            x, y, w, h = spot

            spot_crop = frame[y:y+h, x:x+w]

            if spot_crop.size == 0:
                continue

            spots_status[i] = bool(empty_or_not(spot_crop))

    # Draw parking rectangles
    for i, spot in enumerate(spots):

        x, y, w, h = spot

        if spots_status[i] is True:
            color = (0, 255, 0)

        elif spots_status[i] is False:
            color = (0, 0, 255)

        else:
            color = (0, 255, 255)

        cv2.rectangle(
            frame,
            (x, y),
            (x+w, y+h),
            color,
            2
        )

    empty = sum(s is True for s in spots_status)
    occupied = sum(s is False for s in spots_status)
    total = len(spots)

    # Display dashboard
    cv2.rectangle(frame, (20, 20), (430, 160), (0, 0, 0), -1)

    cv2.putText(
        frame, f"Total Slots: {total}",
        (40, 55),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9, (255, 255, 255), 2
    )

    cv2.putText(
        frame, f"Available: {empty}",
        (40, 95),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9, (0, 255, 0), 2
    )

    cv2.putText(
        frame, f"Occupied: {occupied}",
        (40, 135),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9, (0, 0, 255), 2
    )

    cv2.imshow("Parking Space Detection", frame)

    if cv2.waitKey(25) & 0xFF == ord("q"):
        break

    frame_nmr += 1
    ret, frame = cap.read()

cap.release()
cv2.destroyAllWindows()