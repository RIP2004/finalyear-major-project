import cv2
import numpy as np
from ultralytics import YOLO

# Load YOLO model (you can use yolov8m.pt for more accuracy)
model = YOLO("yolov8n.pt")

# Start webcam
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("❌ Error: Cannot open webcam")
    exit()

def detect_leash_between(person_box, dog_box, frame):
    """Detects a possible leash (line/strap) between person and dog using edges & lines."""
    x1p, y1p, x2p, y2p = person_box
    x1d, y1d, x2d, y2d = dog_box

    # Get area between person and dog
    x_min, x_max = min(x1p, x1d), max(x2p, x2d)
    y_min, y_max = min(y1p, y1d), max(y2p, y2d)
    leash_area = frame[y_min:y_max, x_min:x_max]

    if leash_area.size == 0:
        return False

    # Detect lines using Canny + Hough
    gray = cv2.cvtColor(leash_area, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 80, 200)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=20,
                            minLineLength=30, maxLineGap=10)
    return lines is not None and len(lines) > 0


while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Run YOLO detection
    results = model(frame, verbose=False)
    persons, dogs = [], []

    # Classify detections
    for result in results:
        for box in result.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            if conf < 0.5:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            if cls_id == 0:  # person
                persons.append((x1, y1, x2, y2))
            elif cls_id == 16:  # dog
                dogs.append((x1, y1, x2, y2))

    pet_count, stray_count = 0, 0

    # Analyze dogs
    for dog_box in dogs:
        is_pet = False
        for person_box in persons:
            # Check leash detection first
            if detect_leash_between(person_box, dog_box, frame):
                is_pet = True
                break

            # Fallback: check proximity (if leash not detected)
            x1d, y1d, x2d, y2d = dog_box
            x1p, y1p, x2p, y2p = person_box
            dog_center = ((x1d + x2d) // 2, (y1d + y2d) // 2)
            person_center = ((x1p + x2p) // 2, (y1p + y2p) // 2)
            distance = np.linalg.norm(np.array(dog_center) - np.array(person_center))

            if distance < 150:  # within "leash-like" distance
                is_pet = True
                break

        # Draw results
        x1, y1, x2, y2 = dog_box
        if is_pet:
            pet_count += 1
            color = (0, 255, 0)
            label = "PET DOG 🐕‍🦺"
        else:
            stray_count += 1
            color = (0, 0, 255)
            label = "STRAY DOG 🐕"

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, label, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    # Display count info
    cv2.putText(frame, f"Pet Dogs: {pet_count}", (10, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.putText(frame, f"Stray Dogs: {stray_count}", (10, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

    cv2.imshow("🐾 Pet vs Stray Dog Detector", frame)

    # Quit when pressing 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
