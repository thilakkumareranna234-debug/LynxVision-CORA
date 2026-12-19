import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO

SOURCE = "input/rear_camera/IMG_7642.mp4"
OUTPUT = "output/IMG_7642_REVIEW_V4.mp4"

W, H = 960, 540
GREEN = (75, 230, 80)
YELLOW = (0, 225, 255)
RED = (55, 65, 245)
BLUE = (255, 155, 60)
WHITE = (245, 245, 245)

def txt(img, msg, x, y, size=0.6,
        color=WHITE, thick=2):
    cv2.putText(
        img, msg, (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        size, color, thick, cv2.LINE_AA
    )

def cubic(p0, p1, p2, p3):
    t = np.linspace(0, 1, 101)[:, None]
    pts = (
        (1-t)**3 * np.array(p0)
        + 3*(1-t)**2*t*np.array(p1)
        + 3*(1-t)*t*t*np.array(p2)
        + t**3*np.array(p3)
    )
    return np.rint(pts).astype(np.int32)

def build_guides():
    # Ground-area placement for IMG_7642.
    # Visual alignment only; not metric calibration.
    left = cubic(
        (90, 515),
        (116, 455),
        (240, 407),
        (350, 390)
    )

    right = left.copy()
    right[:, 0] = W - 1 - right[:, 0]

    return left, right

def arc_between(left, right, i, sag):
    a = left[i].astype(float)
    b = right[i].astype(float)
    t = np.linspace(0, 1, 61)
    x = a[0] * (1-t) + b[0] * t
    y = a[1] * (1-t) + b[1] * t
    y += sag * 4*t*(1-t)
    return np.rint(
        np.column_stack((x, y))
    ).astype(np.int32)

def draw_guides(frame, detected_boxes, bend=0.0):
    left, right = build_guides()

    # Bend the far end while keeping
    # the near end anchored.
    t = np.linspace(0, 1, len(left))
    shift = np.rint(bend * t**2).astype(np.int32)

    left[:, 0] += shift
    right[:, 0] += shift

    layer = np.zeros_like(frame)
    mask = np.zeros((H, W), dtype=np.uint8)

    def stroke(points, color, width=4):
        cv2.polylines(
            layer, [points], False,
            color, width, cv2.LINE_AA
        )
        cv2.polylines(
            mask, [points], False,
            255, width, cv2.LINE_AA
        )

    # Curved side guides: near RED,
    # middle YELLOW, far GREEN.
    for start, end, color in [
        (0, 26, RED),
        (25, 71, YELLOW),
        (70, 101, GREEN)
    ]:
        stroke(left[start:end], color)
        stroke(right[start:end], color)

    # Curved crossbars like an OEM camera.
    stroke(arc_between(left, right, 9, 15), RED, 4)
    stroke(arc_between(left, right, 52, 9), YELLOW, 4)
    stroke(arc_between(left, right, 95, 5), GREEN, 3)

    # Hide guides where YOLO sees
    # a vehicle or pedestrian.
    for x1, y1, x2, y2, name, conf in detected_boxes:
        cv2.rectangle(
            mask,
            (max(0, x1-6), max(0, y1-6)),
            (min(W-1, x2+6), min(H-1, y2+6)),
            0, -1
        )

    alpha = (
        mask.astype(np.float32) / 255.0
    )[:, :, None] * 0.95

    frame = (
        frame.astype(np.float32)*(1-alpha)
        + layer.astype(np.float32)*alpha
    )

    return np.clip(frame, 0, 255).astype(np.uint8)

def main():
    Path("output").mkdir(exist_ok=True)

    model = YOLO("yolo26n.pt")
    cap = cv2.VideoCapture(SOURCE)

    if not cap.isOpened():
        raise RuntimeError("Cannot open IMG_7642")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30

    writer = cv2.VideoWriter(
        OUTPUT,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps, (1280, 720)
    )

    if not writer.isOpened():
        raise RuntimeError("Cannot create output")

    allowed = {
        "person", "car", "truck",
        "bus", "motorcycle", "bicycle"
    }

    detections = []
    frame_id = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            camera = cv2.resize(
                frame, (W, H),
                interpolation=cv2.INTER_AREA
            )

            if frame_id % 3 == 0:
                result = model.predict(
                    camera,
                    imgsz=640,
                    conf=0.30,
                    device="cpu",
                    verbose=False
                )[0]

                detections = []

                for box in result.boxes:
                    name = result.names[
                        int(box.cls.item())
                    ]

                    if name not in allowed:
                        continue

                    xyxy = list(map(
                        int, box.xyxy[0].tolist()
                    ))

                    conf = float(box.conf.item())

                    detections.append(
                        (*xyxy, name, conf)
                    )

            # Lines rendered behind detected objects.
            camera = draw_guides(
                camera, detections
            )

            for x1, y1, x2, y2, name, conf in detections:
                color = YELLOW if name == "person" else BLUE

                cv2.rectangle(
                    camera, (x1, y1), (x2, y2),
                    color, 2
                )

                txt(
                    camera,
                    f"{name.upper()} {conf:.2f}",
                    x1, max(24, y1-8),
                    0.50, color
                )

            dash = np.full(
                (720, 1280, 3),
                (28, 25, 22),
                dtype=np.uint8
            )

            dash[85:625, 20:980] = camera

            cv2.rectangle(
                dash, (0, 0), (1279, 70),
                (17, 19, 22), -1
            )

            txt(
                dash,
                "THILAK | INTELLIGENT REVERSE ASSIST",
                25, 44, 0.76
            )

            cv2.rectangle(
                dash, (995, 85), (1265, 625),
                (42, 36, 31), -1
            )

            txt(dash, "REAR CAMERA", 1018, 132, 0.60)
            txt(dash, "ACTIVE", 1018, 174, 0.85, GREEN)

            txt(dash, "AI DETECTIONS", 1018, 252, 0.57)
            txt(
                dash, str(len(detections)),
                1018, 292, 0.9, BLUE
            )

            txt(dash, "REAR DISTANCE", 1018, 370, 0.57)
            txt(dash, "N/A", 1018, 413, 0.95, YELLOW)
            txt(
                dash, "Calibration required",
                1018, 444, 0.43, YELLOW, 1
            )

            txt(dash, "PARKING PATH", 1018, 521, 0.57)
            txt(
                dash, "VISUAL PREVIEW",
                1018, 562, 0.57, BLUE
            )

            cv2.rectangle(
                dash, (0, 650), (1279, 719),
                (17, 19, 22), -1
            )

            txt(
                dash,
                "CHECK SURROUNDINGS | UNCALIBRATED DEMO",
                25, 693, 0.62
            )

            writer.write(dash)
            frame_id += 1

            if frame_id % 150 == 0:
                print("Processed:", frame_id)

    finally:
        cap.release()
        writer.release()

    print("TOTAL FRAMES:", frame_id)
    print("OUTPUT:", OUTPUT)

if __name__ == "__main__":
    main()

