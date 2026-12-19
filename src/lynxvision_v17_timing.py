from lynxvision_openvino_segformer import OpenVINOSegFormer
from lynxvision_openvino_depth import OpenVINODepth
from collections import deque
import torch
from transformers import (
    AutoImageProcessor,
    SegformerForSemanticSegmentation
)
import csv
from time import perf_counter
import cv2
import numpy as np
from pathlib import Path
from PIL import Image
from ultralytics import YOLO
from transformers import pipeline

# Reuse our existing V4 parking guidelines
from review_guides_dynamic import (
    build_guides,
    arc_between,
    txt,
    RED,
    GREEN,
    YELLOW as GUIDE_YELLOW
)

import sys
SOURCE = sys.argv[1]
OUTPUT = f"CORA_Research/timing_output/{Path(SOURCE).stem}_LYNXVISION_V17.mp4"

if "--fixed" in sys.argv:
    OUTPUT = OUTPUT.replace(".mp4", "_FIXED.mp4")

DEPTH_SCALE = 0.47253385186195374
CAUTION_DISTANCE = 3.0
BRAKE_DISTANCE = 1.5

W, H = 960, 540

BLUE = (255, 150, 45)
YELLOW = (0, 220, 255)
MAROON = (55, 20, 145)
WHITE = (245, 245, 245)

# CPU thread optimization
cv2.setNumThreads(1)
torch.set_num_threads(4)

print("OpenCV threads:", cv2.getNumThreads())
print("PyTorch threads:", torch.get_num_threads())

print("Loading YOLO26...")
yolo = YOLO("yolo26n.pt")

print("Loading Metric Depth AI...")
depth_model = OpenVINODepth()

print("Loading SegFormer B0...")

SEG_MODEL = "nvidia/segformer-b0-finetuned-ade-512-512"

seg_processor = AutoImageProcessor.from_pretrained(
    SEG_MODEL
)

seg_model = OpenVINOSegFormer().to("cpu").eval()

print("SegFormer loaded successfully.")

cap = cv2.VideoCapture(SOURCE)

if not cap.isOpened():
    raise RuntimeError("Cannot open IMG_7642.mp4")

fps = cap.get(cv2.CAP_PROP_FPS) or 30

Path("CORA_Research/timing_output").mkdir(exist_ok=True)

writer = cv2.VideoWriter(
    OUTPUT,
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps, (1280, 720)
)

if not writer.isOpened():
    cap.release()
    raise RuntimeError("Cannot create output MP4")


motion_history = deque(maxlen=max(5, int(fps * 0.35)))
motion_direction = 0
direction_frames = 0

def estimate_bend(frame, previous_gray, bend, detections):
    global motion_direction, direction_frames

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    if previous_gray is None or "--fixed" in sys.argv:
        return 0.0, gray

    h, w = gray.shape

    mask = np.zeros_like(gray)
    mask[int(h * 0.10):int(h * 0.68), :] = 255

    for x1, y1, x2, y2, name, conf in detections:
        cv2.rectangle(
            mask,
            (max(0, x1-20), max(0, y1-20)),
            (min(w-1, x2+20), min(h-1, y2+20)),
            0, -1
        )

    points = cv2.goodFeaturesToTrack(
        previous_gray,
        maxCorners=350,
        qualityLevel=0.01,
        minDistance=10,
        mask=mask
    )

    requested = 0.0

    if points is not None and len(points) >= 25:

        moved, status, _ = cv2.calcOpticalFlowPyrLK(
            previous_gray, gray, points, None,
            winSize=(21,21), maxLevel=3
        )

        if moved is not None and status is not None:

            valid = status.reshape(-1) == 1
            old = points[valid]
            new = moved[valid]

            if len(old) >= 25:

                back, back_status, _ = cv2.calcOpticalFlowPyrLK(
                    gray, previous_gray, new, None,
                    winSize=(21,21), maxLevel=3
                )

                if back is not None and back_status is not None:

                    error = np.linalg.norm(
                        old.reshape(-1,2) - back.reshape(-1,2),
                        axis=1
                    )

                    good = (
                        (back_status.reshape(-1) == 1)
                        & (error < 1.0)
                        & np.isfinite(error)
                    )

                    old = old.reshape(-1,2)[good]
                    new = new.reshape(-1,2)[good]

                    if len(old) >= 25:

                        matrix, inliers = cv2.estimateAffinePartial2D(
                            old, new,
                            method=cv2.RANSAC,
                            ransacReprojThreshold=1.5
                        )

                        if matrix is not None and inliers is not None:

                            selected = old[inliers.ravel() == 1]

                            if (
                                len(selected) >= 25
                                and inliers.mean() >= 0.70
                                and np.ptp(selected[:,0]) > w * 0.30
                            ):

                                center = np.array(
                                    [w/2, h/2, 1.0]
                                )

                                dx = float(
                                    (matrix @ center)[0] - w/2
                                )

                                dx = dx * fps / 30.0

                                if np.isfinite(dx) and abs(dx) > 0.60:
                                    requested = float(
                                        np.clip(-dx * 25, -85, 85)
                                    )

    motion_history.append(requested)
    desired = float(np.median(motion_history))

    direction = int(np.sign(desired))

    if direction == motion_direction:
        direction_frames += 1
    else:
        motion_direction = direction
        direction_frames = 1

    if direction_frames < max(3, int(fps * 0.30)):
        desired = bend

    alpha = 1.0 - np.exp(-1.0 / (fps * 0.65))

    change = np.clip(
        alpha * (desired - bend),
        -24.0 / fps,
        24.0 / fps
    )

    bend = float(np.clip(bend + change, -85, 85))

    return bend, gray


def warning_zone(distance):
    if distance is None:
        return WHITE, "NO ESTIMATE"

    if distance > 3.0:
        return BLUE, "BLUE ZONE"

    if distance > 1.5:
        return YELLOW, "CAUTION (EST)"

    return MAROON, "CLOSE (EST)"

OBSTACLE_CLASSES = {
    "wall", "building", "house", "door",
    "screen door", "fence", "column",
    "pole", "railing", "car", "person",
    "truck", "bus", "van", "bicycle",
    "minibike", "motorcycle", "rock",
    "tree", "plant", "box", "barrel"
}

def get_semantic_map(frame):

    rgb = cv2.cvtColor(
        frame, cv2.COLOR_BGR2RGB
    )

    inputs = seg_processor(
        images=Image.fromarray(rgb),
        return_tensors="pt"
    )

    with torch.inference_mode():

        logits = seg_model(**inputs).logits

        logits = torch.nn.functional.interpolate(
            logits,
            size=(H//2, W//2),
            mode="bilinear",
            align_corners=False
        )

        probability = logits.softmax(dim=1)

        confidence, labels = probability.max(dim=1)

    labels = labels[0].cpu().numpy().astype(np.uint8)
    confidence = confidence[0].cpu().numpy()

    labels = cv2.resize(
        labels, (W,H),
        interpolation=cv2.INTER_NEAREST
    )

    confidence = cv2.resize(
        confidence, (W,H),
        interpolation=cv2.INTER_LINEAR
    )

    return labels, confidence


def get_depth_map(frame):

    rgb = cv2.cvtColor(
        frame, cv2.COLOR_BGR2RGB
    )

    prediction = depth_model(
        Image.fromarray(rgb)
    )

    depth = prediction["predicted_depth"]

    depth = np.squeeze(
        depth.detach().cpu().numpy()
    )

    return cv2.resize(
        depth.astype(np.float32),
        (W,H)
    )


def reversing_region(bend):

    corridor = np.zeros(
        (H,W), dtype=np.uint8
    )

    far_center = W/2 + bend

    points = np.array([
        [int(far_center-W*0.14), int(H*0.42)],
        [int(far_center+W*0.14), int(H*0.42)],
        [int(W*0.88), int(H*0.96)],
        [int(W*0.12), int(H*0.96)]
    ], dtype=np.int32)

    cv2.fillPoly(corridor, [points], 1)

    return corridor, points


def measure_obstacle_depth(frame, bend):

    labels, confidence = get_semantic_map(frame)

    depth = get_depth_map(frame)

    corridor, points = reversing_region(bend)

    valid_depth = (
        np.isfinite(depth) & (depth > 0)
    )

    candidates = []

    for class_id in np.unique(labels):

        name = seg_model.config.id2label[
            int(class_id)
        ].lower().split(",")[0].strip()

        if name not in OBSTACLE_CLASSES:
            continue

        region = (
            (labels == class_id)
            & (confidence >= 0.45)
            & (corridor > 0)
        ).astype(np.uint8)

        count, components, stats, _ = (
            cv2.connectedComponentsWithStats(
                region, connectivity=8
            )
        )

        for index in range(1, count):

            area = stats[index, cv2.CC_STAT_AREA]

            if area < 180:
                continue

            mask = (
                components == index
            ).astype(np.uint8)

            mask = cv2.erode(
                mask,
                np.ones((3,3), np.uint8)
            )

            selected = (
                (mask > 0) & valid_depth
            )

            values = depth[selected]

            if values.size < 100:
                continue

            if values.size < 0.70 * np.count_nonzero(mask):
                continue

            distance = float(
                np.percentile(values, 25)
            )

            candidates.append(
                (distance, name, selected)
            )

    if not candidates:
        return None, "NO CANDIDATE", None, points

    distance, name, mask = min(
        candidates,
        key=lambda item: item[0]
    )

    return distance, name.upper(), mask, points

# Optimized guideline rendering
def draw_guides(frame, detected_boxes, bend=0.0):

    left, right = build_guides()

    t = np.linspace(0, 1, len(left))

    shift = np.rint(
        bend * t**2
    ).astype(np.int32)

    left[:, 0] += shift
    right[:, 0] += shift

    def stroke(points, color, width=4):

        cv2.polylines(
            frame,
            [points],
            False,
            color,
            width,
            cv2.LINE_AA
        )

    for start, end, color in [
        (0, 26, RED),
        (25, 71, GUIDE_YELLOW),
        (70, 101, GREEN)
    ]:

        stroke(left[start:end], color)
        stroke(right[start:end], color)

    stroke(
        arc_between(left, right, 9, 15),
        RED, 4
    )

    stroke(
        arc_between(left, right, 52, 9),
        GUIDE_YELLOW, 4
    )

    stroke(
        arc_between(left, right, 95, 5),
        GREEN, 3
    )

    return frame


profile = {}

def timed(name, function):

    def wrapper(*args, **kwargs):

        start = perf_counter()

        try:
            return function(*args, **kwargs)

        finally:
            elapsed = perf_counter() - start

            profile.setdefault(
                name, []
            ).append(elapsed)

    return wrapper

timed_predict = timed("YOLO26", yolo.predict)

get_semantic_map = timed(
    "SegFormer", get_semantic_map
)

get_depth_map = timed(
    "Depth Anything V2", get_depth_map
)

estimate_bend = timed(
    "Motion estimation", estimate_bend
)

draw_guides = timed(
    "Guideline rendering", draw_guides
)

detections = []
target = None
smoothed_distance = None
measurement_kind = None
probe = None
frame_id = 0

sim_state = "NOT ASSESSED"
close_samples = 0
previous_target_mask = None
previous_target_kind = None

depth_history = deque(maxlen=5)
closing_speed = None
ttc = None
experiment_rows = []
raw_depth = None

previous_gray = None
view_bend = 0.0

cora_timing_rows = []
cora_previous_ready = None

processing_start = perf_counter()

try:
    while True:
        cora_frame_start = perf_counter()
        ok, frame = cap.read()

        if not ok:
            break

        camera = cv2.resize(
            frame, (W, H),
            interpolation=cv2.INTER_AREA
        )

        # YOLO every 3 frames
        if frame_id % 3 == 0:
            result = timed_predict(
                camera,
                imgsz=640,
                conf=0.30,
                device="cpu",
                verbose=False
            )[0]

            detections = []
            cars = []

            for box in result.boxes:
                name = result.names[
                    int(box.cls.item())
                ]

                if name not in {
                    "car", "person", "truck",
                    "bus", "motorcycle", "bicycle"
                }:
                    continue

                x1, y1, x2, y2 = map(
                    int, box.xyxy[0].tolist()
                )

                confidence = float(
                    box.conf.item()
                )

                detections.append(
                    (x1, y1, x2, y2,
                     name, confidence)
                )

                if name == "car":
                    area = (x2-x1)*(y2-y1)
                    cars.append(
                        (area, (x1,y1,x2,y2))
                    )

            # Select the largest car, as in
            # our earlier verified test.
            target = (
                max(cars)[1] if cars else None
            )

            # Depth no longer depends entirely on cars.

        view_bend, previous_gray = estimate_bend(
            camera, previous_gray,
            view_bend, detections
        )

        if frame_id == 0:
            current_kind = "NO CANDIDATE"

        if frame_id % 15 == 0:

            raw_distance, current_kind, selected, region = (
                measure_obstacle_depth(camera, view_bend)
            )

            raw_depth = raw_distance

            smoothed_distance = (
                raw_depth * DEPTH_SCALE
                if raw_depth is not None
                else None
            )

            same_target = False

            if (
                selected is not None
                and previous_target_mask is not None
                and current_kind == previous_target_kind
            ):
                overlap = np.count_nonzero(
                    selected & previous_target_mask
                )

                union = np.count_nonzero(
                    selected | previous_target_mask
                )

                same_target = (
                    union > 0 and overlap / union >= 0.30
                )

            if smoothed_distance is None:

                close_samples = 0
                sim_state = "NOT ASSESSED"

            elif not 1.0 <= smoothed_distance <= 10.0:

                close_samples = 0
                sim_state = "OUT OF RANGE"

            elif smoothed_distance <= BRAKE_DISTANCE:

                close_samples = (
                    close_samples + 1 if same_target else 1
                )

                sim_state = (
                    "SIM BRAKE"
                    if close_samples >= 2
                    else "SIM CAUTION"
                )

            elif smoothed_distance <= CAUTION_DISTANCE:

                close_samples = 0
                sim_state = "SIM CAUTION"

            else:

                close_samples = 0
                sim_state = "MONITORING"

            previous_target_mask = (
                selected.copy()
                if selected is not None
                else None
            )

            previous_target_kind = current_kind

            closing_speed = None
            ttc = None

            valid_depth = (
                smoothed_distance is not None
                and np.isfinite(smoothed_distance)
                and 1.0 <= smoothed_distance <= 10.0
            )

            if not same_target or not valid_depth:
                depth_history.clear()

            if valid_depth:

                depth_history.append(
                    (frame_id/fps, smoothed_distance)
                )

            if len(depth_history) >= 4:

                times = np.array([
                    x[0] for x in depth_history
                ])

                distances = np.array([
                    x[1] for x in depth_history
                ])

                slopes = []

                for i in range(len(times)):
                    for j in range(i+1, len(times)):

                        dt = times[j] - times[i]

                        if dt > 0:

                            slopes.append(
                                (distances[i]-distances[j])/dt
                            )

                if slopes:

                    speed = float(np.median(slopes))

                    consistent = np.mean(
                        np.array(slopes) > 0
                    )

                    if speed > 0.15 and consistent >= 0.70:

                        closing_speed = speed

                        ttc = smoothed_distance / speed

            cora_ready = perf_counter()

            cora_latency = (
                cora_ready - cora_frame_start
            )

            cora_interval = (
                cora_ready - cora_previous_ready
                if cora_previous_ready is not None
                else None
            )

            cora_timing_rows.append([
                frame_id,
                round(frame_id / fps, 6),
                cora_latency,
                cora_ready - processing_start,
                cora_interval
            ])

            cora_previous_ready = cora_ready

            experiment_rows.append([
                round(frame_id/fps, 3),
                current_kind,
                raw_depth,
                smoothed_distance,
                closing_speed,
                ttc,
                sim_state
            ])

            print(
                f"Closing speed: {closing_speed} | "
                f"TTC proxy: {ttc}"
            )

            print(
                f"Time {frame_id/fps:.1f}s | "
                f"Experimental depth: {smoothed_distance} | "
                f"State: {sim_state}"
            )

            if raw_distance is not None:
                print(
                    f"Time {frame_id/fps:.1f}s | "
                    f"{current_kind} | "
                    f"Depth {raw_distance:.2f} m"
                )
            else:
                print(
                    f"Time {frame_id/fps:.1f}s | "
                    "NO RELIABLE CANDIDATE"
                )

            # Save diagnostic images for verification.
            if frame_id % 60 == 0:

                debug_dir = Path(
                    "CORA_Research/timing_output/V9_debug"
                ) / Path(SOURCE).stem

                debug_dir.mkdir(
                    parents=True, exist_ok=True
                )

                debug = camera.copy()

                if selected is not None:
                    debug[selected] = (
                        debug[selected].astype(np.float32)*0.5
                        + np.array([0,200,255])*0.5
                    ).astype(np.uint8)

                cv2.polylines(
                    debug, [region], True,
                    WHITE, 2
                )

                cv2.imwrite(
                    str(debug_dir / f"frame_{frame_id:06d}.jpg"),
                    debug
                )

        camera = draw_guides(
            camera, [], view_bend
        )

        warning = sim_state

        if sim_state == "SIM BRAKE":
            color = MAROON

        elif sim_state == "SIM CAUTION":
            color = YELLOW

        elif sim_state == "MONITORING":
            color = BLUE

        else:
            color = WHITE

        # Draw object detection boxes
        for x1, y1, x2, y2, name, conf in detections:
            is_target = False
            box_color = YELLOW


            cv2.rectangle(
                camera, (x1,y1), (x2,y2),
                box_color, 3 if is_target else 2
            )

            txt(
                camera,
                f"{name.upper()} {conf:.2f}",
                x1, max(24, y1-8),
                0.50, box_color
            )



        # Clean distance target marker

        display_kind = current_kind

        if current_kind == "POLE":
            display_kind = "TREE / POLE"

        if selected is not None and smoothed_distance is not None:

            target_color = (255, 180, 30)

            ys, xs = np.where(selected)

            if len(xs) > 0:

                mx = np.median(xs)
                my = np.median(ys)

                nearest = np.argmin(
                    (xs-mx)**2 + (ys-my)**2
                )

                cx = int(xs[nearest])
                cy = int(ys[nearest])

                size = 8

                # Small blue target square
                cv2.rectangle(
                    camera,
                    (cx-size, cy-size),
                    (cx+size, cy+size),
                    target_color, 2,
                    cv2.LINE_AA
                )

                # Small centre point
                cv2.circle(
                    camera,
                    (cx, cy),
                    2, target_color, -1,
                    cv2.LINE_AA
                )

                label = f"{smoothed_distance:.2f} m"

                (tw, th), _ = cv2.getTextSize(
                    label,
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.50, 1
                )

                tx = max(
                    5, min(cx-tw//2, W-tw-10)
                )

                ty = max(25, cy-17)

                cv2.rectangle(
                    camera,
                    (tx-4, ty-th-5),
                    (tx+tw+4, ty+5),
                    (25,25,25), -1
                )

                txt(
                    camera, label,
                    tx, ty,
                    0.50, target_color, 1
                )

        # Automotive dashboard
        dash = np.full(
            (720,1280,3),
            (28,25,22),
            dtype=np.uint8
        )

        dash[85:625,20:980] = camera

        cv2.rectangle(
            dash,(0,0),(1279,70),
            (17,19,22),-1
        )

        txt(
            dash,
            "LYNXVISION | INTELLIGENT REVERSE ASSIST",
            25,44,0.76
        )

        cv2.rectangle(
            dash,(995,85),(1265,625),
            (42,36,31),-1
        )

        txt(
            dash,"DEPTH TARGET",
            1018,138,0.57
        )

        txt(
            dash,
            display_kind,
            1018,185,0.55,color
        )

        txt(
            dash,"EXP. DEPTH",
            1018,270,0.57
        )

        distance_text = (
            f"{smoothed_distance:.2f} m"
            if smoothed_distance is not None
            else "N/A"
        )

        txt(
            dash,distance_text,
            1018,320,0.95,color
        )

        txt(
            dash,"BRAKING SIMULATION",
            1018,408,0.57
        )

        txt(
            dash,warning,
            1018,451,0.67,color
        )

        speed_text = (
            f"CLOSING: {closing_speed:.2f} m/s"
            if closing_speed is not None
            else "CLOSING: UNKNOWN"
        )

        ttc_text = (
            f"TTC PROXY: {ttc:.2f} s"
            if ttc is not None
            else "TTC PROXY: N/A"
        )

        txt(
            dash, speed_text,
            1018,485,0.43,WHITE,1
        )

        txt(
            dash, ttc_text,
            1018,513,0.48,YELLOW,1
        )

        txt(
            dash,"SIMULATION ONLY",
            1018,545,0.60,YELLOW
        )

        txt(
            dash,"CAMERA DEPTH ONLY",
            1018,577,0.39,WHITE,1
        )

        cv2.rectangle(
            dash,(0,650),(1279,719),
            (17,19,22),-1
        )

        txt(
            dash,
            "V15 | CPU OPTIMIZED | SIMULATION ONLY",
            25,693,0.62
        )

        write_start = perf_counter()

        writer.write(dash)

        profile.setdefault(
            "Video writing", []
        ).append(perf_counter() - write_start)
        frame_id += 1

finally:
    cap.release()
    writer.release()

elapsed = perf_counter() - processing_start

processing_fps = frame_id / max(elapsed, 0.001)

print("\n--- LYNXVISION PERFORMANCE REPORT ---")

print("Total frames:", frame_id)
print("Source FPS:", round(fps, 2))
print("Processing time:", round(elapsed, 2), "seconds")
print("Processing FPS:", round(processing_fps, 2))

print("\n--- COMPONENT PERFORMANCE ---")

for name, timings in sorted(
    profile.items(),
    key=lambda item: sum(item[1]),
    reverse=True
):

    print(
        f"{name} | "
        f"Calls: {len(timings)} | "
        f"Average: {np.mean(timings)*1000:.2f} ms | "
        f"P95: {np.percentile(timings,95)*1000:.2f} ms | "
        f"Total: {sum(timings):.2f} s"
    )

print("\nReal-time processing ratio:",
      round(processing_fps/fps, 3))

csv_path = Path(OUTPUT).with_suffix(".csv")

with csv_path.open(
    "w", newline="", encoding="utf-8"
) as f:

    csv_writer = csv.writer(f)

    csv_writer.writerow([
        "time_seconds",
        "target",
        "raw_ai_depth_m",
        "experimental_depth_m",
        "estimated_closing_speed_mps",
        "ttc_proxy_seconds",
        "simulation_state"
    ])

    csv_writer.writerows(experiment_rows)

print("EXPERIMENT CSV:", csv_path)

print("TOTAL FRAMES:",frame_id)
print("VIDEO SAVED:",OUTPUT)
print("DYNAMIC AI DEPTH DASHBOARD COMPLETE")




from pathlib import Path
import csv
import numpy as np

timing_path = Path(
    "CORA_Research/results"
) / (
    Path(csv_path).stem + "_timing.csv"
)

timing_path.parent.mkdir(
    parents=True, exist_ok=True
)

with timing_path.open("w", newline="") as f:

    writer = csv.writer(f)

    writer.writerow([
        "frame_id",
        "video_time_s",
        "perception_latency_s",
        "measurement_ready_time_s",
        "measurement_update_interval_s"
    ])

    writer.writerows(cora_timing_rows)

latencies = np.array([
    r[2] for r in cora_timing_rows
])

intervals = np.array([
    r[4] for r in cora_timing_rows
    if r[4] is not None
])

print("\n--- CORA HARDWARE LATENCY REPORT ---")

print("Measurement samples:", len(latencies))

if latencies.size:

    print("Average latency:",
          round(float(latencies.mean()), 4), "s")

    print("Median latency:",
          round(float(np.median(latencies)), 4), "s")

    print("95th percentile latency:",
          round(float(np.percentile(latencies,95)),4),
          "s")

    print("Maximum latency:",
          round(float(latencies.max()),4), "s")

if intervals.size:

    print("Average measurement update interval:",
          round(float(intervals.mean()),4), "s")

    print("95th percentile update interval:",
          round(float(np.percentile(intervals,95)),4),
          "s")

    print("Maximum update interval:",
          round(float(intervals.max()),4), "s")

print("Timing CSV:", timing_path.resolve())

print("CORA HARDWARE LATENCY MEASUREMENT COMPLETE")
