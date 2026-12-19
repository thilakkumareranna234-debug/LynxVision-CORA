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
import math
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor

# Original CORA function: use the student's existing implementation unchanged.
ROOT = Path(__file__).resolve().parents[1] / "CORA_Research"
sys.path.insert(0, str(ROOT / "src"))
from adaptive_speed_control import adaptive_speed_control

SOURCE = sys.argv[1]
MAX_SECONDS = float(sys.argv[sys.argv.index("--seconds")+1]) if "--seconds" in sys.argv else float("inf")
if MAX_SECONDS <= 0:
    raise ValueError("--seconds must be positive")
# Integrated offline demonstration: full source by default; optional --seconds N.
# Offline comparison only: nominal target selection uses an unvalidated plant/rock image-space filter.
# The original controller equations and conservative fresh verification are retained.
AUDIT_DIR = ROOT / "final_integration_distributed_v4" / Path(SOURCE).stem / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
AUDIT_DIR.mkdir(parents=True, exist_ok=False)
OUTPUT = str(AUDIT_DIR / "LYNXVISION_CORA_DISTRIBUTED_V4.mp4")
SAVE_IMAGES = "--save-audit-images" in sys.argv

# Match the original hardware_dashboard.py experimental settings.
ASSUMED_SPEED = 1.5  # m/s; NOT measured vehicle velocity
UNCERTAINTY = 0.936  # m; original dashboard's fixed allowance, not a guaranteed bound
MAX_AGE = 4.0       # s; original dashboard setting
SPEED_LIMIT = 1.5   # m/s
CAUTION_CAP = 0.75  # m/s; new illustrative policy cap, not vehicle-validated
reference_intervals = []
for ref_file in (ROOT / "results").glob("IMG_*_V17_timing.csv"):
    if ref_file.name == f"{Path(SOURCE).stem}_LYNXVISION_V17_timing.csv":
        continue
    with ref_file.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            try:
                val = float(row["measurement_update_interval_s"])
                if math.isfinite(val) and val > 0:
                    reference_intervals.append(val)
            except (ValueError, TypeError, KeyError):
                continue
static_interval = float(np.percentile(reference_intervals, 95)) if reference_intervals else None
print("EXPERIMENTAL DEBRIS FILTER V2 | Offline simulation ONLY; not a validated traversability classifier")
print("Reference P95 interval (s):", static_interval, "| samples:", len(reference_intervals))
print("If no reference horizon is available, initial recommendation is STOP.")
print("CORA-RM: conservative retained risk, no automatic release.")
print("Assumed speed (m/s):", ASSUMED_SPEED, "| fixed uncertainty (m):", UNCERTAINTY,
      "| experimental caution cap (m/s):", CAUTION_CAP)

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
VEHICLE_COLOR = (210, 245, 100)  # BGR; display only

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

Path("output").mkdir(exist_ok=True)

writer = cv2.VideoWriter(
    OUTPUT,
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps, (1740, 720)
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

    pair_started = perf_counter()
    # Distinct CPU and GPU model objects; wait for both results before fusion.
    seg_future = executor.submit(get_semantic_map, frame)
    depth_future = executor.submit(get_depth_map, frame)
    labels, confidence = seg_future.result()
    depth = depth_future.result()
    profile.setdefault("Perception pair wall time", []).append(perf_counter() - pair_started)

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

    # Record all eligible components without changing their ranking.
    global audit_candidates, audit_labels, audit_confidence
    audit_candidates = candidates
    audit_labels = labels
    audit_confidence = confidence

    if not candidates:
        return None, "NO CANDIDATE", None, points

    distance, name, mask = min(
        candidates,
        key=lambda item: item[0]
    )

    return distance, name.upper(), mask, points


def debris_filter_reason(candidate, detections):
    """Experimental image-space rule for offline evaluation only.
    Mask size is not physical height; thresholds are tuned on existing clips.
    Preserve all other classes, YOLO-overlapping regions, and unfiltered
    verification. A missing remaining candidate still produces STOP.
    """
    raw, name, mask = candidate
    name = name.lower()
    limits = {"plant": (2500, 40), "rock": (1500, 35)}
    if name not in limits or mask is None:
        return None
    if not math.isfinite(raw) or raw <= 0:
        return None
    yy, xx = np.where(mask)
    area_limit, height_limit = limits[name]
    if not 0 < len(xx) <= area_limit or int(yy.max() - yy.min() + 1) > height_limit:
        return None
    for x1, y1, x2, y2, _, _ in detections:
        if np.any((xx >= x1) & (xx <= x2) & (yy >= y1) & (yy <= y2)):
            return None
    return f"SMALL_{name.upper()}_NO_YOLO_OVERLAP"


def experimental_selection(candidates, detections):
    """Only for nominal offline simulation. Preserve raw candidates for audit."""
    reasons = [debris_filter_reason(c, detections) for c in candidates]
    retained = [c for c, reason in zip(candidates, reasons) if reason is None]
    unfiltered = min(candidates, key=lambda c: c[0]) if candidates else None
    filtered = min(retained, key=lambda c: c[0]) if retained else None
    return filtered, unfiltered, reasons


# Independent display-only association. Uses existing nominal perception results.
# The nearest-obstacle selection and CORA/RM logic do not consume this result.
def vehicle_measurement(candidates, detections):
    fields = dict(vehicle_supported_class=None,
                  vehicle_region_semantic_class=None,
                  vehicle_supported_depth_m=None,
                  vehicle_yolo_confidence=None,
                  vehicle_mask_overlap_fraction=None,
                  vehicle_depth_status="NO SUPPORTED REGION",
                  vehicle_marker_x=None, vehicle_marker_y=None)
    best = None
    for raw, semantic, mask in candidates:
        if semantic.lower() not in {"car", "truck", "bus", "van", "wall", "building"}:
            continue
        if not math.isfinite(raw) or raw <= 0 or mask is None:
            continue
        yy, xx = np.where(mask)
        if not len(xx):
            continue
        for x1, y1, x2, y2, name, conf in detections:
            if name.lower() not in {"car", "truck", "bus"} or not math.isfinite(conf) or conf < 0.35:
                continue
            inside = (xx >= x1) & (xx <= x2) & (yy >= y1) & (yy <= y2)
            fraction = float(np.mean(inside))
            if fraction < 0.80:
                continue
            key = (raw, -conf, -fraction)
            if best is not None and key >= best:
                continue
            best = key
            # A representative pixel of the candidate/box intersection, NOT the
            # exact depth-percentile point or a tracked physical vehicle point.
            ix, iy = xx[inside], yy[inside]
            idx = int(np.argmin((ix-np.median(ix))**2 + (iy-np.median(iy))**2))
            calibrated = float(raw * DEPTH_SCALE)
            fields.update(vehicle_supported_class=name.upper(),
                          vehicle_region_semantic_class=semantic.upper(),
                          vehicle_supported_depth_m=calibrated,
                          vehicle_yolo_confidence=float(conf),
                          vehicle_mask_overlap_fraction=fraction,
                          vehicle_depth_status="ESTIMATE" if 1.0 <= calibrated <= 10.0 else "OUT OF RANGE",
                          vehicle_marker_x=int(ix[idx]), vehicle_marker_y=int(iy[idx]))
    return fields


def primary_focus(candidates, detections, labels, confidence):
    """Display-only focus on supported upright objects; V2 risk input unchanged.
    No invented depth, no traversability inference, no vehicle actuation.
    """
    empty = dict(focus_class="NO RELIABLE TARGET", focus_depth_m=None,
                 focus_evidence="NO SUPPORTED UPRIGHT REGION", focus_x=None, focus_y=None,
                 focus_box=None)
    strong, structural = [], []
    mobile = {"car", "truck", "bus", "van", "person", "motorcycle", "bicycle", "minibike"}
    structure = {"wall", "building", "house", "door", "screen door", "fence", "column", "pole", "railing", "tree", "box", "barrel"}
    for raw, semantic, mask in candidates:
        distance = float(raw * DEPTH_SCALE)
        if not math.isfinite(distance) or not 1 <= distance <= 10 or mask is None:
            continue
        semantic = semantic.lower()
        if semantic in {"plant", "rock"}:
            continue
        yy, xx = np.where(mask)
        if not len(xx):
            continue
        # A semantic wall/building may be a close vehicle. Require actual
        # current detector support and a strong region/box overlap to relabel.
        for x1, y1, x2, y2, name, conf in detections:
            name = name.lower()
            if name not in mobile or not math.isfinite(conf) or conf < .35:
                continue
            compatible = (semantic == name or (semantic in {"car", "truck", "bus", "van", "wall", "building"}
                          and name in {"car", "truck", "bus", "van"}))
            if not compatible:
                continue
            inside = (xx >= x1) & (xx <= x2) & (yy >= y1) & (yy <= y2)
            fraction = float(np.mean(inside))
            if fraction < .80:
                continue
            # Reuse the candidate estimate; the intersection is only a marker.
            ix, iy = xx[inside], yy[inside]
            j = int(np.argmin((ix-np.median(ix))**2 + (iy-np.median(iy))**2))
            strong.append((distance, -conf, dict(focus_class=name.upper(), focus_depth_m=distance,
                focus_evidence="YOLO + SEG " + semantic.upper(), focus_x=int(ix[j]), focus_y=int(iy[j]),
                focus_box=(x1,y1,x2,y2))))
        if semantic not in structure:
            continue
        # Reject small flat ground fragments mislabeled as structural objects.
        # Inspect the full confident component, not just its clipped corridor mask.
        if len(xx) < 1200 or int(yy.max()-yy.min()+1) < 35:
            continue
        full = reference_component(labels, confidence, mask)
        if full is None:
            continue
        fy, fx = np.where(full)
        if len(fx) < 2000 or int(fy.max()-fy.min()+1) < 80 or int(fy.min()) > int(.55*H):
            continue
        j = int(np.argmin((xx-np.median(xx))**2 + (yy-np.median(yy))**2))
        structural.append((distance, dict(focus_class=semantic.upper(), focus_depth_m=distance,
            focus_evidence="UPRIGHT IMAGE REGION", focus_x=int(xx[j]), focus_y=int(yy[j]), focus_box=None)))
    if strong:
        return min(strong, key=lambda item: (item[0],item[1]))[2]
    if structural:
        return min(structural, key=lambda item: item[0])[1]
    return empty


def draw_primary_focus(camera, sample, frame_id):
    # Exact source sample only: never pretend held coordinates are tracked.
    if sample is None or sample["focus_depth_m"] is None or frame_id != sample["frame_id"]:
        return
    x,y = sample["focus_x"], sample["focus_y"]
    color = (220,245,100)
    cv2.circle(camera,(x,y),12,color,2,cv2.LINE_AA)
    label = f"TARGET {sample['focus_depth_m']:.2f} m"
    (tw,th),_ = cv2.getTextSize(label,cv2.FONT_HERSHEY_SIMPLEX,.50,1)
    tx=max(5,min(x-tw//2,W-tw-8)); ty=max(25,min(H-8,y-16))
    cv2.rectangle(camera,(tx-3,ty-th-4),(tx+tw+3,ty+4),(25,25,25),-1)
    cv2.putText(camera,label,(tx,ty),cv2.FONT_HERSHEY_SIMPLEX,.50,color,1,cv2.LINE_AA)


def draw_vehicle_marker(camera, sample, detections, frame_id):
    # A held marker is not tracking. Suppress it if it no longer lies in a
    # compatible current YOLO box. The held numerical sample is still labeled.
    if sample is None or sample["vehicle_depth_status"] != "ESTIMATE":
        return
    cx, cy = sample["vehicle_marker_x"], sample["vehicle_marker_y"]
    if not any(name.upper() == sample["vehicle_supported_class"] and conf >= 0.35
               and x1 <= cx <= x2 and y1 <= cy <= y2
               for x1, y1, x2, y2, name, conf in detections):
        return
    cv2.circle(camera, (cx, cy), 13, VEHICLE_COLOR, 2, cv2.LINE_AA)
    label = f"V {sample['vehicle_supported_depth_m']:.2f} m"
    if frame_id != sample["frame_id"]:
        label += " held"
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
    h, w = camera.shape[:2]
    tx = max(5, min(cx-tw//2, w-tw-6))
    ty = min(h-8, cy+30)
    cv2.rectangle(camera, (tx-3, ty-th-4), (tx+tw+3, ty+4), (25,25,25), -1)
    cv2.putText(camera, label, (tx,ty), cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                VEHICLE_COLOR, 1, cv2.LINE_AA)


# V3: spatial evidence, not physical clearance or a validated controller.
# Experimental thresholds are explicit and must be evaluated before use.
MIN_TRACK_INLIERS = 6
MIN_INLIER_RATIO = 0.75
MIN_VISIBLE_FRACTION = 0.95
MIN_MATCH_IOU = 0.50


def reference_component(labels, confidence, selected):
    """Recover the un-clipped confident semantic component behind a selected mask."""
    if selected is None or not np.any(selected):
        return None
    ids, counts = np.unique(labels[selected], return_counts=True)
    cid = ids[np.argmax(counts)]
    binary = ((labels == cid) & (confidence >= 0.45)).astype(np.uint8)
    n, comp = cv2.connectedComponents(binary, connectivity=8)
    ids, counts = np.unique(comp[selected], return_counts=True)
    good = ids != 0
    if not np.any(good):
        return None
    cid = ids[good][np.argmax(counts[good])]
    full = comp == cid
    if np.count_nonzero(full & selected) < 0.90 * np.count_nonzero(selected):
        return None
    return full



def distributed_reference_points(gray, mask):
    from itertools import zip_longest
    pts = cv2.goodFeaturesToTrack(
        gray, maxCorners=480, qualityLevel=0.005,
        minDistance=4, mask=mask.astype(np.uint8)*255)
    if pts is None or len(pts) <= 120:
        return pts
    yy, xx = np.where(mask)
    bins = [[] for _ in range(16)]
    for p in pts:
        x, y = p.ravel()
        c = min(3, max(0, int(4*(x-xx.min())/(np.ptp(xx)+1))))
        r = min(3, max(0, int(4*(y-yy.min())/(np.ptp(yy)+1))))
        bins[r*4+c].append(p)
    selected = [p for group in zip_longest(*bins)
                for p in group if p is not None]
    return np.asarray(selected[:120], dtype=np.float32)

def register_reference(ref_gray, ref_mask, gray):
    """Track local image features; reject weak or extrapolated motion fits."""
    if ref_gray is None or ref_mask is None or not np.any(ref_mask):
        return None, 0, None, None, 'NO_REFERENCE'
    pts = distributed_reference_points(ref_gray, ref_mask)
    if pts is None or len(pts) < MIN_TRACK_INLIERS:
        return None, 0, None, None, 'TOO_FEW_FEATURES'
    new, st, _ = cv2.calcOpticalFlowPyrLK(ref_gray, gray, pts, None,
                                        winSize=(31,31), maxLevel=3)
    if new is None or st is None:
        return None, 0, None, None, 'TRACK_FAILED'
    back, st2, _ = cv2.calcOpticalFlowPyrLK(gray, ref_gray, new, None,
                                          winSize=(31,31), maxLevel=3)
    if back is None or st2 is None:
        return None, 0, None, None, 'TRACK_FAILED'
    a, b = pts.reshape(-1,2), new.reshape(-1,2)
    good = ((st.ravel() == 1) & (st2.ravel() == 1) & np.isfinite(b).all(axis=1)
            & (np.linalg.norm(a-back.reshape(-1,2), axis=1) <= 1.5))
    a, b = a[good], b[good]
    if len(a) < MIN_TRACK_INLIERS:
        return None, len(a), None, None, 'TOO_FEW_VALID_TRACKS'
    m, inl = cv2.estimateAffinePartial2D(a,b,method=cv2.RANSAC,ransacReprojThreshold=2.0)
    if m is None or inl is None or not np.isfinite(m).all():
        return None, 0, None, None, 'MOTION_FIT_FAILED'
    inl = inl.ravel().astype(bool)
    count, ratio = int(inl.sum()), float(inl.mean())
    if count < MIN_TRACK_INLIERS or ratio < MIN_INLIER_RATIO:
        return None, count, ratio, None, 'WEAK_MOTION_FIT'
    # Require spatially distributed inliers on the actual reference component.
    yy, xx = np.where(ref_mask)
    span = np.ptp(a[inl], axis=0)
    if span[0] < max(5,0.25*np.ptp(xx)) or span[1] < max(5,0.25*np.ptp(yy)):
        return None, count, ratio, None, 'POOR_FEATURE_COVERAGE'
    det = float(np.linalg.det(m[:,:2]))
    if not 0.49 <= det <= 2.25:
        return None, count, ratio, None, 'IMPLAUSIBLE_SCALE'
    h,w=gray.shape
    warped = cv2.warpAffine(ref_mask.astype(np.uint8),m,(w,h),flags=cv2.INTER_NEAREST)>0
    visible=min(1.0, float(np.count_nonzero(warped))/(np.count_nonzero(ref_mask)*det))
    if visible < MIN_VISIBLE_FRACTION:
        return warped, count, ratio, visible, 'PARTLY_OUT_OF_VIEW'
    if not np.any(warped):
        return None, count, ratio, visible, 'NO_VISIBLE_REFERENCE'
    return warped, count, ratio, visible, 'REGISTERED'



def register_reference_sequential(ref_gray, ref_mask, gray, chain):
    """Track identical reference points through contiguous frames, then fit
    reference-to-current motion. No replenishment outside reference or relaxed
    acceptance thresholds. A tracking failure remains unresolved evidence."""
    if ref_gray is None or ref_mask is None or not np.any(ref_mask):
        return None, 0, None, None, 'NO_REFERENCE'
    if not chain or chain[-1].shape != gray.shape:
        return None, 0, None, None, 'FRAME_CHAIN_UNAVAILABLE'
    pts = distributed_reference_points(ref_gray, ref_mask)
    if pts is None or len(pts) < MIN_TRACK_INLIERS:
        return None, 0, None, None, 'TOO_FEW_FEATURES'
    origin = pts.reshape(-1,2).copy()
    current = origin.copy()
    last = ref_gray
    h,w = gray.shape
    for nxt in chain:
        q = current.reshape(-1,1,2).astype(np.float32)
        moved, status, _ = cv2.calcOpticalFlowPyrLK(last,nxt,q,None,winSize=(31,31),maxLevel=3)
        if moved is None or status is None:
            return None, 0, None, None, 'TRACK_FAILED'
        dest = moved.reshape(-1,2)
        ok = ((status.ravel()==1) & np.isfinite(dest).all(axis=1)
              & (dest[:,0]>=0) & (dest[:,0]<w) & (dest[:,1]>=0) & (dest[:,1]<h))
        if int(ok.sum()) < MIN_TRACK_INLIERS:
            return None, int(ok.sum()), None, None, 'TOO_FEW_VALID_TRACKS'
        origin, current, dest = origin[ok], current[ok], dest[ok]
        back, st2, _ = cv2.calcOpticalFlowPyrLK(nxt,last,dest.reshape(-1,1,2),None,winSize=(31,31),maxLevel=3)
        if back is None or st2 is None:
            return None, 0, None, None, 'TRACK_FAILED'
        ok = ((st2.ravel()==1) & np.isfinite(back.reshape(-1,2)).all(axis=1)
              & (np.linalg.norm(current-back.reshape(-1,2),axis=1)<=1.5))
        origin, current = origin[ok], dest[ok]
        if len(origin)<MIN_TRACK_INLIERS:
            return None, len(origin), None, None, 'TOO_FEW_VALID_TRACKS'
        last=nxt
    m,inl=cv2.estimateAffinePartial2D(origin,current,method=cv2.RANSAC,ransacReprojThreshold=2.0)
    if m is None or inl is None or not np.isfinite(m).all():
        return None,0,None,None,'MOTION_FIT_FAILED'
    inl=inl.ravel().astype(bool)
    count,ratio=int(inl.sum()),float(inl.mean())
    if count<MIN_TRACK_INLIERS or ratio<MIN_INLIER_RATIO:
        return None,count,ratio,None,'WEAK_MOTION_FIT'
    yy,xx=np.where(ref_mask)
    span=np.ptp(origin[inl],axis=0)
    if span[0]<max(5,0.25*np.ptp(xx)) or span[1]<max(5,0.25*np.ptp(yy)):
        return None,count,ratio,None,'POOR_FEATURE_COVERAGE'
    det=float(np.linalg.det(m[:,:2]))
    if not 0.49<=det<=2.25:
        return None,count,ratio,None,'IMPLAUSIBLE_SCALE'
    warped=cv2.warpAffine(ref_mask.astype(np.uint8),m,(w,h),flags=cv2.INTER_NEAREST)>0
    visible=min(1.0,float(np.count_nonzero(warped))/(np.count_nonzero(ref_mask)*det))
    if visible<MIN_VISIBLE_FRACTION:
        return warped,count,ratio,visible,'PARTLY_OUT_OF_VIEW'
    if not np.any(warped):
        return None,count,ratio,visible,'NO_VISIBLE_REFERENCE'
    return warped,count,ratio,visible,'REGISTERED'

def spatial_evidence(ref_gray, ref_full, gray, labels, conf, corridor, class_names, chain=None):
    """Match the tracked reference to a full current semantic component.
    A missing match is uncertainty, never clearance. This is image-space only.
    """
    warped,n,ratio,visible,status=(register_reference(ref_gray,ref_full,gray) if chain is None
        else register_reference_sequential(ref_gray,ref_full,gray,chain))
    result=dict(status=status, tracks=n, ratio=ratio, visible=visible,
                predicted_inside=None, match_iou=None, match_class=None,
                matched_inside=None, warped=warped, matched=None)
    if warped is None or not np.any(warped):
        return result
    result['predicted_inside']=float(np.mean(corridor[warped]>0))
    if status!='REGISTERED':
        return result
    best_iou=0.0
    for cid in np.unique(labels[warped]):
        name=class_names[int(cid)].lower().split(',')[0].strip()
        if name not in OBSTACLE_CLASSES:
            continue
        binary=((labels==cid)&(conf>=0.45)).astype(np.uint8)
        count, comp=cv2.connectedComponents(binary,connectivity=8)
        ids=np.unique(comp[warped])
        for k in ids:
            if k==0:
                continue
            mask=comp==k
            union=np.count_nonzero(warped|mask)
            iou=float(np.count_nonzero(warped&mask)/union) if union else 0.0
            if iou>best_iou:
                best_iou=iou
                result['match_class']=name.upper()
                result['matched']=mask
    result['match_iou']=best_iou
    if result['matched'] is None or best_iou<MIN_MATCH_IOU:
        result['status']='IDENTITY_UNVERIFIED'
        return result
    mask=result['matched']
    result['matched_inside']=float(np.mean(corridor[mask]>0))
    # Border clipping is ambiguous, even if the tracked patch is still visible.
    touches_edge=(mask[0,:].any() or mask[-1,:].any() or mask[:,0].any() or mask[:,-1].any())
    if result['predicted_inside']>0 or result['matched_inside']>0:
        result['status']='MATCHED_REGION_INTERSECTS_CORRIDOR'
    elif touches_edge:
        result['status']='MATCHED_REGION_AT_IMAGE_EDGE'
    else:
        result['status']='POSITIVE_IMAGE_CORRIDOR_EXIT'
    return result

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
executor = ThreadPoolExecutor(max_workers=2)

def integrated_recommendation(distance, age, horizon, baseline_state, retained_rank):
    """Original speed algorithm plus an experimental restriction-only RM layer."""
    if distance is None or not math.isfinite(distance) or not 1 <= distance <= 10:
        original = {"decision": "STOP", "permitted_speed_mps": 0.0,
                    "commanded_speed_mps": 0.0, "reason": "INVALID DEPTH"}
    elif horizon is None:
        original = {"decision": "STOP", "permitted_speed_mps": 0.0,
                    "commanded_speed_mps": 0.0, "reason": "UPDATE HORIZON UNKNOWN"}
    else:
        original = adaptive_speed_control(
            distance=distance, uncertainty=UNCERTAINTY,
            measurement_age=age, movement_since_capture=ASSUMED_SPEED * age,
            processing_latency=horizon, current_speed=ASSUMED_SPEED,
            maximum_age=MAX_AGE, speed_limit=SPEED_LIMIT)
    permitted = original["permitted_speed_mps"]
    commanded = original.get("commanded_speed_mps", 0.0)
    effective_rank = max(retained_rank, {"SIM BRAKE": 2, "SIM CAUTION": 1}.get(baseline_state, 0))
    cap_speed = 0.0 if effective_rank == 2 else CAUTION_CAP if effective_rank == 1 else SPEED_LIMIT
    final_speed = min(commanded, cap_speed)
    if final_speed <= 1e-9:
        decision = "STOP"
    elif final_speed < ASSUMED_SPEED - 1e-9:
        decision = "REDUCE SPEED"
    else:
        decision = "CONTINUE"
    reason = original["reason"]
    if final_speed < commanded:
        reason = "RM RETAINED RISK CAP" if retained_rank else "BASELINE WARNING CAP"
    return {"cora_decision": original["decision"], "cora_reason": original["reason"],
            "cora_permitted_speed_kmph": permitted * 3.6,
            "cora_recommended_speed_kmph": commanded * 3.6,
            "final_recommended_speed_kmph": final_speed * 3.6,
            "final_decision": decision, "final_reason": reason}


def collision_risk_display(sample):
    """Display the existing simulated decision, not a new collision detector.
    Distinguish insufficient evidence from measured/retained risk.
    """
    unknown = ("RISK UNKNOWN - STOP", "No valid or timely measurement", (75, 80, 90))
    if sample is None:
        return unknown
    distance = sample.get("experimental_depth_m")
    age = sample.get("latency_s")
    horizon = sample.get("update_horizon_s")
    if (distance is None or not math.isfinite(distance) or not 1 <= distance <= 10
        or age is None or not math.isfinite(age) or age > MAX_AGE
        or horizon is None or not math.isfinite(horizon) or horizon <= 0):
        return unknown
    decision = sample["final_decision"]
    reason = sample["final_reason"]
    if decision == "STOP":
        if (reason == "INSUFFICIENT STOPPING CLEARANCE"
            or sample.get("retained_rank", 0) == 2
            or sample.get("baseline_state") == "SIM BRAKE"):
            return ("COLLISION RISK DETECTED", "Estimated risk - simulated STOP", (45, 45, 185))
        return ("STOP - RESTRICTION", "Computation or clearance limit", (75, 80, 90))
    if decision == "REDUCE SPEED":
        return ("COLLISION RISK WARNING", "Simulated speed restriction", (10, 115, 175))
    return ("NO IMMEDIATE RISK INDICATED", "Model estimate only - not verified safe", (55, 115, 55))


def integrated_panel(sample, verify_text, verify_time):
    panel = np.full((720, 460, 3), (25,31,42), dtype=np.uint8)
    def put(label, x, y, scale=0.55, color=(235,235,235), thickness=1):
        cv2.putText(panel, str(label), (x,y), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, color, thickness, cv2.LINE_AA)
    put("LYNXVISION CORA", 18, 36, 0.90, thickness=2)
    put("FOCUS V3 + CONSERVATIVE RISK", 18, 65, 0.48, (160,200,230))
    if sample is None:
        put("NO SAMPLE - STOP", 18, 120, 0.7, (70,70,255))
        return panel
    def fmt(value, unit):
        return "N/A" if value is None else f"{value:.3f} {unit}"
    fields = [
        ("SOURCE SAMPLE / ASSUMED SPEED", f"{sample['source_time_s']:.2f} s / {ASSUMED_SPEED*3.6:.2f} km/h"),
        ("MEASURED FRAME LATENCY", fmt(sample['latency_s'], 's')),
        ("ESTIMATED FUTURE UPDATE INTERVAL", fmt(sample['update_horizon_s'], 's')),
        ("FIXED UNCERTAINTY ALLOWANCE", f"{UNCERTAINTY:.3f} m"),
        ("CORA PERMITTED / RECOMMENDED", f"{sample['cora_permitted_speed_kmph']:.2f} / {sample['cora_recommended_speed_kmph']:.2f} km/h"),
        ("CORA-RM MEMORY", sample['rm_state']),
        ("LAST VERIFICATION (SOURCE TIME)", "NONE" if verify_time is None else f"{verify_time:.2f} s | {verify_text}"),
        ("INTEGRATED RECOMMENDED SPEED", f"{sample['final_recommended_speed_kmph']:.2f} km/h"),
    ]
    y=98
    for label, value in fields:
        put(label, 18, y, 0.44, (150,180,205))
        scale=0.61
        while cv2.getTextSize(str(value), cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0] > 423 and scale > 0.28:
            scale -= 0.025
        put(value, 18, y+24, scale, thickness=1)
        y += 53
    original = fmt(sample["unfiltered_nearest_depth_m"], "m")
    put(f"RAW NEAREST: {sample['unfiltered_nearest_class']} {original}", 18, 515, 0.44, (150,180,205))
    color={"STOP": (50,50,210), "REDUCE SPEED": (20,175,225), "CONTINUE": (50,145,60)}[sample['final_decision']]
    cv2.rectangle(panel, (15,535), (445,596), color, -1)
    put(sample['final_decision'], 29, 575, 0.98, (20,20,20) if sample['final_decision']=="REDUCE SPEED" else (255,255,255), 2)
    put(sample['final_reason'], 18, 624, 0.46)
    put("UNVERIFIED CLEARANCE: NO AUTO RELEASE", 18, 651, 0.43, (100,210,255))
    put("OFFLINE SAMPLE ANNOTATION", 18, 677, 0.45, (100,210,255))
    put("SIMULATION ONLY - NO VEHICLE ACTUATION", 18, 700, 0.43, (100,210,255))
    return panel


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
audit_candidates = []
audit_rows = []
candidate_rows = []
raw_depth = None
# Experimental scheduler: at most two extra full perception passes per
# baseline restriction relaxation, on subsequent source frames.
verification_jobs = {}
verification_rows = []
spatial_rows = []
spatial_events = {}
tracking_comparison = []
gray_buffer = deque(maxlen=40)
previous_full_mask = None
previous_sample_gray = None
trigger_rows = []
held_rank = 0
risk_rank = {"SIM CAUTION": 1, "SIM BRAKE": 2}

previous_gray = None
view_bend = 0.0

integration_rows = []
recent_intervals = deque(maxlen=3)
previous_ready = None
latest_sample = None
last_verification_text = "NONE"
last_verification_time = None
processing_start = perf_counter()

try:
    while True:
        if frame_id / fps >= MAX_SECONDS:
            break
        frame_start = perf_counter()
        ok, frame = cap.read()

        if not ok:
            break

        camera = cv2.resize(
            frame, (W, H),
            interpolation=cv2.INTER_AREA
        )

        gray_buffer.append((frame_id, cv2.cvtColor(camera, cv2.COLOR_BGR2GRAY)))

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

            # Nominal experimental input; fresh RM verification remains unfiltered.
            filtered_candidate, unfiltered_candidate, filter_reasons = experimental_selection(audit_candidates, detections)
            if filtered_candidate is None:
                raw_distance, current_kind, selected = None, "NO CANDIDATE", None
            else:
                raw_distance, current_kind, selected = filtered_candidate
                current_kind = current_kind.upper()
            excluded_count = sum(reason is not None for reason in filter_reasons)
            excluded_plant_count = sum(reason == "SMALL_PLANT_NO_YOLO_OVERLAP" for reason in filter_reasons)
            excluded_rock_count = sum(reason == "SMALL_ROCK_NO_YOLO_OVERLAP" for reason in filter_reasons)
            unfiltered_class = unfiltered_candidate[1].upper() if unfiltered_candidate is not None else "NO CANDIDATE"
            unfiltered_depth = float(unfiltered_candidate[0] * DEPTH_SCALE) if unfiltered_candidate is not None else None
            raw_depth = raw_distance

            smoothed_distance = (
                raw_depth * DEPTH_SCALE
                if raw_depth is not None
                else None
            )

            same_target = False
            audit_mask_iou = None
            audit_previous_kind = previous_target_kind
            audit_previous_state = sim_state
            if selected is not None and previous_target_mask is not None:
                audit_union = np.count_nonzero(selected | previous_target_mask)
                if audit_union:
                    audit_mask_iou = float(np.count_nonzero(selected & previous_target_mask) / audit_union)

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

            old_rank = risk_rank.get(audit_previous_state, 0)
            new_rank = risk_rank.get(sim_state, 0)
            if old_rank > new_rank:
                held_rank = max(held_rank, old_rank)
                reference = (previous_target_mask.copy()
                             if previous_target_mask is not None else None)
                trigger_rows.append([frame_id, frame_id/fps, audit_previous_state,
                                     sim_state, audit_previous_kind, current_kind])
                for offset in (3, 6):
                    verification_jobs.setdefault(frame_id + offset, []).append(
                        (frame_id, reference, audit_previous_kind,
                         previous_sample_gray, previous_full_mask))
                spatial_events[frame_id] = []
                print(f"CORA-RM REQUEST | {frame_id/fps:.3f}s | "
                      f"{audit_previous_state} -> {sim_state}")
            if held_rank:
                held_rank = max(held_rank, new_rank)

            previous_target_mask = (
                selected.copy()
                if selected is not None
                else None
            )

            previous_target_kind = current_kind
            previous_full_mask = reference_component(audit_labels, audit_confidence, selected)
            previous_sample_gray = cv2.cvtColor(camera, cv2.COLOR_BGR2GRAY)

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

            # Separate association; included in measured latency, no new AI calls.
            vehicle_fields = vehicle_measurement(audit_candidates, detections)
            focus_fields = primary_focus(audit_candidates, detections, audit_labels, audit_confidence)
            ready = perf_counter()
            latency = ready - frame_start
            interval = None if previous_ready is None else ready - previous_ready
            previous_ready = ready
            if interval is not None:
                recent_intervals.append(interval)
            horizon = max(recent_intervals) if recent_intervals else static_interval
            recommendation = integrated_recommendation(smoothed_distance, latency, horizon, sim_state, held_rank)
            latest_sample = {"frame_id": frame_id, "source_time_s": frame_id/fps,
                "target": current_kind, "experimental_depth_m": smoothed_distance,
                "baseline_state": sim_state, "latency_s": latency,
                "measurement_ready_time_s": ready - processing_start,
                "update_interval_s": interval, "update_horizon_s": horizon,
                "fixed_uncertainty_m": UNCERTAINTY, "assumed_speed_mps": ASSUMED_SPEED,
                "caution_cap_mps": CAUTION_CAP, "retained_rank": held_rank,
                "rm_state": {0: "NO RETAINED RISK", 1: "CAUTION RETAINED", 2: "BRAKE RETAINED"}[held_rank],
                "unfiltered_nearest_class": unfiltered_class,
                "unfiltered_nearest_depth_m": unfiltered_depth,
                "experimental_excluded_plant_count": excluded_plant_count,
                "experimental_excluded_rock_count": excluded_rock_count,
                "experimental_excluded_debris_count": excluded_count,
                "filter_changed_selection": filtered_candidate is not unfiltered_candidate,
                **recommendation, **vehicle_fields, **focus_fields}
            integration_rows.append(latest_sample)
            print(f"PRIMARY FOCUS | {frame_id/fps:.3f}s | {focus_fields['focus_class']} | {focus_fields['focus_depth_m']} | {focus_fields['focus_evidence']}", flush=True)
            print(f"GROUND FILTER | {frame_id/fps:.3f}s | excluded={excluded_count} | "
                  f"original={unfiltered_class} {unfiltered_depth} | experimental={current_kind} {smoothed_distance}", flush=True)
            vd = vehicle_fields["vehicle_supported_depth_m"]
            print(f"VEHICLE | {frame_id/fps:.3f}s | "
                  f"{vehicle_fields['vehicle_supported_class']} | "
                  f"semantic={vehicle_fields['vehicle_region_semantic_class']} | "
                  f"depth={vd} | {vehicle_fields['vehicle_depth_status']}", flush=True)
            print(f"INTEGRATED | {frame_id/fps:.3f}s | latency={latency:.3f}s | "
                  f"{latest_sample['rm_state']} | {latest_sample['final_decision']} | "
                  f"{latest_sample['final_recommended_speed_kmph']:.2f} km/h", flush=True)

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

            # Save the exact selected mask and search corridor at every depth update.
            # The yellow overlay is the selected region, the white polygon the search corridor.
            debug = camera.copy()
            selected_area = 0
            if selected is not None:
                selected_area = int(np.count_nonzero(selected))
                debug[selected] = (
                    debug[selected].astype(np.float32)*0.5
                    + np.array([0,200,255])*0.5
                ).astype(np.uint8)
            cv2.polylines(debug, [region], True, WHITE, 2)
            for x1, y1, x2, y2, name, conf in detections:
                cv2.rectangle(debug, (x1,y1), (x2,y2), (255,200,0), 2)
                cv2.putText(debug, f"{name} {conf:.2f}", (x1,max(18,y1-5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255,200,0), 1)
            audit_time = frame_id / fps
            stamp = f"frame_{frame_id:06d}_{audit_time:.3f}s"
            if SAVE_IMAGES:
                cv2.imwrite(str(AUDIT_DIR / (stamp + "_overlay.png")), debug)
                if selected is not None:
                    cv2.imwrite(str(AUDIT_DIR / (stamp + "_mask.png")), selected.astype(np.uint8)*255)
            audit_rows.append([frame_id, audit_time, current_kind, raw_depth,
                               smoothed_distance, audit_previous_kind, audit_previous_state,
                               sim_state, audit_mask_iou, same_target, selected_area,
                               len(audit_candidates), view_bend])
            for index, (candidate_depth, candidate_class, candidate_mask) in enumerate(audit_candidates):
                yy, xx = np.where(candidate_mask)
                overlaps = []
                for x1, y1, x2, y2, name, conf in detections:
                    inside = ((xx >= x1) & (xx <= x2) & (yy >= y1) & (yy <= y2))
                    fraction = float(np.mean(inside))
                    if fraction > 0:
                        overlaps.append(f"{name}:{conf:.2f}:{fraction:.3f}")
                candidate_rows.append([frame_id, audit_time, index, candidate_class,
                                       candidate_depth, candidate_depth*DEPTH_SCALE,
                                       len(xx), int(xx.min()), int(yy.min()),
                                       int(xx.max()), int(yy.max()),
                                       candidate_mask is selected, ";".join(overlaps),
                                       filter_reasons[index] or "", 
                                       unfiltered_candidate is not None and candidate_mask is unfiltered_candidate[2]])

        # Extra inference on fresh frames, independent of baseline state/history.
        # YOLO is already scheduled on these frames (offsets divisible by 3).
        if frame_id in verification_jobs:
            jobs = verification_jobs.pop(frame_id)
            started = perf_counter()
            saved_candidates = audit_candidates
            saved_labels, saved_confidence = audit_labels, audit_confidence
            verify_raw, verify_kind, verify_mask, verify_region = measure_obstacle_depth(camera, view_bend)
            verify_candidates = audit_candidates
            verify_labels, verify_confidence = audit_labels, audit_confidence
            audit_candidates = saved_candidates
            audit_labels, audit_confidence = saved_labels, saved_confidence
            elapsed_verify = perf_counter() - started
            verify_depth = None if verify_raw is None else verify_raw * DEPTH_SCALE
            for trigger_frame, ref_mask, ref_kind, ref_gray, ref_full in jobs:
                best_overlap = None
                overlapping_depth = None
                overlapping_class = None
                if ref_mask is not None:
                    best_overlap = 0.0
                    for raw, kind, mask in verify_candidates:
                        union = np.count_nonzero(ref_mask | mask)
                        iou = float(np.count_nonzero(ref_mask & mask) / union) if union else 0.0
                        if iou > best_overlap:
                            best_overlap = iou
                            overlapping_depth = raw * DEPTH_SCALE
                            overlapping_class = kind
                # Unregistered image-space overlap is diagnostic only. It is not
                # proof of identity or clearance when the camera is moving.
                status = ("NEAR_CANDIDATE_PRESENT" if verify_depth is not None and verify_depth <= CAUTION_DISTANCE
                          else "NO_NEAR_CANDIDATE_CLEARANCE_UNPROVEN")
                if verify_depth is None:
                    status = "NO_CANDIDATE_CLEARANCE_UNPROVEN"
                effective = "SIM BRAKE" if held_rank == 2 else "SIM CAUTION"
                verification_rows.append([trigger_frame, trigger_frame/fps, frame_id, frame_id/fps,
                    ref_kind, verify_kind, verify_depth, len(verify_candidates), best_overlap,
                    overlapping_class, overlapping_depth, status, effective, elapsed_verify])
                print(f"CORA-RM VERIFY | {frame_id/fps:.3f}s | {verify_kind} | "
                      f"depth={verify_depth} | {status} | held={effective}")
                spatial_start = perf_counter()
                corridor, _ = reversing_region(view_bend)
                current_gray = gray_buffer[-1][1]
                ref_frame = trigger_frame - 15
                chain_items = [(i,g) for i,g in gray_buffer if ref_frame < i <= frame_id]
                chain = ([g for _,g in chain_items] if [i for i,_ in chain_items]
                         == list(range(ref_frame+1,frame_id+1)) else [])
                direct_started = perf_counter()
                direct = spatial_evidence(ref_gray, ref_full, current_gray, verify_labels,
                    verify_confidence, corridor, seg_model.config.id2label)
                direct_seconds = perf_counter() - direct_started
                sequential_started = perf_counter()
                evidence = spatial_evidence(ref_gray, ref_full, current_gray, verify_labels,
                    verify_confidence, corridor, seg_model.config.id2label, chain=chain)
                sequential_seconds = perf_counter() - sequential_started
                tracking_comparison.append([trigger_frame, trigger_frame/fps, frame_id, frame_id/fps,
                    len(chain), direct['status'], direct['tracks'], direct['ratio'], direct['match_iou'],
                    evidence['status'], evidence['tracks'], evidence['ratio'], evidence['match_iou'],
                    direct_seconds, sequential_seconds])
                print(f"TRACK COMPARE | {frame_id/fps:.3f}s | DIRECT={direct['status']} ({direct['tracks']}) | "
                      f"SEQUENTIAL={evidence['status']} ({evidence['tracks']})")
                # Require a fresh in-range monitoring estimate and positive spatial
                # evidence. This is an event-level candidate, not a control release.
                positive = (evidence['status'] == 'POSITIVE_IMAGE_CORRIDOR_EXIT'
                            and verify_depth is not None and CAUTION_DISTANCE < verify_depth <= 10.0
                            and sim_state == 'MONITORING')
                spatial_events[trigger_frame].append(bool(positive))
                last_verification_time = frame_id/fps
                last_verification_text = "EXIT CANDIDATE" if positive else ("NEAR CANDIDATE" if status == "NEAR_CANDIDATE_PRESENT" else "CLEARANCE UNPROVEN")
                spatial_seconds = sequential_seconds
                spatial_rows.append([trigger_frame, trigger_frame/fps, frame_id, frame_id/fps,
                    ref_kind, evidence['status'], evidence['tracks'], evidence['ratio'],
                    evidence['visible'], evidence['predicted_inside'], evidence['match_iou'],
                    evidence['match_class'], evidence['matched_inside'], verify_depth,
                    positive, spatial_seconds, elapsed_verify])
                print(f"V4 SPATIAL | {frame_id/fps:.3f}s | {evidence['status']} | "
                      f"tracks={evidence['tracks']} | predicted_inside={evidence['predicted_inside']} | "
                      f"match_iou={evidence['match_iou']} | positive={positive}")
                image = camera.copy()
                if ref_mask is not None:
                    contours, _ = cv2.findContours(ref_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(image, contours, -1, (255, 0, 255), 2)
                if verify_mask is not None:
                    image[verify_mask] = (image[verify_mask].astype(np.float32)*0.5 + np.array([0,200,255])*0.5).astype(np.uint8)
                if evidence['warped'] is not None:
                    contours, _ = cv2.findContours(evidence['warped'].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(image, contours, -1, (255,255,0), 2)
                if evidence['matched'] is not None:
                    contours, _ = cv2.findContours(evidence['matched'].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(image, contours, -1, (0,255,0), 2)
                cv2.polylines(image, [verify_region], True, WHITE, 2)
                if SAVE_IMAGES:
                    cv2.imwrite(str(AUDIT_DIR / f"verify_{trigger_frame:06d}_{frame_id:06d}.png"), image)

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



        # Main target is separate from V2 simulated risk input.
        # Display the actual approximate search corridor, not an asserted vehicle trajectory.
        _, search_points = reversing_region(view_bend)
        cv2.polylines(camera, [search_points], True, (150,150,150), 1, cv2.LINE_AA)
        draw_primary_focus(camera, latest_sample, frame_id)
        if latest_sample is not None:
            txt(camera, "MAIN TARGET: " + latest_sample["focus_class"] + " | SAMPLE HELD", 12, H-12, 0.48, WHITE, 1)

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

        # Main target is not the risk input. Preserve both values visibly.
        v = latest_sample
        txt(dash, "MAIN OBSTACLE TARGET", 1018, 112, 0.46, VEHICLE_COLOR)
        focus_name = v["focus_class"] if v is not None else "NO SAMPLE"
        if focus_name == "NO RELIABLE TARGET":
            focus_name = "NO RELIABLE TARGET"
        txt(dash, focus_name, 1018, 144, 0.48, VEHICLE_COLOR)
        fd = v["focus_depth_m"] if v is not None else None
        txt(dash, f"{fd:.2f} m" if fd is not None else "N/A", 1018, 184, 0.83, VEHICLE_COLOR)
        txt(dash, v["focus_evidence"] if v is not None else "NO SAMPLE", 1018, 211, 0.37, WHITE, 1)
        cv2.line(dash, (1010, 230), (1250, 230), (90,90,90), 1)
        txt(dash, "SEPARATE V2 RISK INPUT", 1018, 251, 0.45, YELLOW)
        txt(dash, current_kind, 1018, 279, 0.51, color)
        distance_text = f"{smoothed_distance:.2f} m" if smoothed_distance is not None else "N/A"
        txt(dash, distance_text, 1018, 313, 0.73, color)
        txt(dash, "RISK MAY DIFFER FROM TARGET", 1018, 335, 0.36, WHITE, 1)
        txt(dash, "Sample held; not tracking", 1018, 352, 0.38, WHITE, 1)
        cv2.line(dash, (1010, 364), (1250, 364), (90,90,90), 1)
        txt(dash, "BRAKING SIMULATION", 1018, 395, 0.52)
        txt(dash, warning, 1018, 438, 0.67, color)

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

        risk_label, risk_detail, risk_color = collision_risk_display(latest_sample)
        cv2.rectangle(dash, (12, 653), (978, 715), risk_color, -1)
        txt(dash, risk_label, 25, 680, 0.82, WHITE, 2)
        txt(dash, risk_detail + " | OFFLINE SIMULATION ONLY", 25, 703, 0.52, WHITE, 1)
        txt(dash, "FOCUS V3", 1010, 677, 0.55, WHITE, 1)
        txt(dash, "NOT VALIDATED", 1010, 702, 0.48, YELLOW, 1)

        write_start = perf_counter()

        writer.write(np.hstack([dash, integrated_panel(latest_sample, last_verification_text, last_verification_time)]))

        profile.setdefault(
            "Video writing", []
        ).append(perf_counter() - write_start)
        frame_id += 1

finally:
    cap.release()
    writer.release()
    executor.shutdown(wait=True)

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

with (AUDIT_DIR / "audit_measurements.csv").open("w", newline="", encoding="utf-8") as f:
    audit_writer = csv.writer(f)
    audit_writer.writerow(["frame_id", "time_seconds", "selected_class", "raw_depth_m",
                           "experimental_depth_m", "previous_class", "previous_state", "current_state",
                           "mask_iou", "same_target", "mask_pixels", "candidate_count", "view_bend"])
    audit_writer.writerows(audit_rows)

with (AUDIT_DIR / "audit_candidates.csv").open("w", newline="", encoding="utf-8") as f:
    audit_writer = csv.writer(f)
    audit_writer.writerow(["frame_id", "time_seconds", "candidate_index", "semantic_class", "raw_depth_m",
                           "experimental_depth_m", "mask_pixels", "x_min", "y_min", "x_max", "y_max",
                           "selected", "yolo_overlap_class_confidence_mask_fraction", "experimental_exclusion_reason", "unfiltered_selected"])
    audit_writer.writerows(candidate_rows)

with (AUDIT_DIR / "verification_attempts.csv").open("w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["trigger_frame", "trigger_time_s", "verification_frame", "verification_time_s",
                "previous_class", "fresh_class", "fresh_experimental_depth_m", "candidate_count",
                "max_unregistered_mask_iou", "overlapping_class", "overlapping_depth_m",
                "verification_status", "retained_sim_state", "inference_wall_seconds"])
    w.writerows(verification_rows)
with (AUDIT_DIR / "verification_triggers.csv").open("w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["frame_id", "time_seconds", "previous_state", "baseline_state", "previous_class", "current_class"])
    w.writerows(trigger_rows)
with (AUDIT_DIR / "spatial_verification.csv").open("w", newline="", encoding="utf-8") as f:
    w=csv.writer(f)
    w.writerow(["trigger_frame","trigger_time_s","verification_frame","verification_time_s",
                "previous_class","spatial_status","track_inliers","inlier_ratio","visible_fraction",
                "predicted_inside_fraction","registered_match_iou","matched_class","matched_inside_fraction",
                "fresh_experimental_depth_m","positive_image_exit","spatial_wall_seconds","inference_wall_seconds"])
    w.writerows(spatial_rows)
with (AUDIT_DIR / "spatial_event_summary.csv").open("w", newline="", encoding="utf-8") as f:
    w=csv.writer(f)
    w.writerow(["trigger_frame","trigger_time_s","attempts","positive_attempts","event_result"])
    for frame, checks in sorted(spatial_events.items()):
        outcome="IMAGE_CORRIDOR_RELEASE_CANDIDATE" if len(checks)==2 and all(checks) else "UNRESOLVED_RETAIN_RISK"
        w.writerow([frame,frame/fps,len(checks),sum(checks),outcome])
        print(f"V4 EVENT | {frame/fps:.3f}s | {outcome} | {sum(checks)}/{len(checks)} positive")
with (AUDIT_DIR / "tracking_comparison.csv").open("w", newline="", encoding="utf-8") as f:
    w=csv.writer(f)
    w.writerow(["trigger_frame","trigger_time_s","verification_frame","verification_time_s",
                "intermediate_frame_count","direct_status","direct_tracks","direct_inlier_ratio","direct_match_iou",
                "sequential_status","sequential_tracks","sequential_inlier_ratio","sequential_match_iou",
                "direct_spatial_wall_s","sequential_spatial_wall_s"])
    w.writerows(tracking_comparison)
print("TRACKING COMPARISON | Attempts:", len(tracking_comparison), "| SAVED:", AUDIT_DIR / "tracking_comparison.csv")
print("CORA-RM V4 | Triggers:", len(trigger_rows), "| Fresh verification attempts:", len(verification_rows))
print("V4 verification remains diagnostic; no automatic risk release. Left panel uses experimental filtered selection; right panel is integrated simulated recommendation.")
print("AUDIT COMPLETE:", AUDIT_DIR.resolve())
print("Diagnostic run only: timing includes image and audit output overhead.")
print("EXPERIMENT CSV:", csv_path)

print("TOTAL FRAMES:",frame_id)
print("VIDEO SAVED:",OUTPUT)
print("DYNAMIC AI DEPTH DASHBOARD COMPLETE")




if not integration_rows:
    raise RuntimeError("No integrated measurement samples")
with (AUDIT_DIR / "integrated_decisions.csv").open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(integration_rows[0]))
    w.writeheader()
    w.writerows(integration_rows)
print("\n=== INTEGRATED CORA DEMONSTRATION ===")
print("Measurements:", len(integration_rows))
print("Plant candidates experimentally excluded:", sum(r["experimental_excluded_plant_count"] for r in integration_rows))
print("Rock candidates experimentally excluded:", sum(r["experimental_excluded_rock_count"] for r in integration_rows))
print("Total debris candidates experimentally excluded:", sum(r["experimental_excluded_debris_count"] for r in integration_rows))
print("Measurements with changed nearest selection:", sum(r["filter_changed_selection"] for r in integration_rows))
print("Changed selections with no remaining candidate:", sum(r["filter_changed_selection"] and r["experimental_depth_m"] is None for r in integration_rows))
print("Vehicle-associated measurements:", sum(r['vehicle_supported_depth_m'] is not None for r in integration_rows))
print("In-range vehicle-associated measurements:", sum(r['vehicle_depth_status'] == 'ESTIMATE' for r in integration_rows))
print("Verification triggers:", len(trigger_rows), "| attempts:", len(verification_rows))
print("Main target estimates:", sum(r["focus_depth_m"] is not None for r in integration_rows))
print("Mean integrated measurement latency (s):", round(float(np.mean([r['latency_s'] for r in integration_rows])), 4))
print("Mean update interval (s):", round(float(np.mean([r['update_interval_s'] for r in integration_rows if r['update_interval_s'] is not None])), 4) if len(integration_rows)>1 else "N/A")
for d in ("CONTINUE", "REDUCE SPEED", "STOP"):
    print(d, sum(r['final_decision']==d for r in integration_rows))
print("Risk memory never auto-releases; may cause excessive restriction.")
print("Assumed speed only; no ground-truth safety, no real-time guarantee, no vehicle actuation.")
print("FINAL DEMO VIDEO:", Path(OUTPUT).resolve())
print("FINAL DECISION CSV:", (AUDIT_DIR / "integrated_decisions.csv").resolve())
print("INTEGRATED DEMO COMPLETE")
