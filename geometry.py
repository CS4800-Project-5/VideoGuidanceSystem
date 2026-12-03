"""Box geometry helpers and duplicate-box suppression. Pure NumPy, no ROS, no torch.

Why duplicate suppression is needed on top of YOLO's own NMS: NMS only removes a box when it
overlaps a better box by more than `iou` (IoU = intersection / union). When a person is partly
hidden, at the edge of the frame, or seen from above, YOLO often outputs a full-body box AND a
second box on part of the same person (upper body, legs). Those two boxes have a low IoU because
the part box is much smaller, so NMS keeps both, and the tracker then gives that person two IDs.

suppress_duplicates() catches those: a box that lies mostly INSIDE another box (intersection over
the smaller box's area, "IoS") is a duplicate if it lines up with the bigger box the way a body
part does, and, when depth is available, if it is at the same distance. Depth is what keeps two
real people apart: someone standing behind another person can be inside their box in the image,
but is clearly farther away.
"""

import numpy as np


def box_area(boxes):
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    return np.clip(boxes[:, 2] - boxes[:, 0], 0, None) * np.clip(boxes[:, 3] - boxes[:, 1], 0, None)


def intersections(a, b):
    """Intersection areas between every box in a (N x 4) and every box in b (M x 4)."""
    a = np.asarray(a, dtype=np.float32).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float32).reshape(-1, 4)
    iw = np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0])
    ih = np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1])
    return np.clip(iw, 0, None) * np.clip(ih, 0, None)


def iou_matrix(a, b):
    inter = intersections(a, b)
    union = box_area(a)[:, None] + box_area(b)[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)


def ios_matrix(a, b):
    """Intersection over the SMALLER of the two boxes: 1.0 when one box is fully inside the other."""
    inter = intersections(a, b)
    smaller = np.minimum(box_area(a)[:, None], box_area(b)[None, :])
    return np.where(smaller > 0, inter / np.maximum(smaller, 1e-9), 0.0)


def max_overlap(box, others):
    """Largest IoU between one box and a list of boxes (0 if there are none)."""
    if others is None or len(others) == 0:
        return 0.0
    return float(iou_matrix([box], others).max())


def torso_depth(depth, box, min_valid=10):
    """Distance in meters to a person, from a depth image in meters aligned with the color image.

    Median over the torso (middle half of the box's width, 20-60% of its height), which avoids the
    background between arms and legs. None if there is too little valid depth there (stereo depth
    has holes on plain surfaces and very close up).
    """
    if depth is None:
        return None
    rows, cols = depth.shape[:2]
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    c1, c2 = int(max(0, x1 + 0.25 * w)), int(min(cols, x2 - 0.25 * w + 1))
    r1, r2 = int(max(0, y1 + 0.2 * h)), int(min(rows, y1 + 0.6 * h + 1))
    if c2 <= c1 or r2 <= r1:
        return None
    values = depth[r1:r2, c1:c2]
    # Subsample big boxes: the median of ~2000 points is as good as of 50000, and much faster.
    step = max(1, int(np.sqrt(values.size / 2000)))
    values = values[::step, ::step]
    values = values[np.isfinite(values) & (values > 0)]
    if values.size < min_valid:
        return None
    return float(np.median(values))


def same_distance(d1, d2, abs_tol=0.5, rel_tol=0.15):
    """True if two distances (m) could be the same person; True when either is unknown."""
    if d1 is None or d2 is None:
        return True
    return abs(d1 - d2) <= max(abs_tol, rel_tol * max(d1, d2))


def suppress_duplicates(boxes, scores, depths=None, ios_thresh=0.75, iou_thresh=0.55):
    """Indices of the boxes to keep after removing duplicate boxes on the same person.

    boxes: N x 4 (x1, y1, x2, y2); scores: N confidences; depths: N distances in m (or None each).

    For every pair of boxes, the pair is a duplicate when
      * they overlap a lot (IoU >= iou_thresh) and are at the same distance, or
      * the smaller box lies mostly inside the bigger one (IoS >= ios_thresh), is at the same
        distance, and lines up with it like part of the same body: their centers are close
        horizontally, and they share the top or the bottom edge (upper-body or legs box). Without
        depth the IoS needed is higher, because depth can't rule out a person standing behind.

    Of a duplicate pair the more confident box is kept, unless the other box is the bigger one
    and nearly as confident (>= 80%): then the bigger box wins, because a full-body box tracks
    more steadily than a box that jumps between body parts.
    """
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    n = len(boxes)
    if n < 2:
        return np.arange(n)
    if depths is None:
        depths = [None] * n

    areas = box_area(boxes)
    iou = iou_matrix(boxes, boxes)
    ios = ios_matrix(boxes, boxes)
    w = boxes[:, 2] - boxes[:, 0]
    h = boxes[:, 3] - boxes[:, 1]
    cx = (boxes[:, 0] + boxes[:, 2]) / 2

    removed = np.zeros(n, dtype=bool)
    # Most confident first, so a chain of overlapping boxes resolves toward the best ones.
    order = np.argsort(-scores)
    for a_pos, i in enumerate(order):
        if removed[i]:
            continue
        for j in order[a_pos + 1:]:
            if removed[j] or removed[i]:
                continue
            if not same_distance(depths[i], depths[j]):
                continue
            have_depth = depths[i] is not None and depths[j] is not None
            duplicate = iou[i, j] >= iou_thresh
            if not duplicate:
                big, small = (i, j) if areas[i] >= areas[j] else (j, i)
                needed = ios_thresh if have_depth else max(ios_thresh, 0.85)
                if ios[i, j] >= needed:
                    centered = abs(cx[small] - cx[big]) <= 0.25 * w[big]
                    top = abs(boxes[small, 1] - boxes[big, 1]) <= 0.15 * h[big]
                    bottom = abs(boxes[small, 3] - boxes[big, 3]) <= 0.15 * h[big]
                    duplicate = centered and (top or bottom or have_depth)
            if not duplicate:
                continue
            # i is the more confident box. Keep the bigger one if it is nearly as confident.
            if areas[j] > areas[i] * 1.15 and scores[j] >= 0.8 * scores[i]:
                removed[i] = True
            else:
                removed[j] = True
    return np.flatnonzero(~removed)


def clip_box(box, width, height):
    x1, y1, x2, y2 = box
    return (max(0.0, min(float(x1), width - 1)), max(0.0, min(float(y1), height - 1)),
            max(0.0, min(float(x2), width)), max(0.0, min(float(y2), height)))
