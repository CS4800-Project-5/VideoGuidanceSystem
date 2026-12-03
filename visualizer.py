"""Operator display: draws people, IDs, distances, trails, a top-down view and status on the frame.

The same picture goes to the OpenCV window, the web dashboard (web_ui.py) and the
/perception/image_annotated topic. The frame is enlarged to `ui_height` (720 px by default) before
drawing, so labels stay sharp on the ZED's 640 x 360 images.

Keys in the OpenCV window: H help, P people list, T trails, D depth overlay, R top-down view,
S snapshot, F fullscreen, Q or Esc quit.
"""

import glob
import os
import time

import cv2
import numpy as np

# ---- Palette (BGR) --------------------------------------------------------------------------
def _hex(h):
    h = h.lstrip("#")
    return (int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16))


SLATE = _hex("#161D27")
FOG = _hex("#E7EDF3")
MUTED = _hex("#8D9BAD")
AMBER = _hex("#F2B544")
INK = _hex("#10151C")
# One color per person ID, chosen to stay apart from each other and readable over video.
ID_COLORS_HEX = ["#4FC3F7", "#FF8A65", "#AED581", "#CE93D8", "#FFD54F",
                 "#4DB6AC", "#F48FB1", "#9FA8DA", "#E6EE9C", "#FFB74D"]
ID_COLORS = [_hex(h) for h in ID_COLORS_HEX]


def color_for(person_id):
    return ID_COLORS[(int(person_id) - 1) % len(ID_COLORS)]


def color_hex_for(person_id):
    return ID_COLORS_HEX[(int(person_id) - 1) % len(ID_COLORS_HEX)]


# ---- Text -----------------------------------------------------------------------------------
def _find_font(bold):
    names = (["DejaVuSansCondensed-Bold.ttf", "DejaVuSans-Bold.ttf", "Ubuntu-B.ttf", "Arial Bold.ttf"]
             if bold else ["DejaVuSansCondensed.ttf", "DejaVuSans.ttf", "Ubuntu-R.ttf", "Arial.ttf"])
    roots = ["/usr/share/fonts", "/usr/local/share/fonts", os.path.expanduser("~/.fonts"),
             os.path.expanduser("~/.config/Ultralytics"), "/Library/Fonts", "C:/Windows/Fonts"]
    for name in names:
        for root in roots:
            hits = glob.glob(os.path.join(root, "**", name), recursive=True)
            if hits:
                return hits[0]
    return None


class Text:
    """Queues text and draws it all in one Pillow pass (smooth TrueType text); falls back to
    OpenCV's built-in font if Pillow or a TrueType font is missing."""

    def __init__(self):
        self.items = []
        self.fonts = {}
        try:
            from PIL import Image, ImageDraw, ImageFont
            self.pil = (Image, ImageDraw, ImageFont)
            self.paths = {True: _find_font(True), False: _find_font(False)}
            if not self.paths[False]:
                self.pil = None
        except Exception:
            self.pil = None

    def _font(self, size, bold):
        key = (int(size), bool(bold))
        if key not in self.fonts:
            path = self.paths[bold] or self.paths[False]
            self.fonts[key] = self.pil[2].truetype(path, key[0])
        return self.fonts[key]

    def size(self, s, size, bold=False):
        if self.pil:
            l, t, r, b = self._font(size, bold).getbbox(s)
            return r - l, int(size * 0.78)
        (w, h), _ = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, size / 30, 2 if bold else 1)
        return w, h

    def add(self, xy, s, size, color, bold=False):
        """xy = left, baseline-ish top of the capital letters."""
        self.items.append((int(xy[0]), int(xy[1]), s, size, color, bold))

    def flush(self, img):
        if not self.items:
            return img
        if self.pil:
            Image, ImageDraw, _ = self.pil
            pil = Image.fromarray(img[:, :, ::-1])
            draw = ImageDraw.Draw(pil)
            for x, y, s, size, color, bold in self.items:
                font = self._font(size, bold)
                top = font.getbbox("H")[1]
                draw.text((x, y - top), s, font=font, fill=(color[2], color[1], color[0]))
            img = np.ascontiguousarray(np.asarray(pil)[:, :, ::-1])
        else:
            for x, y, s, size, color, bold in self.items:
                h = int(size * 0.78)
                cv2.putText(img, s, (x, y + h), cv2.FONT_HERSHEY_SIMPLEX, size / 30, color,
                            2 if bold else 1, cv2.LINE_AA)
        self.items = []
        return img


def _panel(img, x1, y1, x2, y2, alpha=0.78, color=SLATE):
    x1, y1 = max(0, int(x1)), max(0, int(y1))
    x2, y2 = min(img.shape[1], int(x2)), min(img.shape[0], int(y2))
    if x2 <= x1 or y2 <= y1:
        return
    roi = img[y1:y2, x1:x2]
    roi[:] = (roi * (1 - alpha) + np.array(color, np.float32) * alpha).astype(np.uint8)


def _brackets(img, box, color, thickness, frac=0.22):
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    L = int(max(6, frac * min(x2 - x1, y2 - y1)))
    for (x, y, dx, dy) in ((x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)):
        cv2.line(img, (x, y), (x + dx * L, y), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x, y), (x, y + dy * L), color, thickness, cv2.LINE_AA)


def _dashed_rect(img, box, color, thickness=1, dash=8):
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    for (a, b) in (((x1, y1), (x2, y1)), ((x2, y1), (x2, y2)), ((x2, y2), (x1, y2)), ((x1, y2), (x1, y1))):
        length = int(np.hypot(b[0] - a[0], b[1] - a[1]))
        for s in range(0, length, dash * 2):
            e = min(length, s + dash)
            p = (int(a[0] + (b[0] - a[0]) * s / max(length, 1)), int(a[1] + (b[1] - a[1]) * s / max(length, 1)))
            q = (int(a[0] + (b[0] - a[0]) * e / max(length, 1)), int(a[1] + (b[1] - a[1]) * e / max(length, 1)))
            cv2.line(img, p, q, color, thickness, cv2.LINE_AA)


def colorize_depth(depth, near=0.3, far=8.0):
    valid = np.isfinite(depth) & (depth > 0)
    norm = np.clip((np.nan_to_num(depth, nan=far) - near) / (far - near), 0, 1)
    colored = cv2.applyColorMap((255 * (1 - norm)).astype(np.uint8), cv2.COLORMAP_TURBO)
    colored[~valid] = 0
    return colored, valid


class Overlay:
    def __init__(self, ui_height=720):
        self.ui_height = int(ui_height)
        self.text = Text()
        self.show_panel = True
        self.show_trails = True
        self.show_depth = False
        self.show_radar = True
        self.show_help = False
        self.flash_until = 0.0
        self.flash_text = ""

    def flash(self, message, seconds=2.0):
        self.flash_text, self.flash_until = message, time.monotonic() + seconds

    def handle_key(self, key):
        """Returns 'quit', 'snapshot', 'fullscreen' or None."""
        if key < 0:
            return None
        k = chr(key & 0xFF).lower() if (key & 0xFF) < 128 else ""
        if k == "q" or (key & 0xFF) == 27:
            return "quit"
        toggles = {"p": "show_panel", "t": "show_trails", "d": "show_depth", "r": "show_radar", "h": "show_help"}
        if k in toggles:
            setattr(self, toggles[k], not getattr(self, toggles[k]))
            return None
        if k == "s":
            return "snapshot"
        if k == "f":
            return "fullscreen"
        return None

    # ------------------------------------------------------------------------------------------
    def render(self, frame, result=None, info=None, depth=None):
        """frame: BGR camera image; result: pipeline.FrameResult; info: dict with fps, latency_ms,
        known, backend, roster, recording, camera_ok, title. Returns the annotated BGR image."""
        info = info or {}
        h0, w0 = frame.shape[:2]
        scale = self.ui_height / h0 if h0 < self.ui_height else 1.0
        img = cv2.resize(frame, (int(w0 * scale), int(h0 * scale)), interpolation=cv2.INTER_LINEAR) \
            if scale != 1.0 else frame.copy()
        H, W = img.shape[:2]
        u = H / 720.0        # UI unit: 1 at 720 px tall
        T = self.text

        if self.show_depth and depth is not None and depth.shape[:2] == (h0, w0):
            colored, valid = colorize_depth(depth)
            if scale != 1.0:
                colored = cv2.resize(colored, (W, H), interpolation=cv2.INTER_NEAREST)
                valid = cv2.resize(valid.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
            img[valid] = (img[valid] * 0.45 + colored[valid] * 0.55).astype(np.uint8)

        people = result.people if result is not None else []
        pending = result.pending if result is not None else []
        S = lambda b: tuple(v * scale for v in b)   # noqa: E731

        # Tracks being confirmed: dashed amber outline, no ID yet.
        for box, progress in pending:
            b = S(box)
            _dashed_rect(img, b, AMBER, max(1, int(1.5 * u)), dash=int(7 * u))

        # Trails under the boxes.
        if self.show_trails:
            for p in people:
                pts = [(int(x * scale), int(y * scale)) for x, y in p.trail]
                c = color_for(p.person_id)
                for i in range(1, len(pts)):
                    t = i / len(pts)
                    cv2.line(img, pts[i - 1], pts[i], c, max(1, int((1 + 3 * t) * u)), cv2.LINE_AA)

        # People. Tags are placed so they don't cover each other (people standing close).
        placed = []
        for p in sorted(people, key=lambda q: q.box[1]):
            c = color_for(p.person_id)
            b = S(p.box)
            x1, y1, x2, y2 = (int(round(v)) for v in b)
            thin = img.copy()
            cv2.rectangle(thin, (x1, y1), (x2, y2), c, max(1, int(1 * u)), cv2.LINE_AA)
            cv2.addWeighted(thin, 0.55, img, 0.45, 0, img)
            _brackets(img, b, c, max(2, int(3 * u)))

            id_txt = str(p.person_id)
            sub = f"{p.distance:.1f} m" if p.distance is not None else f"{p.confidence * 100:.0f}%"
            big, small = int(22 * u), int(14 * u)
            wid, hid = T.size(id_txt, big, True)
            wsub, _ = T.size(sub, small)
            pad = int(6 * u)
            badge_w = T.size(p.badge, int(13 * u))[0] + 2 * pad if p.badge else 0
            tw = pad + wid + pad + wsub + pad + badge_w
            th = hid + 2 * pad
            tx = min(max(0, x1), W - tw)
            ty = y1 - th - int(3 * u)
            if ty < int(34 * u):
                ty = y1 + int(3 * u)   # no room above (top strip): put the tag inside the box
            for _ in range(6):
                hit = next((r for r in placed if tx < r[2] and tx + tw > r[0] and ty < r[3] and ty + th > r[1]), None)
                if hit is None:
                    break
                ty = hit[1] - th - int(2 * u) if hit[1] - th - int(2 * u) > int(34 * u) else hit[3] + int(2 * u)
            placed.append((tx, ty, tx + tw, ty + th))
            cv2.rectangle(img, (tx, ty), (tx + pad + wid + pad, ty + th), c, -1)
            _panel(img, tx + pad + wid + pad, ty, tx + tw, ty + th, 0.82)
            T.add((tx + pad, ty + pad), id_txt, big, INK, True)
            base = ty + pad + (hid - int(small * 0.78))
            T.add((tx + 2 * pad + wid + pad, base), sub, small, FOG)
            if p.badge:   # e.g. "re-ID 0.82", in the person's color, right after the distance
                T.add((tx + tw - badge_w + pad // 2, base), p.badge, int(13 * u), c, True)

        self._top_strip(img, info, people, pending, u)
        # The people list is for the OpenCV window; the web dashboard has its own, beside the video.
        if self.show_panel and info.get("roster") and info.get("show_keys", True):
            self._roster(img, info["roster"], u)
        if self.show_radar and any(p.position is not None for p in people):
            self._radar(img, people, u)
        self._footer(img, info, u)
        return T.flush(img)

    def _top_strip(self, img, info, people, pending, u):
        T, W = self.text, img.shape[1]
        bar = int(34 * u)
        _panel(img, 0, 0, W, bar, 0.8)
        y = int(10 * u)
        x = int(12 * u)
        ok = info.get("camera_ok", True)
        cv2.circle(img, (x + int(5 * u), y + int(7 * u)), int(5 * u), (124, 214, 120) if ok else (90, 90, 230),
                   -1, cv2.LINE_AA)
        x += int(18 * u)
        n = len(people)
        s = f"{n} {'person' if n == 1 else 'people'} in view"
        T.add((x, y), s, int(17 * u), FOG, True)
        x += T.size(s, int(17 * u), True)[0] + int(16 * u)
        if info.get("known") is not None:
            s = f"{info['known']} remembered"
            T.add((x, y + int(2 * u)), s, int(15 * u), MUTED)
            x += T.size(s, int(15 * u))[0] + int(16 * u)
        if pending:
            s = f"{len(pending)} confirming"
            T.add((x, y + int(2 * u)), s, int(15 * u), AMBER)

        right = []
        if info.get("recording"):
            right.append(("REC", (80, 80, 235), True))
        if info.get("backend"):
            right.append((info["backend"], MUTED, False))
        if info.get("latency_ms") is not None:
            right.append((f"{info['latency_ms']:.0f} ms", FOG, False))
        if info.get("fps") is not None:
            right.append((f"{info['fps']:.1f} fps", FOG, True))
        xr = W - int(12 * u)
        for s, c, bold in reversed(right):
            sz = int(15 * u)
            xr -= T.size(s, sz, bold)[0]
            T.add((xr, y + int(2 * u)), s, sz, c, bold)
            xr -= int(16 * u)

    def _roster(self, img, roster, u):
        T, W = self.text, img.shape[1]
        # Everyone in view, then the few most recently seen (the full list would cover the video).
        visible = [r for r in roster if r[1]]
        rows = (visible + [r for r in roster if not r[1]][:max(0, 3 - len(visible) // 3)])[:9]
        pw = int(200 * u)
        rh = int(28 * u)
        top = int(44 * u)
        x0 = W - pw - int(10 * u)
        _panel(img, x0, top, x0 + pw, top + int(34 * u) + rh * len(rows), 0.78)
        T.add((x0 + int(12 * u), top + int(11 * u)), "People", int(15 * u), FOG, True)
        y = top + int(34 * u)
        for pid, shown, ago, dist, how in rows:
            visible = shown
            c = color_for(pid)
            cx, cy = x0 + int(20 * u), y + rh // 2 - int(2 * u)
            if visible:
                cv2.circle(img, (cx, cy), int(7 * u), c, -1, cv2.LINE_AA)
            else:
                cv2.circle(img, (cx, cy), int(7 * u), c, max(1, int(2 * u)), cv2.LINE_AA)
            T.add((x0 + int(36 * u), y + int(4 * u)), f"ID {pid}", int(15 * u), FOG if visible else MUTED, True)
            if visible:
                status = f"{dist:.1f} m" if dist is not None else HOW_LABEL.get(how, "in view")
            else:
                status = _ago(ago)
            sw = T.size(status, int(14 * u))[0]
            T.add((x0 + pw - int(12 * u) - sw, y + int(5 * u)), status, int(14 * u), FOG if visible else MUTED)
            y += rh

    def _radar(self, img, people, u):
        """Top-down view: camera at the bottom, people placed by their x (sideways) and z (ahead)."""
        T, H = self.text, img.shape[0]
        size = int(190 * u)
        x0, y0 = int(10 * u), H - size - int(36 * u)
        _panel(img, x0, y0, x0 + size, y0 + size, 0.8)
        far = max((p.position[2] for p in people if p.position is not None), default=0)
        step = 2 if far <= 7 else 4 if far <= 15 else 10
        max_range = step * 4
        canvas = img[y0:y0 + size, x0:x0 + size]   # drawing is clipped to the panel
        cam = (size // 2, size - int(14 * u))
        r_px = size - int(34 * u)
        grid = (78, 88, 100)
        for k in range(1, 5):
            r = int(r_px * k / 4)
            cv2.ellipse(canvas, cam, (r, r), 0, 180 + 35, 360 - 35, grid, 1, cv2.LINE_AA)
            ang = np.deg2rad(35)
            if cam[0] + int(r * np.cos(ang)) + int(16 * u) > size:
                continue
            T.add((x0 + cam[0] + int(r * np.cos(ang)) + int(3 * u), y0 + cam[1] - int(r * np.sin(ang)) - int(4 * u)),
                  f"{k * step}", int(11 * u), MUTED)
        for sign in (-1, 1):   # about the ZED's horizontal field of view (~110 degrees)
            ang = np.deg2rad(90 - sign * 55)
            cv2.line(canvas, cam, (int(cam[0] + np.cos(ang) * r_px), int(cam[1] - np.sin(ang) * r_px)),
                     grid, 1, cv2.LINE_AA)
        cv2.circle(canvas, cam, int(4 * u), FOG, -1, cv2.LINE_AA)
        T.add((x0 + int(10 * u), y0 + int(9 * u)), "Top view (m)", int(12 * u), MUTED)
        for p in people:
            if p.position is None:
                continue
            x, _, z = p.position
            px = int(np.clip(cam[0] + x / max_range * r_px, 8 * u, size - 8 * u))
            py = int(np.clip(cam[1] - z / max_range * r_px, 24 * u, size - 8 * u))
            c = color_for(p.person_id)
            cv2.circle(canvas, (px, py), int(8 * u), c, -1, cv2.LINE_AA)
            label = str(p.person_id)
            lw = T.size(label, int(11 * u), True)[0]
            T.add((x0 + px - lw // 2, y0 + py - int(4 * u)), label, int(11 * u), INK, True)

    def _footer(self, img, info, u):
        T, H, W = self.text, img.shape[0], img.shape[1]
        if time.monotonic() < self.flash_until:
            s = self.flash_text
            sw, sh = T.size(s, int(16 * u), True)
            x = (W - sw) // 2
            _panel(img, x - int(14 * u), int(48 * u), x + sw + int(14 * u), int(48 * u) + sh + int(20 * u), 0.88)
            T.add((x, int(58 * u)), s, int(16 * u), FOG, True)
        if not info.get("show_keys", True):
            return
        if self.show_help:
            lines = ["H  hide this help", "P  people list", "T  trails", "D  depth overlay",
                     "R  top-down view", "S  save snapshot", "F  fullscreen", "Q  quit"]
            lh = int(22 * u)
            pw, ph = int(190 * u), lh * len(lines) + int(20 * u)
            x0, y0 = (W - pw) // 2, (H - ph) // 2
            _panel(img, x0, y0, x0 + pw, y0 + ph, 0.9)
            for i, line in enumerate(lines):
                T.add((x0 + int(16 * u), y0 + int(12 * u) + i * lh), line, int(15 * u), FOG)
        else:
            s = "H for keys"
            sw = T.size(s, int(13 * u))[0]
            T.add((W - sw - int(12 * u), H - int(22 * u)), s, int(13 * u), MUTED)


# How a person in view was identified, for lists (when there is no distance to show).
HOW_LABEL = {"new": "first seen", "reidentified": "recognized", "late": "recognized",
             "nearby": "re-acquired", "tracker": "tracked"}


def _ago(seconds):
    if seconds < 60:
        return f"seen {seconds:.0f} s ago"
    if seconds < 3600:
        return f"seen {seconds / 60:.0f} min ago"
    return f"seen {seconds / 3600:.1f} h ago"
