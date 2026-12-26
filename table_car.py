"""table_car.py - draw a cartoon car on a real kitchen-table photo with Python.

Every picture in the video comes out of this file: run it and it draws the car
stroke by stroke with OpenCV, paints it with flood fill, drops a shadow under
it, and writes one JPEG per frame. ffmpeg then joins the frames.

    python3 table_car.py
"""

import cv2
import numpy as np
import json
import os
import inspect
import subprocess

# ---------------------------------------------------------------- settings
W, H = 1080, 1150          # size of the table view
FPS = 30                   # frames per second
PHOTO = "photos/p41196013.jpg"
OUTDIR = "out/draw"

# ------------------------------------------------------- the real table
photo = cv2.imread(PHOTO)
photo = cv2.resize(photo, (W, round(photo.shape[0] * W / photo.shape[1])),
                   interpolation=cv2.INTER_AREA)
photo = photo[photo.shape[0] - H:].copy()          # bottom slice: table only

ink = np.zeros((H, W), np.uint8)          # line layer
fillmask = np.zeros((H, W), np.uint8)     # where paint goes
tint = np.zeros((H, W, 3), np.uint8)      # what colour
shade = np.zeros((H, W), np.uint8)        # shadow layer

INK_COLOR = np.array([34, 30, 26], np.float32)      # dark brown-black (BGR)

timeline = []          # one entry per frame: which source line drew it
clock = 0.0

DRY = False            # preview mode: draw everything, keep the last frame
last = {}


# ------------------------------------------------------------- recording
def push(line, dt, frame=None):
    """save one frame and remember which line of this file produced it"""
    global clock
    img = compose() if frame is None else frame
    if DRY:
        last["img"] = img
        clock += dt
        return
    idx = len(timeline)
    cv2.imwrite(os.path.join(OUTDIR, "f%05d.jpg" % idx), img,
                [cv2.IMWRITE_JPEG_QUALITY, 92])
    timeline.append({"i": idx, "line": line, "t": round(clock, 4),
                     "dt": round(dt, 4)})
    clock += dt


def compose():
    """photo + shadow + paint + ink"""
    base = photo.astype(np.float32)
    if shade.any():
        base *= (1.0 - 0.42 * (shade.astype(np.float32) / 255.0))[..., None]

    if fillmask.any():
        a = (fillmask.astype(np.float32) / 255.0) * 0.80
        lum = (cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0)
        tex = (0.62 + 0.70 * lum)[..., None]
        coloured = np.clip(tint.astype(np.float32) * tex, 0, 255)
        base = base * (1 - a[..., None]) + coloured * a[..., None]

    if ink.any():
        ai = (cv2.GaussianBlur(ink, (3, 3), 0).astype(np.float32) / 255.0) * 0.92
        base = base * (1 - ai[..., None]) + INK_COLOR * ai[..., None]

    return np.clip(base, 0, 255).astype(np.uint8)


# ------------------------------------------------- the car, in flat coords
# the car lives in a 900 x 460 rectangle; QUAD says where that rectangle
# sits on the table, so the drawing follows the table's perspective.
QUAD = np.float32([[330, 585], [1015, 560], [1035, 935], [315, 965]])
SRC = np.float32([[0, 0], [900, 0], [900, 460], [0, 460]])
M = cv2.getPerspectiveTransform(SRC, QUAD)


def arc(cx, cy, r, a0, a1, n=30):
    """points along a circle, used for the wheel arches"""
    t = np.radians(np.linspace(a0, a1, n))
    return [(cx + r * np.cos(v), cy - r * np.sin(v)) for v in t]


def circle(cx, cy, r, n=44):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return [(cx + r * np.cos(v), cy + r * np.sin(v)) for v in t]


def proj(pts):
    """flat car coordinates -> pixels on the table"""
    p = np.float32(pts).reshape(-1, 1, 2)
    q = cv2.perspectiveTransform(p, M).reshape(-1, 2)
    return np.round(q).astype(np.int32)


def shaky(pts, amp=0.9, seed=1):
    """a little hand tremor so the lines don't look printed"""
    rng = np.random.default_rng(seed)
    p = np.float32(pts)
    dense = []
    for i in range(len(p) - 1):
        a, b = p[i], p[i + 1]
        n = max(2, int(np.linalg.norm(b - a) / 7))
        for k in range(n):
            dense.append(a + (b - a) * k / n)
    dense.append(p[-1])
    dense = np.float32(dense)
    dense += rng.normal(0, amp, dense.shape).astype(np.float32)
    return dense


# --------------------------------------------------------- draw a line
def stroke(pts, secs, width, seed=1, closed=False):
    """draw a polyline bit by bit, exactly like a hand would"""
    line = inspect.currentframe().f_back.f_lineno
    if closed:
        pts = list(pts) + [pts[0]]
    path = proj(shaky(pts, 0.9, seed))
    steps = max(2, int(secs * FPS))
    for i in range(1, steps + 1):
        k = max(2, int(len(path) * i / steps))
        cv2.polylines(ink, [path[:k]], False, 255, width, cv2.LINE_AA)
        push(line, 1.0 / FPS)


# --------------------------------------------------------- fill a shape
def flood(pts, colour_bgr, secs, seed_xy, line_width=8):
    """cv2.floodFill finds the inside of the shape we just drew,
    then the colour spreads over it"""
    line = inspect.currentframe().f_back.f_lineno
    poly = proj(pts)

    # 1. a picture that has our line on it, and nothing else
    walls = np.zeros((H, W), np.uint8)
    cv2.polylines(walls, [poly], True, 255, line_width, cv2.LINE_AA)

    # 2. flood fill from a seed point: it stops at the drawn lines
    seed = tuple(proj([seed_xy])[0])
    region = walls.copy()
    cv2.floodFill(region, None, seed, 128, 0, 0, 4)
    region = np.where(region == 128, 255, 0).astype(np.uint8)
    keep = np.zeros((H, W), np.uint8)
    cv2.fillPoly(keep, [poly], 255)          # never spill outside the shape
    region = cv2.bitwise_and(region, keep)

    # 3. spread the colour over that region, from the seed outwards
    far = np.full((H, W), 255, np.uint8)
    far[seed[1], seed[0]] = 0
    dist = cv2.distanceTransform(far, cv2.DIST_L2, 3)
    steps = max(2, int(secs * FPS))
    rmax = float(dist[region > 0].max()) if region.any() else 1.0
    for i in range(1, steps + 1):
        m = ((dist <= rmax * i / steps) & (region > 0))
        fillmask[m] = 255
        tint[m] = colour_bgr
        push(line, 1.0 / FPS)


def drop_shadow(where, size, secs):
    """a soft shadow under the car so it sits on the table"""
    line = inspect.currentframe().f_back.f_lineno
    shadow = np.zeros((H, W), np.uint8)
    cv2.ellipse(shadow, tuple(proj([where])[0]), size, -2, 0, 360, 255, -1)
    shadow = cv2.GaussianBlur(shadow, (0, 0), 24)
    steps = int(secs * FPS)
    for i in range(1, steps + 1):
        shade[:] = shadow * i / steps
        push(line, 1.0 / FPS)


def camera_move(secs, zoom):
    """a slow push-in on the finished drawing"""
    line = inspect.currentframe().f_back.f_lineno
    final = compose()
    steps = int(secs * FPS)
    for i in range(1, steps + 1):
        z = 1.0 + (zoom - 1.0) * i / steps
        m = cv2.getRotationMatrix2D((W / 2, H / 2), 0, z)
        m[0, 2] += -16 * i / steps
        m[1, 2] += 4 * i / steps
        push(line, 1.0 / FPS, cv2.warpAffine(final, m, (W, H),
                                             flags=cv2.INTER_LINEAR))


# =====================================================================
#  from here down: the drawing itself, one statement per line
# =====================================================================
ROOF = [(128, 176), (172, 140), (222, 96), (262, 74), (330, 64), (392, 66),
        (428, 78), (456, 104), (492, 148)]
BACK = [(128, 176), (86, 186), (48, 204), (30, 244), (26, 300), (30, 318),
        (46, 344), (76, 368), (96, 378)]
NOSE = [(492, 148), (540, 158), (640, 158), (760, 162), (824, 174),
        (858, 196), (878, 232), (882, 280), (872, 318), (852, 342), (804, 372)]
SILL = [(804, 372)] + arc(700, 352, 102, -15, 195) + [(596, 378), (304, 378)] \
       + arc(200, 352, 102, -15, 195) + [(96, 378)]
BODY = list(reversed(BACK)) + ROOF[1:] + NOSE[1:] + SILL[1:]
CABIN = [(128, 162), (170, 134), (218, 92), (262, 72), (330, 62), (392, 64),
         (430, 76), (458, 102), (492, 146), (500, 162)]
TYRE_R = circle(200, 352, 86)
TYRE_F = circle(700, 352, 86)
RIM_R = circle(200, 352, 44)
RIM_F = circle(700, 352, 44)
HUB_R = circle(200, 352, 15)
HUB_F = circle(700, 352, 15)
LIGHT_F = [(820, 190), (856, 206), (858, 236), (822, 224)]
LIGHT_B = [(30, 196), (58, 190), (60, 228), (32, 236)]

BLUE = (222, 108, 46)      # BGR
GLASS = (232, 226, 208)
TYRE = (34, 32, 32)
RIM = (148, 156, 168)
LAMP = (63, 210, 255)
RED = (58, 62, 226)


def draw():
    """the drawing, one statement per line"""

    stroke(BACK, 1.60, 6, seed=1)
    stroke(ROOF, 1.60, 6, seed=2)
    stroke(NOSE, 1.90, 6, seed=3)
    stroke(SILL, 2.40, 6, seed=4)
    stroke(CABIN, 1.50, 5, seed=5)
    stroke([(300, 66), (302, 160)], 0.50, 5, seed=6)
    stroke([(302, 162), (306, 348)], 0.60, 4, seed=7)
    stroke([(332, 214), (374, 212), (374, 230), (332, 232), (332, 214)], 0.50, 4, seed=8)
    stroke(TYRE_R, 1.10, 6, seed=9, closed=True)
    stroke(TYRE_F, 1.10, 6, seed=10, closed=True)
    stroke(RIM_R, 0.80, 4, seed=11, closed=True)
    stroke(RIM_F, 0.80, 4, seed=12, closed=True)
    stroke(HUB_R, 0.50, 3, seed=13, closed=True)
    stroke(HUB_F, 0.50, 3, seed=14, closed=True)
    stroke([(200, 316), (200, 388)], 0.40, 2, seed=23)
    stroke([(700, 316), (700, 388)], 0.40, 2, seed=25)
    stroke(LIGHT_F, 0.50, 4, seed=15, closed=True)
    stroke(LIGHT_B, 0.50, 4, seed=16, closed=True)

    flood(BODY, BLUE, 2.40, (620, 250))
    flood(CABIN, GLASS, 1.40, (360, 110))
    flood(TYRE_R, TYRE, 1.20, (200, 420))
    flood(TYRE_F, TYRE, 1.20, (700, 420))
    flood(RIM_R, RIM, 0.80, (200, 352))
    flood(RIM_F, RIM, 0.80, (700, 352))
    flood(LIGHT_F, LAMP, 0.60, (840, 214))
    flood(LIGHT_B, RED, 0.60, (44, 214))

    drop_shadow((450, 452), (430, 46), 1.40)
    camera_move(3.40, 1.07)

    return last.get("img", compose())


if __name__ == "__main__":
    os.makedirs(OUTDIR, exist_ok=True)
    if "--preview" in os.sys.argv:
        DRY = True
        cv2.imwrite("out/preview.jpg", draw())
        print("preview written")
    else:
        draw()
        with open(os.path.join(OUTDIR, "timeline.json"), "w") as f:
            json.dump(timeline, f)
        subprocess.run(["ffmpeg", "-y", "-framerate", str(FPS),
                        "-i", os.path.join(OUTDIR, "f%05d.jpg"),
                        "-c:v", "libx264", "-pix_fmt", "yuv420p",
                        "out/car_only.mp4"], check=True)
        print("frames:", len(timeline), "seconds:", round(clock, 2))
