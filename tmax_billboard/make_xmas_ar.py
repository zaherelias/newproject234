"""TMAX Energy Drink - Christmas billboard (Arabic), 6 m x 3 m landscape.

Concept "اشحن طاقة": the real TMAX can wearing a Santa hat (left) charges the
party - a gold/blue energy stream flows from the can over a crowd of dancing
silhouettes. Festive blue background with silver and gold streamers, sparkles
and outline stars on a black stage floor.

Copy (Cairo):  إشحن طاقة  /  ميلاد مجيد

Usage: python3 make_xmas_ar.py [scale]     (scale 1 -> 3600 x 1800 px)
"""
import math
import os
import random
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
S = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
W, H = int(3600 * S), int(1800 * S)
FLOOR = int(0.915 * H)                       # top of the black stage floor
rng = random.Random(21)

GOLD_A = np.array([255, 216, 112.])
GOLD_B = np.array([184, 124, 34.])
SILVER = np.array([214, 220, 232.])
BLUE_LT = np.array([80, 165, 255.])
CAIRO = os.path.join(HERE, "fonts", "Cairo-Variable.ttf")
LOGO = Image.open(os.path.join(HERE, "tmax_logo_mask.png")).convert("L")


def s(v):
    return int(round(v * S))


def blur(img, r):
    return img.filter(ImageFilter.GaussianBlur(r * S)) if r else img


def arr(img):
    return np.array(img, float) / 255.0


def add(base, layer, color, k=1.0):
    return base + arr(layer)[..., None] * np.asarray(color, float) * k


def over(base, layer, color, k=1.0):
    a = arr(layer)[..., None] * k
    return base * (1 - a) + np.asarray(color, float) * a


def gold_fill(mask, top, bot, bands=2.2):
    w, h = mask.size
    t = np.clip((np.arange(h)[:, None] - top) / max(bot - top, 1), 0, 1)
    t = 0.5 - 0.5 * np.cos(t * math.pi * bands)
    col = np.broadcast_to(GOLD_A * (1 - t[..., None]) + GOLD_B * t[..., None], (h, w, 3))
    return Image.fromarray(np.dstack([col, np.array(mask)]).astype(np.uint8), "RGBA")


def cairo(px, weight):
    f = ImageFont.truetype(CAIRO, int(px))
    f.set_variation_by_axes([weight, 0])
    return f


def ar_mask(text, px, weight, right, top):
    """Full-canvas L mask of right-aligned Arabic text (Cairo), seams closed."""
    k = 2
    f = cairo(px * k * S, weight)
    tmp = Image.new("L", (W * k, int(px * k * S * 2.2)), 0)
    ImageDraw.Draw(tmp).text((right * k, 0), text, font=f, fill=255, anchor="ra",
                             direction="rtl", language="ar")
    tmp = tmp.filter(ImageFilter.MaxFilter(3))             # close hairline joins
    tmp = tmp.resize((W, tmp.size[1] // k), Image.LANCZOS)
    bb = tmp.getbbox()
    m = Image.new("L", (W, H), 0)
    m.paste(tmp.crop((0, bb[1], W, bb[3])), (0, top))
    return m, (bb[0], top, bb[2], top + bb[3] - bb[1])


yy, xx = np.mgrid[0:H, 0:W]

# ============================ background ===================================
cx0, cy0 = 0.52 * W, 0.5 * H
r = np.sqrt(((xx - cx0) / (0.62 * W)) ** 2 + ((yy - cy0) / (0.75 * H)) ** 2)
t = np.clip(r, 0, 1)[..., None]
bg = (np.array([55, 160, 245.]) * (1 - t) ** 2.2 + np.array([12, 70, 170.]) * (1 - (1 - t) ** 2.2) * (1 - t)
      + np.array([4, 22, 70.]) * t)
# soft light rays from the centre
ang = np.arctan2(yy - cy0, xx - cx0)
rays = (0.5 + 0.5 * np.cos(ang * 14)) ** 6 * np.clip(1 - r, 0, 1) ** 1.5
bg += rays[..., None] * np.array([20, 50, 90.]) * 0.6

# tiny dots / snow
L = Image.new("L", (W, H), 0)
d = ImageDraw.Draw(L)
for _ in range(int(1400 * S * S)):
    x, y = rng.uniform(0, W), rng.uniform(0, FLOOR)
    rr = rng.uniform(1.0, 3.2) * S
    d.ellipse([x - rr, y - rr, x + rr, y + rr], fill=rng.randint(110, 230))
bg = add(bg, blur(L, 0.6), np.array([235, 245, 255.]), 0.85)


def star_pts(cx, cy, R, rin, n=5, rot=-90):
    pts = []
    for i in range(2 * n):
        a = math.radians(rot + i * 180 / n)
        rr = R if i % 2 == 0 else rin
        pts.append((cx + rr * math.cos(a), cy + rr * math.sin(a)))
    return pts


# outline stars (silver + blue), behind everything else
Ls, Lb = Image.new("L", (W, H), 0), Image.new("L", (W, H), 0)
ds, db = ImageDraw.Draw(Ls), ImageDraw.Draw(Lb)
for _ in range(26):
    x, y = rng.uniform(0.02 * W, 0.98 * W), rng.uniform(0.03 * H, 0.85 * H)
    R = rng.uniform(45, 170) * S
    (ds if rng.random() < 0.6 else db).line(
        star_pts(x, y, R, R * 0.45, rot=rng.uniform(-110, -70)) + [star_pts(x, y, R, R * 0.45)[0]],
        fill=255, width=max(2, s(rng.uniform(3, 6))), joint="curve")
bg = over(bg, blur(Ls, 0.7), SILVER * 0.9, 0.75)
bg = over(bg, blur(Lb, 0.7), np.array([60, 140, 240.]), 0.8)

# sparkles: 4-point twinkles with glow
Lsp = Image.new("L", (W, H), 0)
dsp = ImageDraw.Draw(Lsp)
for _ in range(70):
    x, y = rng.uniform(0, W), rng.uniform(0.02 * H, 0.86 * H)
    R = rng.uniform(14, 85) * S
    dsp.polygon(star_pts(x, y, R, R * 0.09, n=4, rot=-90), fill=255)
    dsp.polygon(star_pts(x, y, R * 0.45, R * 0.07, n=4, rot=-45), fill=255)
bg = add(bg, blur(Lsp, 10), np.array([150, 200, 255.]), 0.8)
bg = over(bg, blur(Lsp, 0.6), np.array([255, 255, 255.]), 1.0)


# ============================ streamers ====================================
def streamers(img_rgb):
    """Twisting silver and gold ribbons hanging from the top edge."""
    k = 2
    lay = Image.new("RGBA", (W * k, H * k), (0, 0, 0, 0))
    dl = ImageDraw.Draw(lay)
    for i in range(18):
        x0 = (i + rng.uniform(-0.3, 0.3)) / 17 * W
        length = rng.uniform(0.35, 0.92) * H
        if x0 > 0.55 * W:                                  # keep the headline area clean
            length = rng.uniform(0.05, 0.1) * H
        A = rng.uniform(25, 95) * S
        lam = rng.uniform(170, 330) * S
        ph = rng.uniform(0, 6.28)
        drift = rng.uniform(-0.12, 0.12)
        wid = rng.uniform(12, 24) * S
        gold = rng.random() < 0.35
        base = (GOLD_A * 0.9 + GOLD_B * 0.1) if gold else SILVER
        prev = None
        y = -20 * S
        while y < length:
            x = x0 + A * math.sin(2 * math.pi * y / lam + ph) + drift * y
            tw = math.cos(2 * math.pi * y / (lam * 0.55) + ph * 1.7)
            dx = A * 2 * math.pi / lam * math.cos(2 * math.pi * y / lam + ph) + drift
            nlen = math.hypot(1, dx)
            nx, ny = 1 / nlen, -dx / nlen
            hw = wid * (0.18 + 0.82 * abs(tw)) / 2
            p1 = (x + nx * hw, y + ny * hw)
            p2 = (x - nx * hw, y - ny * hw)
            if prev:
                shade = 0.55 + 0.45 * tw if tw > 0 else 0.42 + 0.35 * -tw
                hi = max(0.0, tw) ** 8 * 70
                c = np.clip(base * shade + hi, 0, 255).astype(int)
                fade = int(255 * min(1, (length - y) / (60 * S)))
                dl.polygon([(p * k) for pt in (prev[0], prev[1], p2, p1) for p in pt][:0] or
                           [(prev[0][0] * k, prev[0][1] * k), (prev[1][0] * k, prev[1][1] * k),
                            (p2[0] * k, p2[1] * k), (p1[0] * k, p1[1] * k)],
                           fill=(int(c[0]), int(c[1]), int(c[2]), fade))
            prev = (p1, p2)
            y += 3 * S
    lay = lay.resize((W, H), Image.LANCZOS)
    sh = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    sh.putalpha(blur(lay.getchannel("A"), 6).point(lambda v: int(v * 0.35)))
    img_rgb.alpha_composite(sh, (s(8), s(10)))
    img_rgb.alpha_composite(lay)


canvas = Image.fromarray(np.clip(bg, 0, 255).astype(np.uint8)).convert("RGBA")
streamers(canvas)


# ============================ the can + Santa hat ==========================
CAN = Image.open(os.path.join(HERE, "tmax_can_full.png")).convert("RGBA")    # complete can (see complete_can.py)
HAT = Image.open(os.path.join(HERE, "santa_hat.png")).convert("RGBA")         # supplied hat (see extract_hat.py)
TILT = 12


def can_with_hat(length):
    can = CAN.resize((int(CAN.size[0] * length / CAN.size[1]), length), Image.LANCZOS)
    cw = can.size[0]
    lid_top = int(np.nonzero(np.array(can.getchannel("A"))[:, cw // 2] > 128)[0].min())
    hw = int(cw * 1.62)                                   # brim ~1.2x the can width
    hat = HAT.resize((hw, int(HAT.size[1] * hw / HAT.size[0])), Image.LANCZOS)
    bx, by = int(hw * 0.375), int(hat.size[1] * 0.70)     # brim centre-bottom inside the hat
    ax, ay = cw // 2, lid_top + int(cw * 0.16)            # where it sits on the can
    pad_l, pad_t = max(0, bx - ax), max(0, by - ay)
    comp = Image.new("RGBA", (pad_l + max(cw, hw - bx + ax) + s(20), pad_t + can.size[1] + s(20)), (0, 0, 0, 0))
    comp.alpha_composite(can, (pad_l, pad_t))
    comp.alpha_composite(hat, (pad_l + ax - bx, pad_t + ay - by))
    comp = comp.rotate(-TILT, resample=Image.BICUBIC, expand=True)
    return comp.crop(comp.getbbox())


AVAIL = FLOOR - s(70) - s(35)            # whole can visible, floating above the stage
comp = can_with_hat(s(1200))
comp = can_with_hat(int(s(1200) * AVAIL / comp.size[1]))
can_x = s(120)
can_y = FLOOR - s(70) - comp.size[1]
print("can comp", comp.size, can_y)

# halo + energy stream behind the can
halo = Image.new("L", (W, H), 0)
ImageDraw.Draw(halo).ellipse([can_x, can_y + comp.size[1] * 0.2, can_x + comp.size[0], FLOOR], fill=255)
cv = np.array(canvas, float)
cv[..., :3] = add(cv[..., :3], blur(halo, 110), BLUE_LT, 0.55)

stream = Image.new("L", (W, H), 0)
dst = ImageDraw.Draw(stream)
x_start, x_end = can_x + comp.size[0] * 0.72, 0.5 * W
for kk in range(7):
    for i in range(260):
        u = i / 259
        x = x_start + u * (x_end - x_start)
        y = (0.60 * H - u * 0.23 * H - math.sin(u * math.pi) * 0.06 * H
             + s(28) * math.sin(u * 9 + kk * 0.6) + (kk - 3) * s(10) * (1 - 0.5 * u))
        rr = s(4.2) * (1 - 0.45 * u) + s(0.8)
        dst.ellipse([x - rr, y - rr, x + rr, y + rr], fill=int(255 * (1 - 0.35 * u)))
for _ in range(70):           # sparks thrown off the energy stream
    u = rng.random()
    x = x_start + u * (x_end - x_start) + rng.uniform(-40, 40) * S
    y = 0.60 * H - u * 0.23 * H - math.sin(u * math.pi) * 0.06 * H + rng.uniform(-90, 90) * S
    R = rng.uniform(6, 22) * S
    dst.polygon(star_pts(x, y, R, R * 0.12, n=4), fill=255)
cv[..., :3] = add(cv[..., :3], blur(stream, 9), GOLD_A, 0.55)
cv[..., :3] = over(cv[..., :3], stream, np.array([255, 228, 150.]), 0.95)
canvas = Image.fromarray(np.clip(cv, 0, 255).astype(np.uint8), "RGBA")
canvas.alpha_composite(comp, (can_x, can_y))


# ============================ dancing silhouettes ==========================
# real-person dancer silhouettes (see extract_dancers.py), split into individuals
strip = Image.open(os.path.join(HERE, "dancers_silhouettes.png"))
from scipy import ndimage
sa = np.array(strip.getchannel("A")) > 20
lab, n = ndimage.label(sa, structure=np.ones((3, 3)))
areas = ndimage.sum(sa, lab, range(1, n + 1))
big = [i + 1 for i in np.argsort(-areas)[:7]]
cents = {i: ndimage.center_of_mass(sa, lab, i)[1] for i in range(1, n + 1)}
owner = {i: min(big, key=lambda b: abs(cents[b] - cents[i])) for i in range(1, n + 1)}
sal = np.array(strip.getchannel("A"))
people = []
for b in sorted(big, key=lambda b: cents[b]):
    keep = np.isin(lab, [i for i in owner if owner[i] == b])
    keep = ndimage.binary_dilation(keep, iterations=2)
    p = strip.copy()
    p.putalpha(Image.fromarray(np.where(keep, sal, 0).astype(np.uint8)))
    people.append(p)
people = [p.crop(p.getbbox()) for p in people]
print("dancers:", len(people))
# feet on the floor line, spread right of the can (heights in fraction of H)
SLOTS = [(0.385, 0.43), (0.475, 0.45), (0.562, 0.43), (0.648, 0.36), (0.738, 0.42), (0.832, 0.42), (0.925, 0.43)]
base_h = max(p.size[1] for p in people)
print([p.size for p in people])
for p, (fx, fh) in zip(people, SLOTS):
    sc = fh * H / base_h
    pr = p.resize((max(1, int(p.size[0] * sc)), max(1, int(p.size[1] * sc))), Image.LANCZOS)
    feet = FLOOR + s(4)
    if p is people[3]:                    # the jumper stays in the air
        feet -= int(0.05 * H)
    canvas.alpha_composite(pr, (int(fx * W - pr.size[0] / 2), feet - pr.size[1]))

# ============================ stage floor ==================================
cv = np.array(canvas, float)
floor = (yy >= FLOOR)[..., None]
cv[..., :3] = np.where(floor, np.array([3, 5, 12.]), cv[..., :3])
glowline = np.exp(-((yy - FLOOR) / (6 * S)) ** 2) * np.clip(1 - np.abs(xx - 0.55 * W) / (0.6 * W), 0, 1)
cv[..., :3] += glowline[..., None] * np.array([40, 120, 255.]) * 0.9
pool = np.exp(-(((xx - (can_x + comp.size[0] * 0.42)) / (comp.size[0] * 0.55)) ** 2
               + ((yy - FLOOR - s(30)) / s(40)) ** 2))
cv[..., :3] += pool[..., None] * np.array([40, 110, 230.]) * 0.8
canvas = Image.fromarray(np.clip(cv, 0, 255).astype(np.uint8), "RGBA")

# ============================ copy =========================================
RIGHT = int(0.965 * W)


def place(mask, bbox, gold=False, color=(248, 250, 255), shadow=0.55):
    sh = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    sh.putalpha(blur(mask, 12).point(lambda v: int(v * shadow)))
    canvas.alpha_composite(sh, (s(6), s(12)))
    if gold:
        canvas.alpha_composite(gold_fill(mask, bbox[1], bbox[3], 2.0))
    else:
        canvas.paste(color, (0, 0), mask)


# copy, top to bottom: إشحن طاقة (white) / ميلاد مجيد (big gold)
m3, b3 = ar_mask("إشحن طاقة", 190, 900, RIGHT, s(70))
place(m3, b3, color=(255, 255, 255))
m0, b0 = ar_mask("ميلاد مجيد", 255, 1000, RIGHT, b3[3] + s(45))
place(m0, b0, gold=True)
# battery charging icon beside إشحن طاقة
bw, bh = s(230), s(110)
bx1 = b3[0] - s(55)
bx0 = bx1 - bw
by0 = (b3[1] + b3[3]) // 2 - bh // 2
bat = Image.new("L", (W, H), 0)
dbt = ImageDraw.Draw(bat)
dbt.rounded_rectangle([bx0, by0, bx1, by0 + bh], radius=s(18), outline=255, width=s(10))
dbt.rounded_rectangle([bx0 - s(18), by0 + bh * 0.3, bx0, by0 + bh * 0.7], radius=s(6), fill=255)
place(bat, (0, by0, 0, by0 + bh), gold=True, shadow=0.4)
segs = Image.new("L", (W, H), 0)
dsg = ImageDraw.Draw(segs)
for i in range(4):          # charging from right to left (RTL)
    sx1 = bx1 - s(19) - i * (bw - s(38)) / 4
    dsg.rounded_rectangle([sx1 - (bw - s(38)) / 4 + s(7), by0 + s(19), sx1, by0 + bh - s(19)], radius=s(6), fill=255)
cv = np.array(canvas, float)
cv[..., :3] = add(cv[..., :3], blur(segs, 10), BLUE_LT, 0.8)
cv[..., :3] = over(cv[..., :3], segs, np.array([110, 200, 255.]), 1.0)
canvas = Image.fromarray(np.clip(cv, 0, 255).astype(np.uint8), "RGBA")

cv = np.array(canvas, float)

out = Image.fromarray(np.clip(cv[..., :3], 0, 255).astype(np.uint8))
out.save(os.path.join(HERE, "tmax_xmas_ar_billboard_6x3m.png"))
out.resize((1800, 900), Image.LANCZOS).save(os.path.join(HERE, "tmax_xmas_ar_billboard_preview.jpg"), quality=90)
print(out.size)
