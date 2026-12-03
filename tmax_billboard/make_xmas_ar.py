"""TMAX Energy Drink - Christmas billboard (Arabic), 6 m x 3 m landscape.

Concept "اشحن طاقة": the real TMAX can wearing a Santa hat (left) charges the
party - a gold/blue energy stream flows from the can over a crowd of dancing
silhouettes. Festive blue background with silver and gold streamers, sparkles
and outline stars on a black stage floor.

Copy (Cairo):  العيد أحلى مع / طاقات جديدة   -   اشحن طاقة   -   ميلاد مجيد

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
        if x0 > 0.62 * W:                                  # keep the headline area clean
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
def bezier(p0, p1, p2, p3, n=40):
    return [((1 - t) ** 3 * p0[0] + 3 * (1 - t) ** 2 * t * p1[0] + 3 * (1 - t) * t ** 2 * p2[0] + t ** 3 * p3[0],
             (1 - t) ** 3 * p0[1] + 3 * (1 - t) ** 2 * t * p1[1] + 3 * (1 - t) * t ** 2 * p2[1] + t ** 3 * p3[1])
            for t in np.linspace(0, 1, n)]


def fur(mask_draw_fn, size, w, seed):
    """Fluffy white fur inside a shape: many soft circles, shaded."""
    r_ = random.Random(seed)
    shape = Image.new("L", size, 0)
    mask_draw_fn(ImageDraw.Draw(shape))
    a = np.array(shape) > 0
    ys, xs = np.nonzero(a)
    fl = Image.new("L", size, 0)
    df = ImageDraw.Draw(fl)
    for _ in range(int(len(xs) / (w * 0.01) ** 2 * 0.9)):
        j = r_.randrange(len(xs))
        cx, cy = xs[j], ys[j]
        rr = r_.uniform(0.018, 0.042) * w
        df.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], fill=255)
    fl = fl.filter(ImageFilter.GaussianBlur(w * 0.0025))
    shp = shape.filter(ImageFilter.GaussianBlur(w * 0.05))
    alpha = np.maximum(np.array(fl), np.array(shape.filter(ImageFilter.MinFilter(5)))).astype(float)
    vol = np.array(shp, float) / 255
    yv = np.linspace(0, 1, size[1])[:, None]
    tex = np.array(Image.effect_noise(size, 40).filter(ImageFilter.GaussianBlur(w * 0.004)), float) / 255
    col = 255 * (0.62 + 0.38 * vol)[..., None] * (0.9 + 0.1 * tex)[..., None]
    col = col * np.array([1.0, 1.0, 1.03])
    return Image.fromarray(np.dstack([np.clip(col, 0, 255), alpha]).astype(np.uint8), "RGBA")


def santa_hat(w):
    """Santa hat (RGBA) sized for a can of width w; returns (img, brim_y_in_img)."""
    Wd, Hd = int(w * 1.55), int(w * 1.35)
    ox, oy = int(w * 0.12), int(w * 1.05)              # can-left / brim-top origin inside img
    P = lambda x, y: (ox + x * w, oy + y * w)
    outline = (bezier(P(0.02, 0.02), P(0.08, -0.55), P(0.32, -0.98), P(0.68, -0.93))
               + bezier(P(0.68, -0.93), P(0.95, -0.9), P(1.14, -0.7), P(1.2, -0.38))
               + bezier(P(1.2, -0.38), P(1.08, -0.62), P(0.9, -0.62), P(0.92, -0.42))
               + [P(0.98, 0.02)])
    red_m = Image.new("L", (Wd, Hd), 0)
    ImageDraw.Draw(red_m).polygon(outline, fill=255)
    vol = np.array(red_m.filter(ImageFilter.GaussianBlur(w * 0.09)), float) / 255
    xg = np.linspace(0, 1, Wd)[None, :]
    light = np.clip(1.15 - 0.75 * xg, 0.35, 1.2)
    # crease where the tip folds over
    crease = Image.new("L", (Wd, Hd), 0)
    ImageDraw.Draw(crease).line(bezier(P(0.62, -0.88), P(0.85, -0.78), P(0.95, -0.6), P(0.93, -0.42), 30),
                                fill=255, width=int(w * 0.05))
    crease = np.array(crease.filter(ImageFilter.GaussianBlur(w * 0.04)), float) / 255
    shade = np.clip((0.35 + 0.75 * vol) * light - 0.45 * crease, 0.15, 1.3)
    tex = np.array(Image.effect_noise((Wd, Hd), 25).filter(ImageFilter.GaussianBlur(1)), float) / 255
    red = np.array([205, 22, 34.]) * shade[..., None] * (0.94 + 0.06 * tex[..., None])
    red += (np.exp(-((xg - 0.25) / 0.08) ** 2) * vol * 55)[..., None]     # soft velvet sheen
    hat = Image.fromarray(np.dstack([np.clip(red, 0, 255), np.array(red_m)]).astype(np.uint8), "RGBA")
    # fur brim (slightly arched) and pom-pom
    brim = fur(lambda dd: dd.rounded_rectangle([ox - w * 0.08, oy - w * 0.12, ox + w * 1.08, oy + w * 0.16],
                                               radius=w * 0.13, fill=255), (Wd, Hd), w, 3)
    pom_c = P(1.2, -0.36)
    pom = fur(lambda dd: dd.ellipse([pom_c[0] - w * 0.17, pom_c[1] - w * 0.17,
                                     pom_c[0] + w * 0.17, pom_c[1] + w * 0.17], fill=255), (Wd, Hd), w, 5)
    sh = Image.new("RGBA", (Wd, Hd), (0, 0, 0, 0))
    sh.putalpha(brim.getchannel("A").filter(ImageFilter.GaussianBlur(w * 0.03)).point(lambda v: int(v * 0.5)))
    hat.alpha_composite(sh, (0, int(w * 0.03)))
    hat.alpha_composite(brim)
    hat.alpha_composite(pom)
    return hat, ox, oy


can = Image.open(os.path.join(HERE, "tmax_can_cutout.png")).convert("RGBA")
CAN_LEN = s(1330)                      # much bigger hero can
can = can.resize((int(can.size[0] * CAN_LEN / can.size[1]), CAN_LEN), Image.LANCZOS)
CW = can.size[0]
ca = np.array(can.getchannel("A")) > 128
lid_top = int(np.nonzero(ca[:, CW // 2])[0].min())
TILT = 14
# hat worn pushed BACK: mirror it so the tip falls behind the can (left, away from
# the lean), then tip it further back around the brim centre
hat, hox, hoy = santa_hat(CW)
hat = hat.transpose(Image.FLIP_LEFT_RIGHT)
hox = hat.size[0] - hox - CW                         # can-left x inside the mirrored hat
BACK = 18
pivot = (hox + CW / 2, hoy)
hat = hat.rotate(BACK, resample=Image.BICUBIC, center=pivot)
pad_l, pad_top = max(0, hox) + s(40), hoy + s(40)
comp = Image.new("RGBA", (pad_l + max(CW, hat.size[0] - hox) + s(40), can.size[1] + pad_top), (0, 0, 0, 0))
comp.alpha_composite(can, (pad_l, pad_top))
comp.alpha_composite(hat, (pad_l - hox, pad_top + lid_top + int(CW * 0.10) - hoy))
comp = comp.rotate(-TILT, resample=Image.BICUBIC, expand=True)
comp = comp.crop(comp.getbbox())
can_x = s(110)
can_y = max(s(25), FLOOR + s(150) - comp.size[1])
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


# headline: ميلاد مجيد, big gold (replaces the logo, top right)
m0, b0 = ar_mask("ميلاد مجيد", 215, 1000, RIGHT, s(40))
place(m0, b0, gold=True)
m1, b1 = ar_mask("العيد أحلى مع", 125, 800, RIGHT, b0[3] + s(35))
place(m1, b1)
m2, b2 = ar_mask("طاقات جديدة", 150, 900, RIGHT, b1[3] + s(25))
place(m2, b2, gold=True)

# CTA: battery charging + اشحن طاقة
m3, b3 = ar_mask("اشحن طاقة", 110, 800, RIGHT, b2[3] + s(35))
place(m3, b3, color=(255, 255, 255))
bw, bh = s(170), s(82)
bx1 = b3[0] - s(45)
bx0 = bx1 - bw
by0 = (b3[1] + b3[3]) // 2 - bh // 2
bat = Image.new("L", (W, H), 0)
dbt = ImageDraw.Draw(bat)
dbt.rounded_rectangle([bx0, by0, bx1, by0 + bh], radius=s(16), outline=255, width=s(8))
dbt.rounded_rectangle([bx0 - s(16), by0 + bh * 0.3, bx0, by0 + bh * 0.7], radius=s(5), fill=255)
place(bat, (0, by0, 0, by0 + bh), gold=True, shadow=0.4)
segs = Image.new("L", (W, H), 0)
dsg = ImageDraw.Draw(segs)
for i in range(4):          # charging from right to left (RTL)
    sx1 = bx1 - s(16) - i * (bw - s(32)) / 4
    dsg.rounded_rectangle([sx1 - (bw - s(32)) / 4 + s(6), by0 + s(16), sx1, by0 + bh - s(16)], radius=s(5), fill=255)
cv = np.array(canvas, float)
cv[..., :3] = add(cv[..., :3], blur(segs, 10), BLUE_LT, 0.8)
cv[..., :3] = over(cv[..., :3], segs, np.array([110, 200, 255.]), 1.0)
canvas = Image.fromarray(np.clip(cv, 0, 255).astype(np.uint8), "RGBA")

cv = np.array(canvas, float)

out = Image.fromarray(np.clip(cv[..., :3], 0, 255).astype(np.uint8))
out.save(os.path.join(HERE, "tmax_xmas_ar_billboard_6x3m.png"))
out.resize((1800, 900), Image.LANCZOS).save(os.path.join(HERE, "tmax_xmas_ar_billboard_preview.jpg"), quality=90)
print(out.size)
