"""TMAX Energy Drink - Christmas billboard, 6 m x 3 m (2:1 landscape).

Concept "Recharge the Season": the TMAX can, wrapped with a gold gift ribbon,
stands in the snow in front of a Christmas tree built from the brand's blue
honeycomb, topped with a gold star; gold dot-garlands echo the can's
dot-waves. Headline on the left, logo top-left.

Usage: python3 make_billboard.py [scale]   (scale 1 -> 3600 x 1800 px)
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
rng = random.Random(12)
nrng = np.random.default_rng(12)

GOLD_A = np.array([255, 216, 112.])
GOLD_B = np.array([184, 124, 34.])
BLUE = np.array([30, 80, 220.])
BLUE_LT = np.array([80, 160, 255.])
INTER = "/usr/share/fonts/opentype/inter/"
F_HEAD = INTER + "InterDisplay-Black.otf"
F_SUB = INTER + "InterDisplay-Medium.otf"
F_TAG = "/usr/share/fonts/truetype/freefont/FreeSerifItalic.ttf"
LOGO = Image.open(os.path.join(HERE, "tmax_logo_mask.png")).convert("L")


def s(v):
    return int(round(v * S))


def blur(img, r):
    return img.filter(ImageFilter.GaussianBlur(r * S)) if r else img


def gold_fill(mask, top, bot, bands=2.2):
    """RGBA image of a gold banded-metal gradient through an L mask."""
    w, h = mask.size
    y = np.arange(h)[:, None]
    t = np.clip((y - top) / max(bot - top, 1), 0, 1)
    t = 0.5 - 0.5 * np.cos(t * math.pi * bands)
    col = GOLD_A * (1 - t[..., None]) + GOLD_B * t[..., None]
    col = np.broadcast_to(col, (h, w, 3))
    return Image.fromarray(np.dstack([col, np.array(mask)]).astype(np.uint8), "RGBA")


def text_mask(size, text, font_path, px, track=0):
    m = Image.new("L", size, 0)
    d = ImageDraw.Draw(m)
    f = ImageFont.truetype(font_path, px)
    x, y = 0, 0
    for ch in text:
        d.text((x, y), ch, font=f, fill=255)
        x += d.textlength(ch, font=f) + track
    return m


def hexagon(cx, cy, r, rot=30):
    return [(cx + r * math.cos(math.radians(60 * i + rot)),
             cy + r * math.sin(math.radians(60 * i + rot))) for i in range(6)]


def add(base, layer, color, strength=1.0):
    """Additive glow of an L layer in a colour onto an RGB float array."""
    a = np.array(layer, float)[..., None] / 255.0
    return base + a * np.asarray(color, float) * strength


# ============================ background ===================================
yy, xx = np.mgrid[0:H, 0:W]


def smoke(seed, cell):
    c = max(int(cell * S), 4)
    r = np.random.default_rng(seed).random((H // c + 2, W // c + 2))
    im = Image.fromarray((r * 255).astype(np.uint8)).resize((W, H), Image.BICUBIC)
    return np.array(im.filter(ImageFilter.GaussianBlur(c))) / 255.0


fog = 0.55 * smoke(1, 120) + 0.3 * smoke(2, 50) + 0.15 * smoke(3, 20)
fog = (fog - fog.min()) / (fog.max() - fog.min())
glow = np.exp(-(((xx - 0.72 * W) / (0.42 * W)) ** 2 + ((yy - 0.45 * H) / (0.55 * H)) ** 2))
bg = np.array([2, 6, 20.]) + (0.55 * fog + 0.9 * glow)[..., None] * np.array([10, 34, 95.])
bg += (np.exp(-((xx - 0.18 * W) / (0.3 * W)) ** 2 - ((yy - 0.5 * H) / (0.6 * H)) ** 2) * 0.25)[..., None] * np.array([20, 25, 40.])

# bokeh: soft out-of-focus lights in brand blue and gold
L = Image.new("L", (W, H), 0)
Lg = Image.new("L", (W, H), 0)
d, dg = ImageDraw.Draw(L), ImageDraw.Draw(Lg)
for _ in range(70):
    x, y = rng.uniform(0, W), rng.uniform(0, 0.8 * H)
    r = rng.uniform(15, 60) * S
    (dg if rng.random() < 0.35 else d).ellipse([x - r, y - r, x + r, y + r], fill=rng.randint(40, 110))
bg = add(bg, blur(L, 10), BLUE_LT, 0.55)
bg = add(bg, blur(Lg, 10), GOLD_A, 0.45)

# ============================ hexagon Christmas tree =======================
TX, TTOP, ROWS, R = 0.805 * W, 0.17 * H, 10, s(62)
outline = Image.new("L", (W, H), 0)
fillb = Image.new("L", (W, H), 0)
orn = Image.new("L", (W, H), 0)
do, dfb, dor = ImageDraw.Draw(outline), ImageDraw.Draw(fillb), ImageDraw.Draw(orn)
hx = R * math.sqrt(3)
for row in range(ROWS):
    n = row + 1
    cy = TTOP + R + row * R * 1.5
    for i in range(n):
        cx = TX + (i - (n - 1) / 2) * hx
        poly = hexagon(cx, cy, R - s(4))
        do.polygon(poly, outline=255, width=max(s(4), 1))
        dfb.polygon(poly, fill=rng.randint(40, 95))
        if rng.random() < 0.18:
            dor.polygon(hexagon(cx, cy, R * 0.42), fill=255)
tree_base_y = TTOP + R + (ROWS - 1) * R * 1.5 + R
bg = add(bg, fillb, BLUE, 0.45)
bg = add(bg, blur(outline, 9), BLUE_LT, 0.9)
bg = add(bg, outline, np.array([150, 200, 255.]), 0.9)
bg = add(bg, blur(orn, 6), GOLD_A, 0.35)
on = np.array(orn, float)[..., None] / 255
bg = bg * (1 - on) + GOLD_A * 0.95 * on

# gold dot garlands draped across the tree
G = Image.new("L", (W, H), 0)
dgl = ImageDraw.Draw(G)
for k, frac in enumerate([0.28, 0.5, 0.72, 0.92]):
    y0 = TTOP + frac * (tree_base_y - TTOP)
    half = (frac * (tree_base_y - TTOP)) / math.sqrt(3) * 1.02
    for i in range(int(110 * frac) + 20):
        u = i / (int(110 * frac) + 19)
        x = TX - half + u * 2 * half
        y = y0 + s(26) * math.sin(u * math.pi) + (u - 0.5) * s(40) * (1 if k % 2 else -1)
        r = s(4.2)
        dgl.ellipse([x - r, y - r, x + r, y + r], fill=255)
bg = add(bg, blur(G, 5), GOLD_A, 0.8)
bg = add(bg, G, np.array([255, 235, 170.]), 1.0)

# star on top
star = Image.new("L", (W, H), 0)
sx, sy, sr = TX, TTOP - s(30), s(78)
pts = []
for i in range(10):
    ang = -math.pi / 2 + i * math.pi / 5
    rr = sr if i % 2 == 0 else sr * 0.45
    pts.append((sx + rr * math.cos(ang), sy + rr * math.sin(ang)))
ImageDraw.Draw(star).polygon(pts, fill=255)
bg = add(bg, blur(star, 40), GOLD_A, 0.9)
bg = add(bg, blur(star, 12), GOLD_A, 0.8)
canvas = Image.fromarray(np.clip(bg, 0, 255).astype(np.uint8)).convert("RGBA")
canvas.alpha_composite(gold_fill(star, sy - sr, sy + sr, 1.6))


# ============================ the can ======================================
def make_can(w, h):
    """Upright TMAX can (RGBA), label wrapped onto a cylinder."""
    e = int(0.13 * w)                      # ellipse height of lid / base
    body_h = h
    tex_w = int(w * math.pi / 2)
    # ---- flat label texture -------------------------------------------
    tex = np.zeros((body_h, tex_w, 3)) + np.array([13, 15, 22.])
    # honeycomb that fades upward
    hexl = Image.new("L", (tex_w, body_h), 0)
    dh = ImageDraw.Draw(hexl)
    r = w * 0.075
    for row in range(int(body_h / (r * 1.5)) + 2):
        for col in range(int(tex_w / (r * math.sqrt(3))) + 2):
            cx = col * r * math.sqrt(3) + (row % 2) * r * math.sqrt(3) / 2
            cy = row * r * 1.5
            vis = np.clip((cy / body_h - 0.2) / 0.45, 0, 1)
            if rng.random() < vis:
                dh.polygon(hexagon(cx, cy, r - 2), outline=int(255 * vis), width=max(2, int(w / 260)))
    tex = add(tex, hexl, np.array([45, 75, 130.]), 0.9)
    # glowing blue dot-waves on the lower part
    wl = Image.new("L", (tex_w, body_h), 0)
    dw = ImageDraw.Draw(wl)
    for k in range(22):
        y0 = body_h * (0.6 + k * 0.018)
        for i in range(140):
            x = i * tex_w / 139
            y = y0 + body_h * 0.03 * math.sin(x / tex_w * 5.5 + k * 0.35) - (x / tex_w) * body_h * 0.05
            rr = w * (0.0035 + 0.006 * (k / 22))
            dw.ellipse([x - rr, y - rr, x + rr, y + rr], fill=255)
    tex = add(tex, blur(wl, 4 / S * w / 500), BLUE_LT, 0.9)
    tex = add(tex, wl, np.array([90, 170, 255.]), 1.0)
    # gold logo running along the can (reads bottom -> top)
    L_len = int(body_h * 0.52)
    lg = LOGO.resize((L_len, int(L_len * LOGO.size[1] / LOGO.size[0])), Image.LANCZOS).rotate(90, expand=True)
    lx = (tex_w - lg.size[0]) // 2 + int(w * 0.05)
    ly = int(body_h * 0.58 - lg.size[1] / 2)
    lm = Image.new("L", (tex_w, body_h), 0)
    lm.paste(lg, (lx, ly))
    gx = np.arange(tex_w)[None, :]
    t = np.clip((gx - lx) / lg.size[0], 0, 1)
    t = 0.5 - 0.5 * np.cos(t * math.pi * 2.2)
    gcol = GOLD_A * (1 - t[..., None]) + GOLD_B * t[..., None]
    la = np.array(lm, float)[..., None] / 255
    tex = tex * (1 - la) + gcol * la
    # ENERGY DRINK beside the upper (MAX) part of the logo
    ed = text_mask((int(w * 2), int(w * 0.2)), "ENERGY DRINK", F_TAG, int(w * 0.085), track=int(w * 0.006))
    ed = ed.crop(ed.getbbox()).rotate(90, expand=True)
    em = Image.new("L", (tex_w, body_h), 0)
    em.paste(ed, (lx - ed.size[0] - int(w * 0.03), ly + int(lg.size[1] * 0.10)))
    ea = np.array(em, float)[..., None] / 255
    tex = tex * (1 - ea) + np.array([236, 238, 245.]) * ea

    # ---- wrap onto a cylinder ------------------------------------------
    xn = (np.arange(w) + 0.5) / w * 2 - 1
    u = (np.arcsin(xn) / (math.pi / 2) + 1) / 2
    cols = np.clip((u * (tex_w - 1)).astype(int), 0, tex_w - 1)
    body = tex[:, cols, :]
    prof = 0.28 + 0.72 * np.sqrt(np.clip(1 - xn ** 2, 0, 1))
    spec = np.exp(-((xn + 0.42) / 0.07) ** 2) * 120 + np.exp(-((xn + 0.15) / 0.18) ** 2) * 18
    rim = np.exp(-((xn - 0.93) / 0.05) ** 2)
    body = body * prof[None, :, None] + spec[None, :, None] + rim[None, :, None] * np.array([40, 110, 255.]) * 0.8

    total_h = body_h + e * 2
    out = np.zeros((total_h, w, 4))
    out[e:e + body_h, :, :3] = body
    out[e:e + body_h, :, 3] = 255
    img = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), "RGBA")
    # rounded base: extend the last row into a half ellipse
    base = Image.new("L", (w, total_h), 0)
    ImageDraw.Draw(base).ellipse([0, e + body_h - e, w - 1, e + body_h + e - 1], fill=255)
    last = np.array(img)[e + body_h - 1:e + body_h, :, :].repeat(total_h, axis=0)
    last[..., :3] = last[..., :3] * 0.55
    img = Image.composite(Image.fromarray(last, "RGBA"), img, base.point(lambda v: v if v else 0))
    bm = np.array(img)
    bm[e + body_h + e // 2 + 1:, :, 3] = np.where(np.array(base)[e + body_h + e // 2 + 1:] > 0, 255, 0)
    img = Image.fromarray(bm, "RGBA")
    # aluminium shoulder + lid
    shoulder_h = int(body_h * 0.045)
    sh = np.zeros((shoulder_h, w, 4))
    alum = (np.array([150, 156, 168.]) * prof[:, None] + spec[:, None] * 0.9)
    for j in range(shoulder_h):
        shrink = 1 - 0.1 * (1 - j / shoulder_h)
        half = w / 2 * shrink
        m = np.abs(np.arange(w) - w / 2 + 0.5) <= half
        sh[j, m, :3] = alum[m]
        sh[j, m, 3] = 255
    shi = Image.fromarray(np.clip(sh, 0, 255).astype(np.uint8), "RGBA")
    im_np = np.array(img)
    im_np[:e + shoulder_h, :, 3] = 0
    img = Image.fromarray(im_np, "RGBA")
    img.alpha_composite(shi, (0, e))
    lid = ImageDraw.Draw(img)
    lw = int(w * 0.9)
    lx0 = (w - lw) // 2
    lid.ellipse([lx0, e - e * 0.9 + 0, lx0 + lw, e + e * 0.9], fill=(196, 200, 210, 255), outline=(232, 235, 240, 255), width=max(3, w // 120))
    lid.ellipse([lx0 + w * 0.06, e - e * 0.55, lx0 + lw - w * 0.06, e + e * 0.6], fill=(150, 155, 166, 255))
    lid.ellipse([w * 0.42, e - e * 0.35, w * 0.6, e + e * 0.05], fill=(212, 215, 224, 255))
    return img, e


def ribbon_and_bow(can, w, e, band_y, band_h, sag=None, bow_w=None):
    """Gold satin gift ribbon around the can plus a bow (drawn on the can).

    sag: how far the band's centre dips below its ends (negative = arches up,
    as when the can is seen from slightly below). bow_w sizes the bow.
    """
    total_h = can.size[1]
    sag = e * 0.7 if sag is None else sag
    xn = (np.arange(w) + 0.5) / w * 2 - 1
    curve = (np.sqrt(np.clip(1 - xn ** 2, 0, 1)) * sag).astype(int)
    prof = 0.35 + 0.65 * np.sqrt(np.clip(1 - xn ** 2, 0, 1))
    spec = np.exp(-((xn + 0.42) / 0.08) ** 2)
    band = np.zeros((total_h, w, 4))
    for x in range(w):
        y0 = band_y + curve[x]
        ys = np.arange(y0, y0 + band_h)
        t = (ys - y0) / band_h
        sheen = 0.5 - 0.5 * np.cos(t * math.pi * 2)
        col = (GOLD_A * (1 - sheen[:, None]) + GOLD_B * sheen[:, None]) * prof[x] + spec[x] * 90
        band[ys, x, :3] = col
        band[ys, x, 3] = 255
    band[..., 3] *= np.array(can.getchannel("A"), float) / 255     # stay on the can
    can.alpha_composite(Image.fromarray(np.clip(band, 0, 255).astype(np.uint8), "RGBA"))
    can_w = w
    w = bow_w or w

    # bow: two loops, two tails, a knot (supersampled then reduced)
    k = 3
    B = int(w * 1.3)
    bow = Image.new("RGBA", (B * k, B * k), (0, 0, 0, 0))
    cx, cy = B * k / 2, B * k * 0.42

    def satin(mask, angle_dark=0.0):
        a = np.array(mask, float) / 255
        dist = np.array(blur(mask, 0).filter(ImageFilter.GaussianBlur(w * k * 0.03)), float) / 255
        shade = np.clip(0.45 + 0.75 * dist, 0, 1.25)
        yv = np.linspace(0, 1, mask.size[1])[:, None]
        t = 0.5 - 0.5 * np.cos(np.clip(yv, 0, 1) * math.pi * 3 + angle_dark)
        col = (GOLD_A * (1 - t[..., None]) + GOLD_B * t[..., None]) * shade[..., None]
        return Image.fromarray(np.dstack([np.clip(col, 0, 255), a * 255]).astype(np.uint8), "RGBA")

    for side in (-1, 1):
        # tails
        m = Image.new("L", bow.size, 0)
        tail = [(cx + side * w * k * 0.04, cy + w * k * 0.02), (cx + side * w * k * 0.16, cy + w * k * 0.04),
                (cx + side * w * k * 0.24, cy + w * k * 0.36), (cx + side * w * k * 0.18, cy + w * k * 0.31),
                (cx + side * w * k * 0.13, cy + w * k * 0.38)]
        ImageDraw.Draw(m).polygon(tail, fill=255)
        bow.alpha_composite(satin(m, 1.0))
    for side in (-1, 1):
        m = Image.new("L", bow.size, 0)
        Lx, Ly = w * k * 0.40, w * k * 0.30
        tilt = math.radians(20)

        def drop(scale, dx=0.0, dy=0.0):
            pts = []
            for i in range(121):
                t = 2 * math.pi * i / 120
                x = Lx * scale * (1 - math.cos(t)) / 2
                y = Ly * scale / 2 * math.sin(t) * ((1 - math.cos(t)) / 2) ** 0.35
                xr = x * math.cos(tilt) + y * math.sin(tilt)
                yr = -x * math.sin(tilt) + y * math.cos(tilt)
                pts.append((cx + side * (xr + dx), cy + yr + dy))
            return pts
        ImageDraw.Draw(m).polygon(drop(1.0), fill=255)
        bow.alpha_composite(satin(m, side * 0.6))
        # the visible inside fold of the loop, darker
        m2 = Image.new("L", bow.size, 0)
        ImageDraw.Draw(m2).polygon(drop(0.62, Lx * 0.22, Ly * 0.06), fill=255)
        inner = satin(m2, 2.0)
        ia = np.array(inner).astype(float)
        ia[..., :3] *= np.array([0.62, 0.44, 0.22])
        bow.alpha_composite(Image.fromarray(ia.astype(np.uint8), "RGBA"))
    m = Image.new("L", bow.size, 0)
    ImageDraw.Draw(m).rounded_rectangle([cx - w * k * 0.08, cy - w * k * 0.085, cx + w * k * 0.08, cy + w * k * 0.085],
                                        radius=w * k * 0.04, fill=255)
    bow.alpha_composite(satin(m, 0.3))
    bow = bow.resize((B, B), Image.LANCZOS)
    # drop shadow
    sh = Image.new("RGBA", bow.size, (0, 0, 0, 0))
    sh.putalpha(bow.getchannel("A").point(lambda v: int(v * 0.6)).filter(ImageFilter.GaussianBlur(w * 0.02)))
    pos = (int(can_w / 2 - B / 2), int(band_y + sag + band_h / 2 - B * 0.42))
    big = Image.new("RGBA", (can.size[0] + B, can.size[1] + B), (0, 0, 0, 0))
    off = B // 2
    big.alpha_composite(can, (off, off))
    big.alpha_composite(sh, (pos[0] + off + int(w * 0.02), pos[1] + off + int(w * 0.03)))
    big.alpha_composite(bow, (pos[0] + off, pos[1] + off))
    return big.crop(big.getbbox())


# the real TMAX can, cut from the brand photo (see extract_can.py), upright
can = Image.open(os.path.join(HERE, "tmax_can_cutout.png")).convert("RGBA")
CAN_LEN = s(1330)
can = can.resize((int(can.size[0] * CAN_LEN / can.size[1]), CAN_LEN), Image.LANCZOS)
CW = can.size[0]
can = ribbon_and_bow(can, CW, 0, band_y=int(CAN_LEN * 0.085), band_h=int(CAN_LEN * 0.034),
                     sag=-CW * 0.06, bow_w=CW * 0.72)
can = can.rotate(-33.4, resample=Image.BICUBIC, expand=True)   # back to the photo pose
can = can.crop(can.getbbox())
can_x = int(0.535 * W - can.size[0] * 0.35)
can_y = int(0.875 * H - can.size[1])
CAN_BASE_X = can_x + can.size[0] * 0.3   # where the can meets the snow

# glow behind the can
halo = Image.new("L", (W, H), 0)
ImageDraw.Draw(halo).ellipse([can_x + can.size[0] * 0.1, can_y + can.size[1] * 0.15,
                              can_x + can.size[0] * 0.9, can_y + can.size[1] * 0.95], fill=255)
halo = blur(halo, 120)
cv = np.array(canvas, float)
cv[..., :3] = add(cv[..., :3], halo, BLUE_LT, 0.5)
canvas = Image.fromarray(np.clip(cv, 0, 255).astype(np.uint8), "RGBA")
canvas.alpha_composite(can, (can_x, can_y))

# ============================ snow bank ====================================
snow = Image.new("L", (W, H), 0)
ds = ImageDraw.Draw(snow)
top = []
for x in range(0, W + s(20), s(20)):
    y = 0.885 * H - s(28) * math.sin(x / W * 7.0) - s(18) * math.sin(x / W * 17 + 1) \
        - s(95) * math.exp(-((x - CAN_BASE_X) / (0.075 * W)) ** 2)
    top.append((x, y))
ds.polygon(top + [(W, H), (0, H)], fill=255)
snow = blur(snow, 3)
sn = np.array(snow, float)[..., None] / 255
vert = np.clip((yy - 0.84 * H) / (0.16 * H), 0, 1)[..., None]
snow_col = np.array([205, 222, 248.]) * (1 - 0.45 * vert) + np.array([60, 110, 200.]) * 0.25
cv = np.array(canvas, float)
cv[..., :3] = cv[..., :3] * (1 - sn) + snow_col * sn
# blue rim light on the snow crest
crest = np.array(blur(snow, 14), float)[..., None] / 255
cv[..., :3] += (np.clip(crest - sn, 0, 1) * 2.2) * np.array([60, 140, 255.])
canvas = Image.fromarray(np.clip(cv, 0, 255).astype(np.uint8), "RGBA")

# ============================ copy =========================================
# logo top-left
LW = s(640)
lg = LOGO.resize((LW, int(LW * LOGO.size[1] / LOGO.size[0])), Image.LANCZOS)
LX, LY = s(170), s(190)
lm = Image.new("L", (W, H), 0)
lm.paste(lg, (LX, LY))
canvas.alpha_composite(Image.new("RGBA", (W, H), (0, 0, 0, 0)))
shadow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
shadow.putalpha(blur(lm, 8).point(lambda v: int(v * 0.6)))
canvas.alpha_composite(shadow, (s(6), s(8)))
canvas.alpha_composite(gold_fill(lm, LY, LY + lg.size[1]))
ed = text_mask((W, H), "ENERGY DRINK", F_TAG, s(46), track=s(3))
ed = ed.crop(ed.getbbox())
canvas.paste((236, 238, 245, 255), (LX + int(LW * 0.44), LY + int(lg.size[1] * 0.02)), ed)


def headline(text, px, pos, gold=False, track=0):
    m = text_mask((W, H), text, F_HEAD, s(px), track=s(track))
    bb = m.getbbox()
    m = m.crop(bb)
    full = Image.new("L", (W, H), 0)
    full.paste(m, pos)
    sh = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    sh.putalpha(blur(full, 10).point(lambda v: int(v * 0.55)))
    canvas.alpha_composite(sh, (s(6), s(10)))
    if gold:
        canvas.alpha_composite(gold_fill(full, pos[1], pos[1] + m.size[1], 2.0))
    else:
        canvas.paste((246, 248, 252, 255), pos, m)
    return m.size


h1 = headline("RECHARGE", 250, (s(160), s(640)), track=4)
h2 = headline("THE SEASON", 250, (s(160), s(640) + h1[1] + s(60)), gold=True, track=4)

# dot-wave divider + sign-off
dv = Image.new("L", (W, H), 0)
dd = ImageDraw.Draw(dv)
y_div = s(640) + h1[1] + h2[1] + s(150)
for k in range(3):
    for i in range(120):
        x = s(165) + i * s(9)
        y = y_div + k * s(9) + s(10) * math.sin(i / 14 + k * 0.6)
        r = s(2.4)
        dd.ellipse([x - r, y - r, x + r, y + r], fill=255)
cv = np.array(canvas, float)
cv[..., :3] = add(cv[..., :3], blur(dv, 3), BLUE_LT, 0.9)
cv[..., :3] = add(cv[..., :3], dv, np.array([120, 185, 255.]), 1.0)
canvas = Image.fromarray(np.clip(cv, 0, 255).astype(np.uint8), "RGBA")
sub = text_mask((W, H), "Merry Christmas from TMAX", F_SUB, s(84), track=s(1))
sub = sub.crop(sub.getbbox())
canvas.paste((225, 232, 245, 255), (s(165), y_div + s(70)), sub)

# ============================ falling snow (front) =========================
fl = Image.new("L", (W, H), 0)
fb = Image.new("L", (W, H), 0)
df, dfb2 = ImageDraw.Draw(fl), ImageDraw.Draw(fb)
for _ in range(int(900 * S * S)):
    x, y = rng.uniform(0, W), rng.uniform(0, H * 0.9)
    r = rng.uniform(1.2, 4.0) * S
    df.ellipse([x - r, y - r, x + r, y + r], fill=rng.randint(120, 230))
for _ in range(45):
    x, y = rng.uniform(0, W), rng.uniform(0, H * 0.85)
    r = rng.uniform(10, 22) * S
    dfb2.ellipse([x - r, y - r, x + r, y + r], fill=rng.randint(60, 120))
cv = np.array(canvas, float)
cv[..., :3] = add(cv[..., :3], blur(fl, 0.8), np.array([235, 242, 255.]), 0.9)
cv[..., :3] = add(cv[..., :3], blur(fb, 9), np.array([210, 225, 255.]), 0.55)
out = Image.fromarray(np.clip(cv[..., :3], 0, 255).astype(np.uint8))
out.save(os.path.join(HERE, "tmax_christmas_billboard_6x3m.png"))
out.resize((1800, 900), Image.LANCZOS).save(os.path.join(HERE, "tmax_christmas_billboard_preview.jpg"), quality=90)
print(out.size)
