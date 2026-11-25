"""TMAX Energy Drink promotional wrap for the AION UT.

Style follows the brand reference (TRD Pro pickup): metallic royal-blue rear
with flowing dot-waves, a hexagon field that breaks up into black toward the
front, gold "TMAX" wordmark under "ENERGY DRINK" straddling the break-up, dark
blue smoky studio with a wet floor and a giant can beside the car.

Usage: python3 make_wrap.py <source.png> <out_dir>
Outputs: tmax_wrap.png (car only, transparent) and tmax_wrap_showroom.png
"""
import math
import random
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

SRC, OUT = sys.argv[1], sys.argv[2]
W, H = 1920, 900
BLUE = np.array([24, 58, 178], float)       # metallic royal blue
BLUE_LT = np.array([70, 150, 255], float)   # wave dots / highlights
GOLD_A, GOLD_B = np.array([255, 214, 110.]), np.array([190, 130, 35.])
FONT_LOGO = "/usr/share/fonts/truetype/freefont/FreeSansBoldOblique.ttf"
FONT_SUB = "/usr/share/fonts/opentype/inter/Inter-SemiBoldItalic.otf"
FONT_TAGLINE = "/usr/share/fonts/truetype/freefont/FreeSerifItalic.ttf"  # flared italic, like the brand tagline
SLOPE = -0.075            # side body lines rise toward the rear
rng = random.Random(7)

src = Image.open(SRC).convert("RGBA")
rgb = np.array(src)[..., :3].astype(float)
alpha = np.array(src)[..., 3].astype(float)
lum = rgb.mean(axis=2)
yy, xx = np.mgrid[0:H, 0:W]

# drop the warm studio floor shadow baked into the source; we draw our own
floor_shadow = (rgb[..., 0] - rgb[..., 2] > 4) & (yy > 705) & (xx < 940)
alpha[floor_shadow] = 0
trim = xx < 930 + np.clip(yy - 735, 0, None) * 0.55   # floor area left of the front tyre
alpha[trim] *= np.clip((732 - yy[trim]) / 12, 0, 1)

# remove the chrome AION script badge from the nose (fill from surrounding paint)
badge = np.zeros((H, W), bool)
badge[448:482, 462:562] = lum[448:482, 462:562] > 55
badge = np.array(Image.fromarray((badge * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(9))) > 0
known = (~badge).astype(float)


def _blur(a, s):
    k = np.exp(-0.5 * (np.arange(-3 * s, 3 * s + 1) / s) ** 2)
    k /= k.sum()
    a = np.apply_along_axis(lambda r: np.convolve(r, k, mode="same"), 0, a)
    return np.apply_along_axis(lambda r: np.convolve(r, k, mode="same"), 1, a)


win = (slice(410, 520), slice(420, 610))   # work on a local window only
for _ in range(3):   # a few passes of normalised-convolution infill
    kb = _blur(known[win], 6) + 1e-6
    for c in range(3):
        fill = _blur(rgb[win][..., c] * known[win], 6) / kb
        rgb[win][..., c] = np.where(badge[win], fill, rgb[win][..., c])
    known[win] = np.maximum(known[win], (kb > 0.5) * badge[win])
lum = rgb.mean(axis=2)


def poly_mask(pts, blur=1.5):
    m = Image.new("L", (W, H), 0)
    ImageDraw.Draw(m).polygon(pts, fill=255)
    return np.array(m.filter(ImageFilter.GaussianBlur(blur))) / 255.0


side = poly_mask([
    (1010, 402), (1130, 374), (1380, 354), (1570, 340), (1648, 362),
    (1668, 440), (1645, 492), (1590, 498), (1545, 520), (1525, 570),
    (1520, 636), (1300, 662), (1110, 690), (1102, 600), (1080, 548),
    (1040, 515), (985, 500), (945, 508), (930, 470),
])
front = poly_mask([
    (352, 452), (420, 398), (560, 356), (720, 352), (940, 358),
    (1000, 385), (1005, 460), (950, 495), (900, 505), (860, 525),
    (740, 560), (580, 556), (345, 530),
])
paint_ok = (alpha > 250) & (lum < 75)
paint = np.clip(np.maximum(side, front), 0, 1) * paint_ok
paint = np.array(Image.fromarray((paint * 255).astype(np.uint8))
                 .filter(ImageFilter.GaussianBlur(0.8))) / 255.0

base = np.array(Image.fromarray(lum.astype(np.uint8))
                .filter(ImageFilter.GaussianBlur(25))).astype(float)
detail = (lum - base)[..., None]
shade = np.clip(base / 34.0, 0.5, 1.7)[..., None]
out = rgb.copy()


def apply(layer_alpha, color, strength=1.0):
    """Blend a colour layer onto painted panels, keeping the paint's shading."""
    global out
    a = (layer_alpha * paint * strength)[..., None]
    col = np.clip(np.asarray(color, float) * shade * 0.9 + detail * 2.4, 0, 255)
    out = out * (1 - a) + col * a


def blank():
    img = Image.new("L", (W, H), 0)
    return img, ImageDraw.Draw(img)


def arr(img, blur=1.0):
    if blur:
        img = img.filter(ImageFilter.GaussianBlur(blur))
    return np.array(img) / 255.0


def shear(img, x0, slope=SLOPE):
    return img.transform((W, H), Image.AFFINE, (1, 0, 0, -slope, 1, slope * x0),
                         Image.BICUBIC)


def hexagon(cx, cy, r):
    return [(cx + r * math.cos(math.radians(60 * i + 30)),
             cy + r * math.sin(math.radians(60 * i + 30))) for i in range(6)]


def smooth(a, b, x):
    t = min(max((x - a) / (b - a), 0), 1)
    return t * t * (3 - 2 * t)


# --- 1. solid blue rear (rear door + quarter), darker toward the sill ------
L, d = blank()
d.polygon([(1560, 300), (1700, 300), (1700, 720), (1545, 720)], fill=255)
L = L.filter(ImageFilter.GaussianBlur(14))
grad = np.clip((yy - 330) / 360, 0, 1)[..., None]
apply(arr(L, 0), BLUE * (1.05 - 0.35 * grad))

# --- 2. hexagon field dissolving into black toward the front ---------------
R = 21
L, d = blank()
for row in range(-2, 18):
    for col in range(-2, 40):
        cx = 900 + col * R * math.sqrt(3) + (row % 2) * R * math.sqrt(3) / 2
        cy = 330 + row * R * 1.5
        p = smooth(1170, 1370, cx)
        if cx > 1370 or rng.random() < p * 0.97:
            d.polygon(hexagon(cx, cy, R - 2.2), fill=255)
apply(arr(shear(L, 1100), 0.7), BLUE)

L, d = blank()   # loose hexes scattered on the black, ahead of the break-up
for _ in range(22):
    cx = rng.uniform(1110, 1300)
    cy = rng.uniform(390, 650)
    d.polygon(hexagon(cx, cy, rng.choice([8, 10, 12])), fill=255)
apply(arr(shear(L, 1100), 0.6), BLUE, 0.9)

# --- 3. flowing dot-waves over the blue rear -------------------------------
L, d = blank()
for k in range(13):
    y0 = 360 + k * 22
    amp = 16 + 6 * math.sin(k)
    for i in range(60):
        x = 1400 + i * 5.2
        y = y0 + amp * math.sin((x - 1400) / 48 + k * 0.45)
        r = 1.1 + 1.4 * smooth(1400, 1600, x)
        d.ellipse([x - r, y - r, x + r, y + r], fill=255)
apply(arr(shear(L, 1400), 0.4), BLUE_LT)

# --- 4. hexes trickling onto the hood / front fender -----------------------
L, d = blank()
for _ in range(22):
    cx = rng.uniform(820, 1000)
    cy = rng.uniform(365, 500)
    if rng.random() < smooth(760, 990, cx):
        d.polygon(hexagon(cx, cy, rng.choice([6, 8, 10])), fill=255)
apply(arr(L, 0.6), BLUE, 0.9)


# --- 5. gold TMAX wordmark --------------------------------------------------
def gold_text(text, size, pos, slope, track=4):
    """Return (alpha, colour) for a gold-gradient wordmark sheared to the body."""
    font = ImageFont.truetype(FONT_LOGO, size)
    m = Image.new("L", (W, H), 0)
    dd = ImageDraw.Draw(m)
    x, y = pos
    for ch in text:
        dd.text((x, y), ch, font=font, fill=255)
        x += dd.textlength(ch, font=font) + track
    m = shear(m, pos[0], slope)
    top, bot = m.getbbox()[1], m.getbbox()[3]
    t = np.clip((yy - top) / max(bot - top, 1), 0, 1)[..., None]
    t = 0.5 - 0.5 * np.cos(t * math.pi * 2.2)       # banded metallic sheen
    return arr(m, 0.6), GOLD_A * (1 - t) + GOLD_B * t


LOGO = Image.open(__file__.rsplit("/", 1)[0] + "/tmax_logo_mask.png"
                  if "/" in __file__ else "tmax_logo_mask.png").convert("L")


def gold_logo(width, pos, slope):
    """Return (alpha, colour) for the real TMAX mark, gold, sheared to the body."""
    h = round(width * LOGO.size[1] / LOGO.size[0])
    m = Image.new("L", (W, H), 0)
    m.paste(LOGO.resize((width, h), Image.LANCZOS), pos)
    m = shear(m, pos[0], slope)
    top, bot = m.getbbox()[1], m.getbbox()[3]
    t = np.clip((yy - top) / max(bot - top, 1), 0, 1)[..., None]
    t = 0.5 - 0.5 * np.cos(t * math.pi * 2.2)       # banded metallic sheen
    return arr(m, 0.4), GOLD_A * (1 - t) + GOLD_B * t


def sub_text(text, size, pos, slope, track=1, font_path=FONT_SUB):
    m = Image.new("L", (W, H), 0)
    dd = ImageDraw.Draw(m)
    font = ImageFont.truetype(font_path, size)
    x, y = pos
    for ch in text:
        dd.text((x, y), ch, font=font, fill=255)
        x += dd.textlength(ch, font=font) + track
    return arr(shear(m, pos[0], slope), 0.4)


def put(a, col, strength=1.0):
    global out
    aa = (a * strength)[..., None] * (alpha > 250)[..., None]
    out = out * (1 - aa) + (col + detail * 1.5) * aa


ga, gcol = gold_logo(340, (1150, 430), SLOPE)
drop = np.roll(arr(Image.fromarray((ga * 255).astype(np.uint8)), 5), (4, 4), axis=(0, 1))
put(drop, np.zeros(3), 0.75)
put(ga, gcol)
put(sub_text("ENERGY DRINK", 23, (1298, 419), SLOPE, track=1, font_path=FONT_TAGLINE),
    np.array([238, 240, 246.]), 0.95)

# --- 6. front: artistic nose logo -------------------------------------------
# honeycomb breaking up from the headlight toward the logo
L, d = blank()
r_ = 11
for row in range(10):
    for col in range(16):
        cx = 560 + col * r_ * math.sqrt(3) + (row % 2) * r_ * math.sqrt(3) / 2
        cy = 462 + row * r_ * 1.5
        if rng.random() < smooth(585, 760, cx) * 0.95:
            d.polygon(hexagon(cx, cy, r_ - 1.6), fill=255)
apply(arr(L, 0.5), BLUE, 0.95)

# dot-wave ribbon flowing across the nose, under the logo
L, d = blank()
for k in range(5):
    for i in range(80):
        x = 360 + i * 4.6
        y = 530 + k * 5 - 12 * math.sin((x - 360) / 70 + k * 0.4) - (x - 360) * 0.03
        r = 0.9 + 0.5 * smooth(360, 700, x)
        d.ellipse([x - r, y - r, x + r, y + r], fill=255)
apply(arr(L, 0.3), BLUE_LT, 0.9)

# gold swoosh just under the hood shut-line, tapering at both ends
pts = [(470, 412), (480, 410), (560, 400), (680, 397), (800, 397), (900, 400), (948, 404)]
SS = 4   # supersample for a smooth tapered stroke
big = Image.new("L", (W * SS, H * SS), 0)
bd = ImageDraw.Draw(big)
dense = []
for (x1, y1), (x2, y2) in zip(pts, pts[1:]):
    for j in range(12):
        u = j / 12
        dense.append((x1 + (x2 - x1) * u, y1 + (y2 - y1) * u + 8))
dense.append((pts[-1][0], pts[-1][1] + 8))
for x, y in dense:
    t = (x - 470) / (948 - 470)
    w = 0.6 + 2.2 * math.sin(math.pi * t)
    bd.ellipse([(x - w) * SS, (y - w) * SS, (x + w) * SS, (y + w) * SS], fill=255)
L = big.resize((W, H), Image.LANCZOS)
swoosh = arr(L, 0.8)
put(swoosh, GOLD_A * 0.85 + GOLD_B * 0.15, 0.95)

# blue halo + gold TMAX across the nose, under the AION badge
fa, fcol = gold_logo(240, (390, 446), 0.02)
halo = arr(Image.fromarray((fa * 255).astype(np.uint8)), 7)
put(halo, BLUE_LT, 0.55)
put(np.roll(arr(Image.fromarray((fa * 255).astype(np.uint8)), 3), (3, 3), axis=(0, 1)), np.zeros(3), 0.7)
put(fa, fcol)

car = Image.fromarray(np.dstack([np.clip(out, 0, 255), alpha]).astype(np.uint8), "RGBA")
car.save(f"{OUT}/tmax_wrap.png")


# ===================== showroom ============================================
def smoke(seed, scale):
    r = np.random.default_rng(seed).random((H // scale + 2, W // scale + 2))
    im = Image.fromarray((r * 255).astype(np.uint8)).resize((W, H), Image.BICUBIC)
    return np.array(im.filter(ImageFilter.GaussianBlur(scale))) / 255.0


fog = 0.55 * smoke(1, 60) + 0.3 * smoke(2, 25) + 0.15 * smoke(3, 10)
fog = (fog - fog.min()) / (fog.max() - fog.min())
HORIZON = 735
vert = np.clip(1 - np.abs(yy - HORIZON) / 520, 0, 1)
bg = np.array([3, 8, 22], float) + (fog * 0.8 + vert * 0.7)[..., None] * np.array([8, 30, 85], float)
glow = np.exp(-((yy - HORIZON) / 22.0) ** 2) * (0.6 + 0.4 * fog)
bg += glow[..., None] * np.array([20, 80, 200], float)
floor = yy > HORIZON
streak = np.array(Image.fromarray((np.random.default_rng(4).random((H, W)) * 255).astype(np.uint8))
                  .resize((W // 6, H)).resize((W, H)).filter(ImageFilter.GaussianBlur(2))) / 255.0
bg[floor] = bg[floor] * 0.55 + streak[floor][:, None] * np.array([10, 30, 70])
canvas = Image.fromarray(np.clip(bg, 0, 255).astype(np.uint8)).convert("RGBA")

# giant TMAX can, tilted, standing left of the car
CW, CH = 230, 520
cx_ = np.linspace(-1, 1, CW)
spec = np.exp(-((cx_ + 0.45) / 0.1) ** 2)
prof = 0.35 + 0.65 * np.sqrt(1 - cx_ ** 2)
can_np = np.zeros((CH + 60, CW + 40, 4))
can_np[30:30 + CH, 20:20 + CW, :3] = (np.array([16, 18, 26.]) * prof[:, None] + spec[:, None] * 60)[None]
can_np[30:30 + CH, 20:20 + CW, 3] = 255
can_img = Image.fromarray(can_np.astype(np.uint8), "RGBA")
cd = ImageDraw.Draw(can_img)
for k in range(12):                       # blue dot waves on the lower can
    for i in range(46):
        x = 20 + i * 5
        y = 330 + k * 16 + 12 * math.sin(i / 7 + k * 0.5)
        r = 1.0 + 1.3 * (k / 12)
        s = prof[min(i * 5, CW - 1)] + spec[min(i * 5, CW - 1)] * 0.5
        cd.ellipse([x - r, y - r, x + r, y + r],
                   fill=(int(min(60 * s, 255)), int(min(130 * s, 255)), int(min(255 * s, 255)), 255))
lf = ImageFont.truetype(FONT_LOGO, 78)
tw = cd.textlength("TMAX", font=lf)
logo = Image.new("L", can_img.size, 0)
ImageDraw.Draw(logo).text(((CW + 40 - tw) / 2, 175), "TMAX", font=lf, fill=255)
lg = (np.array(logo) / 255.0)[..., None]
ly = np.linspace(0, 1, can_img.size[1])[:, None, None]
lt = 0.5 - 0.5 * np.cos(np.clip((ly - 0.33) / 0.15, 0, 1) * math.pi * 2.2)
lcol = GOLD_A * (1 - lt) + GOLD_B * lt
cn = np.array(can_img).astype(float)
cn[..., :3] = cn[..., :3] * (1 - lg) + lcol * lg
can_img = Image.fromarray(cn.astype(np.uint8), "RGBA")
cd = ImageDraw.Draw(can_img)
sf = ImageFont.truetype(FONT_SUB, 20)
sw = cd.textlength("ENERGY DRINK", font=sf)
cd.text(((CW + 40 - sw) / 2, 148), "ENERGY DRINK", font=sf, fill=(230, 232, 240, 255))
cd.ellipse([20, 14, 20 + CW, 50], fill=(185, 190, 200, 255), outline=(225, 228, 235, 255), width=4)
cd.ellipse([34, 19, CW + 6, 45], fill=(160, 165, 176, 255))
cd.ellipse([120, 22, 165, 34], fill=(205, 208, 216, 255))  # pull tab
cd.ellipse([20, CH + 12, 20 + CW, CH + 48], fill=(16, 18, 26, 255))
can_img = can_img.rotate(-7, resample=Image.BICUBIC, expand=True)

# soft contact shadows
sh = Image.new("L", (W, H), 0)
sd = ImageDraw.Draw(sh)
sd.ellipse([300, 690, 1700, 815], fill=200)
sh = sh.filter(ImageFilter.GaussianBlur(28)).point(lambda v: int(v * 0.85))
canvas = Image.composite(Image.new("RGBA", (W, H), (0, 0, 0, 255)), canvas, sh)


def reflect(img_rgba, line_y0, line_x0, slope, opacity, offset=(0, 0)):
    """Mirror an RGBA layer about a sloped ground line and fade it."""
    full = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    full.alpha_composite(img_rgba, offset)
    a = np.array(full).astype(float)
    line = line_y0 + slope * (xx - line_x0)
    sy = np.round(2 * line - yy).astype(int)
    valid = (yy > line) & (sy >= 0) & (sy < H)
    refl = np.zeros_like(a)
    refl[valid] = a[sy[valid], xx[valid]]
    refl[..., 3] *= np.clip(1 - (yy - line) / 160, 0, 1) * opacity
    return Image.fromarray(refl.astype(np.uint8), "RGBA").filter(ImageFilter.GaussianBlur(2.5))


CAN_POS = (45, 225)
canvas.alpha_composite(reflect(car, 792, 1010, -0.093, 0.32))
canvas.alpha_composite(car)
canvas.convert("RGB").save(f"{OUT}/tmax_wrap_showroom.png")
print("done")
