"""Rebuild the TMAX logo as clean vector shapes traced from the brand reference.

Coordinates are in reference-crop units (4x the reference photo's pixels).
Writes tmax_logo_mask.png (white logo on black, high resolution).
"""
from PIL import Image, ImageDraw, ImageFilter

S = 4                          # render scale
OX, OY = 60, 40                # crop origin used for the traced coordinates
shapes_on = [
    # T: slanted top bar + stem
    [(66, 66), (88, 52), (190, 140), (183, 163)],
    [(108, 98), (137, 118), (137, 299), (108, 299)],
    # M: two stems + two diagonals meeting in a valley
    [(201, 150), (232, 150), (232, 299), (201, 299)],
    [(201, 150), (230, 150), (302, 270), (290, 296), (278, 286)],
    [(350, 150), (381, 150), (381, 299), (350, 299)],
    [(356, 150), (381, 150), (302, 290), (290, 296), (284, 270)],
    # A: solid triangle (inner cut below)
    [(512, 140), (608, 299), (397, 299)],
    # X: two crossing strokes
    [(636, 140), (686, 140), (846, 299), (796, 299)],
    [(786, 140), (836, 140), (684, 299), (634, 299)],
]
shapes_off = [
    [(512, 206), (574, 272), (447, 272)],          # A counter
    [(444, 273), (462, 273), (450, 299), (432, 299)],  # small notch, as in the mark
]
W, H = 920, 340
m = Image.new("L", (W * S, H * S), 0)
d = ImageDraw.Draw(m)
for p in shapes_on:
    d.polygon([(x * S, y * S) for x, y in p], fill=255)
for p in shapes_off:
    d.polygon([(x * S, y * S) for x, y in p], fill=0)
m = m.crop(m.getbbox()).filter(ImageFilter.GaussianBlur(1))
m.save("tmax_logo_mask.png")
print(m.size)
