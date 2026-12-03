"""Cut the real TMAX can out of the brand reference photo (tmax_reference_truck.jpg).

The can's base is hidden by the truck-bed brackets, so it is cut just above them;
on the billboard the cut sits under the snow. Output: tmax_can_cutout.png,
an upright (axis vertical), upscaled RGBA cut-out; rotate it back by
the printed angle to restore the photo pose (base cut level again).
"""
import math
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
UP = 4                                          # upscale factor (source can is ~95 px wide)
src = Image.open(os.path.join(HERE, "tmax_reference_truck.jpg")).convert("RGB")

# outline traced in source pixels: lid rim (upper-right), right side, cut, left side
outline = [(311.5, 203.5), (322, 200.5), (340, 207.5), (365, 221.5), (390, 239.5),
           (410, 255.5), (420, 267.5), (421.7, 277.3), (313.5, 440), (156.5, 440)]

big = src.resize((src.size[0] * UP, src.size[1] * UP), Image.LANCZOS)
mask = Image.new("L", big.size, 0)
ImageDraw.Draw(mask).polygon([(x * UP, y * UP) for x, y in outline], fill=255)
mask = mask.filter(ImageFilter.GaussianBlur(1.2 * UP / 2))
can = big.copy()
can.putalpha(mask)
can = can.crop(mask.getbbox())

# straighten: the can axis leans 33.4 deg clockwise from vertical in the photo
lid_c = ((311.7 + 421.7) / 2, (203.3 + 277.3) / 2)
cut_c = ((156.5 + 313.5) / 2, 440)
ang = math.degrees(math.atan2(lid_c[0] - cut_c[0], cut_c[1] - lid_c[1]))
can = can.rotate(ang, resample=Image.BICUBIC, expand=True)
can = can.crop(can.getbbox())

# recover crispness lost to upscaling
rgb = can.convert("RGB").filter(ImageFilter.UnsharpMask(radius=3, percent=90, threshold=2))
rgb.putalpha(can.getchannel("A"))
rgb.save(os.path.join(HERE, "tmax_can_cutout.png"))
print("angle", round(ang, 1), "size", rgb.size)
