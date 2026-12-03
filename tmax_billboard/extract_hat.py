"""Cut the supplied Santa hat out of its baked-in grey checkerboard."""
from PIL import Image, ImageFilter
import numpy as np
from scipy import ndimage

im = np.array(Image.open('hat_src/santa_hat_source.jpg').convert('RGB')).astype(float)
R, G, B = im[..., 0], im[..., 1], im[..., 2]
white = np.clip((im.min(axis=2) - 70) / 70, 0, 1)
red = np.clip((R - np.maximum(G, B) - 25) / 35, 0, 1)
a = np.maximum(white, red)
core = ndimage.binary_fill_holes(a > 0.5)
lab, n = ndimage.label(core)
sizes = ndimage.sum(core, lab, range(1, n + 1))
core = np.isin(lab, [i + 1 for i in np.nonzero(sizes > 2000)[0]])
a = np.where(core, 1.0, a * ndimage.binary_dilation(core, iterations=3))
a = np.array(Image.fromarray((a * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.6))) / 255
bg = 40.0                                   # un-mix the dark checker from soft edges
rgb = np.where(a[..., None] > 0.05, (im - (1 - a[..., None]) * bg) / np.maximum(a[..., None], 0.05), 0)
hat = Image.fromarray(np.dstack([np.clip(rgb, 0, 255), a * 255]).astype(np.uint8), 'RGBA')
hat = hat.crop(hat.getbbox())
hat.save('santa_hat.png')
print(hat.size)
