"""Complete the can cut-out: the source photo hid the bottom of the can, so rebuild
the missing lower body (dark navy, same cylinder shading) and a silver base rim."""
from PIL import Image, ImageFilter
import numpy as np

c = np.array(Image.open('tmax_can_cutout.png').convert('RGBA')).astype(float)
H0, W0 = c.shape[:2]
a = c[..., 3] / 255
cols = np.nonzero(a[400] > 0.5)[0]
xl, xr = cols.min(), cols.max()
cx, r = (xl + xr) / 2, (xr - xl) / 2
bot = np.array([np.nonzero(a[:, x] > 0.5)[0].max() if a[:, x].max() > 0.5 else 0 for x in range(W0)])
Y0 = int(bot[xl:xr].max()) + 25          # flat body end (before the arc)
ARC = 0.07 * r                            # perspective of the bottom ellipse
newH = int(Y0 + ARC + 40)
out = np.zeros((newH, W0, 4))
out[:H0] = c

# cylinder shading profile from the plain black top band
prof = c[60:220, :, :3].mean(axis=(0, 2))
prof = prof / max(prof[xl:xr].max(), 1)
yy = np.arange(newH)[:, None]
xs = np.arange(W0)[None, :]
u = np.clip((xs - cx) / r, -1, 1)
yend = Y0 + ARC * np.sqrt(1 - u ** 2)
body = (xs >= xl) & (xs <= xr) & (yy <= yend)
# synthetic body: deep navy with a soft blue glow, cylinder shading
# colour sampled from the original just above the cut (gold logo excluded)
band = (yy[:H0] > bot[None, :] - 70) & (yy[:H0] < bot[None, :] - 10) & (a > 0.9)
px = c[..., :3][band]
px = px[~((px[:, 0] > px[:, 2] + 30))]
base = np.median(px, axis=0) * 0.8
syn = base * (0.45 + 0.9 * prof[None, :, None])
# silver chime ring at the bottom
d = yend - yy
ring = np.exp(-((d - 26) / 9) ** 2) + 0.6 * np.exp(-((d - 6) / 5) ** 2)
syn = syn * (1 - ring[..., None]) + ring[..., None] * (np.array([150, 160, 175.]) * (0.45 + 0.9 * prof[None, :, None]))
# blend: keep the original wherever it exists, feathered at its cut edge
dist = yy - bot[None, :]
w_orig = np.clip(-dist / 70, 0, 1) ** 0.8 * a.max(axis=0)[None, :] ** 0
w_orig = np.where(yy < H0, np.minimum(w_orig, np.pad(a, ((0, newH - H0), (0, 0)))[:newH]), 0)
rgb = out[..., :3] * w_orig[..., None] + syn * (1 - w_orig[..., None])
alpha = np.where(body, 255, 0).astype(np.uint8)
alpha = np.array(Image.fromarray(alpha).filter(ImageFilter.GaussianBlur(1.2)))
alpha = np.maximum(alpha, np.pad(c[..., 3], ((0, newH - H0), (0, 0))).astype(np.uint8))
img = Image.fromarray(np.dstack([np.clip(rgb, 0, 255), alpha]).astype(np.uint8), 'RGBA')
img.save('tmax_can_full.png')
print(img.size)
