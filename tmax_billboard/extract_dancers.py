"""Turn the generated dancer photo-silhouettes (black on white) into a solid-black RGBA cut-out."""
from PIL import Image
import numpy as np
from scipy import ndimage

a = np.array(Image.open('dancers_source.jpg').convert('L')).astype(float)
fig = a < 150
lab, n = ndimage.label(~fig)
border = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))) - {0}
solid = ~np.isin(lab, list(border))          # figures + enclosed white details
soft = np.clip((200 - a) / 100, 0, 1)        # anti-aliased edge from source greys
alpha = np.where(solid, 1.0, soft * ndimage.binary_dilation(solid, iterations=2))
alpha = (alpha * 255).astype(np.uint8)
sil = Image.new('RGBA', (a.shape[1], a.shape[0]), (2, 4, 12, 255))
sil.putalpha(Image.fromarray(alpha))
sil = sil.crop(sil.getbbox())
sil.save('dancers_silhouettes.png')
print(sil.size)
