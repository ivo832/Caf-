"""Build logo assets (RGBA), badge card, photo card, and badge template."""
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import subprocess, io, os

S = os.path.dirname(os.path.abspath(__file__))
A = os.path.join(S, "assets"); os.makedirs(A, exist_ok=True)
LOGO = "/root/.claude/uploads/3d2cfe43-ecd7-576c-8584-c31c704c1391/3d69de76-image.jpg"
PHOTO = "/root/.claude/uploads/3d2cfe43-ecd7-576c-8584-c31c704c1391/c2ba1c22-image.jpg"
VID = "/root/.claude/uploads/3d2cfe43-ecd7-576c-8584-c31c704c1391/f19c7097-VID-20261106-WA0034.mp4"

# ---- logo: white -> transparent, un-premultiply
im = np.asarray(Image.open(LOGO).convert("RGB")).astype(np.float32)
mn = im.min(axis=2)
a = np.clip((250 - mn) / (250 - 185), 0, 1)
rgb = np.where(a[..., None] > 0.01, (im - 255 * (1 - a[..., None])) / np.maximum(a[..., None], 1e-3), 255)
rgb = np.clip(rgb, 0, 255)
rgba = np.dstack([rgb, a * 255]).astype(np.uint8)
ys, xs = np.nonzero(a > 0.05)
x0, y0, x1, y1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
pad = 6
rgba = rgba[max(0, y0 - pad):y1 + pad, max(0, x0 - pad):x1 + pad]
logo = Image.fromarray(rgba, "RGBA")
logo.save(os.path.join(A, "logo.png"))
print("logo", logo.size)

# split sun (left) / text (right) by the first empty column gap
al = np.asarray(logo)[..., 3] > 10
cols = al.any(axis=0)
w = logo.size[0]
gap = None
for x in range(int(w * 0.2), int(w * 0.45)):
    if not cols[x]:
        gap = x; break
print("split at", gap)
sun = logo.crop((0, 0, gap, logo.size[1]))
txt = logo.copy(); d = np.asarray(txt).copy(); d[:, :gap, 3] = 0; txt = Image.fromarray(d, "RGBA")
# sun centre = centroid of the orange ring/rays bbox
sa = np.asarray(sun)[..., 3] > 10
sy, sx = np.nonzero(sa)
cx, cy = (sx.min() + sx.max()) / 2, (sy.min() + sy.max()) / 2
r = int(max(sx.max() - cx, cx - sx.min(), sy.max() - cy, cy - sy.min())) + 4
# square sun sprite centred on its centre
sq = Image.new("RGBA", (2 * r, 2 * r), (0, 0, 0, 0))
sq.paste(sun, (int(r - cx), int(r - cy)), sun)
sq.save(os.path.join(A, "sun.png"))
txt.save(os.path.join(A, "logo_text.png"))
with open(os.path.join(A, "sun_meta.txt"), "w") as f:
    f.write(f"{cx} {cy} {r}\n")
print("sun centre", cx, cy, r)

# ---- badge card: white rounded card with full-colour logo
def rounded(size, radius, fill):
    m = Image.new("RGBA", size, (0, 0, 0, 0))
    ImageDraw.Draw(m).rounded_rectangle([0, 0, size[0] - 1, size[1] - 1], radius=radius, fill=fill)
    return m
SS = 4  # supersample
cw, ch = 214, 82
card = rounded((cw * SS, ch * SS), 20 * SS, (255, 255, 255, 255))
lh = ch * SS - 14 * SS
lw = int(logo.size[0] * lh / logo.size[1])
if lw > cw * SS - 18 * SS:
    lw = cw * SS - 18 * SS; lh = int(logo.size[1] * lw / logo.size[0])
lg = logo.resize((lw, lh), Image.LANCZOS)
card.alpha_composite(lg, ((cw * SS - lw) // 2, (ch * SS - lh) // 2))
card = card.resize((cw, ch), Image.LANCZOS)
# soft shadow
sh = Image.new("RGBA", (cw + 40, ch + 40), (0, 0, 0, 0))
sh.paste(Image.new("RGBA", (cw, ch), (5, 15, 60, 120)), (20, 26), rounded((cw, ch), 20, (255,) * 4))
sh = sh.filter(ImageFilter.GaussianBlur(9))
sh.alpha_composite(card, (20, 20))
sh.save(os.path.join(A, "badge_card.png"))

# ---- photo card (polaroid style)
ph = Image.open(PHOTO).convert("RGB")
pw, phh = 470, 600
# crop photo to pw:phh aspect, keep faces (upper-middle)
W0, H0 = ph.size
tgt = pw / phh
if W0 / H0 > tgt:
    nw = int(H0 * tgt); ph = ph.crop(((W0 - nw) // 2, 0, (W0 - nw) // 2 + nw, H0))
else:
    nh = int(W0 / tgt); top = int((H0 - nh) * 0.25); ph = ph.crop((0, top, W0, top + nh))
ph = ph.resize((pw * 2, phh * 2), Image.LANCZOS)  # 2x so we can ken-burns inside
ph.save(os.path.join(A, "photo_hi.png"))

# ---- badge template from a clean frame (9.5 s, blue background)
fr = subprocess.run(["ffmpeg", "-v", "error", "-ss", "9.5", "-i", VID, "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True).stdout
f = np.frombuffer(fr, np.uint8).reshape(1920, 1080, 3)
reg = f[120:240, 30:262].astype(np.int16)
m = reg.min(axis=2) > 200
ys, xs = np.nonzero(m)
print("badge logo bbox in frame:", xs.min() + 30, ys.min() + 120, xs.max() + 30, ys.max() + 120, m.sum())
np.save(os.path.join(A, "badge_mask.npy"), m)
