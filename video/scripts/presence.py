import subprocess, numpy as np, json, os
from PIL import Image, ImageFilter
S = os.path.dirname(os.path.abspath(__file__))
VID = "/root/.claude/uploads/3d2cfe43-ecd7-576c-8584-c31c704c1391/f19c7097-VID-20261106-WA0034.mp4"
m = np.load(os.path.join(S, "assets/badge_mask.npy"))  # region y120:240, x30:262
mi = Image.fromarray((m * 255).astype(np.uint8))
dil = np.asarray(mi.filter(ImageFilter.MaxFilter(9))) > 0
ring = dil & ~m
W, H = 1080, 1920
p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", VID, "-f", "rawvideo", "-pix_fmt", "gray", "-"], stdout=subprocess.PIPE)
res = []
while True:
    b = p.stdout.read(W * H)
    if len(b) < W * H: break
    g = np.frombuffer(b, np.uint8).reshape(H, W).astype(np.float32)
    best = (-1e9, 0)
    for dy in range(-2, 22, 2):
        reg = g[120 + dy:240 + dy, 30:262]
        inside = reg[m]
        out = reg[ring]
        # white logo: inside bright and uniform, contrast vs ring
        sc = inside.mean() - out.mean() - 0.5 * inside.std()
        if sc > best[0]: best = (float(sc), dy, float(inside.mean()), float(inside.std()))
    res.append(best)
json.dump(res, open(os.path.join(S, "presence.json"), "w"))
