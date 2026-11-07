"""Frame pipeline: logo replacement, photo insert, dynamic motion graphics.
usage: python3 render.py out.mp4 [start_s dur_s]   (range = quick preview)"""
import numpy as np, subprocess, sys, os, math, json
from PIL import Image, ImageDraw, ImageFilter, ImageFont
S = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, S)
from common import *
A = os.path.join(S, "assets")
OUT = sys.argv[1]
T0 = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
DUR = float(sys.argv[3]) if len(sys.argv) > 3 else None
F0 = int(round(T0 * FPS))
NFR = 2898

def clamp(v, a=0.0, b=1.0): return max(a, min(b, v))
def ease_out_back(x, s=1.70158):
    x = clamp(x) - 1; return 1 + (s + 1) * x ** 3 + s * x ** 2
def ease_out(x): x = clamp(x); return 1 - (1 - x) ** 3
def ease_in(x): x = clamp(x); return x ** 3

def grab(fi):
    b = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{fi / FPS:.4f}", "-i", VID, "-frames:v", "1",
                        "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True).stdout
    return np.frombuffer(b, np.uint8).reshape(H, W, 3).copy()

# ---------------------------------------------------------------- logo assets
LOGO = Image.open(os.path.join(A, "logo.png"))
LOGO_TXT = Image.open(os.path.join(A, "logo_text.png"))
SUN = Image.open(os.path.join(A, "sun.png"))
scx, scy, sr = [float(v) for v in open(os.path.join(A, "sun_meta.txt")).read().split()]

def logo_frame(width, angle, scale=1.0):
    """full-colour logo with the sun rotated by `angle` degrees, resized to width*scale."""
    w0, h0 = LOGO.size
    base = Image.new("RGBA", (w0, h0), (0, 0, 0, 0))
    base.alpha_composite(LOGO_TXT)
    rs = SUN.rotate(angle, resample=Image.BICUBIC)
    base.alpha_composite(rs, (int(scx - sr), int(scy - sr)))
    tw = max(2, int(width * scale)); th = max(2, int(h0 * tw / w0))
    return base.resize((tw, th), Image.LANCZOS)

def inpaint(img, mask):
    """fill mask (bool) with a smooth 2-D polynomial fitted to the surrounding cream background."""
    f = img.astype(np.float32)
    h, w = mask.shape
    yy_, xx_ = np.mgrid[0:h, 0:w].astype(np.float32)
    u, v = xx_ / w - 0.5, yy_ / h - 0.5
    basis = np.stack([np.ones_like(u), u, v, u * u, v * v, u * v, u ** 3, v ** 3, u * u * v, u * v * v], -1)
    valid = (~mask) & (f.min(axis=2) > 190)
    B = basis[valid]
    out = f.copy()
    for c in range(3):
        coef, *_ = np.linalg.lstsq(B, f[..., c][valid], rcond=None)
        out[..., c][mask] = (basis[mask] @ coef)
    return out

def dilate(mask, k):
    return np.asarray(Image.fromarray((mask * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(k))) > 0

class BigLogo:
    """Replaces the big blue logo on a cream scene. ref = clean reference frame,
    box = region (x0,y0,x1,y1) holding the old logo, centre/width for the new one."""
    def __init__(self, ref_fi, box, centre, width, t_in, pop=0.45, mask_frames=(), gate=None, reveal=None):
        self.ref = grab(ref_fi)
        x0, y0, x1, y1 = box; self.box = box
        self.gate = gate  # (first, last) frames during which the scene is fully static -> no diff test
        self.reveal = reveal
        blue = np.zeros((y1 - y0, x1 - x0), bool)
        for mf in list(mask_frames) + [ref_fi]:
            R = (self.ref if mf == ref_fi else grab(mf))[y0:y1, x0:x1].astype(np.int16)
            blue |= (R[..., 2] > 90) & (R[..., 2] - R[..., 0] > 45)
        m = dilate(blue, 45)
        self.plate = inpaint(self.ref[y0:y1, x0:x1], m)
        st = (dilate(blue, 13) * 255).astype(np.uint8)
        self.strokes = np.asarray(Image.fromarray(st).filter(ImageFilter.GaussianBlur(2)), np.float32) / 255
        self.refR = R.astype(np.float32)
        self.centre, self.width, self.t_in, self.pop = centre, width, t_in, pop
    def apply(self, fr, t):
        x0, y0, x1, y1 = self.box
        cur = fr[y0:y1, x0:x1].astype(np.float32)
        fi = int(round(t * FPS))
        if self.reveal and self.reveal[0] <= fi < self.reveal[1]:
            # wipe panel moving to the right: left of yellow stripe = cream scene (plate),
            # stripe = original, right of stripe = panel (old white logo painted out)
            hh, ww = cur.shape[:2]
            yel = (cur[..., 0] > 200) & (cur[..., 1] > 130) & (cur[..., 2] < 90)
            rows = np.nonzero(yel.sum(axis=1) > 3)[0]
            X = np.arange(ww)[None, :].repeat(hh, 0)
            if len(rows) > 10:
                xl = np.array([np.nonzero(yel[r])[0].min() for r in rows])
                xr = np.array([np.nonzero(yel[r])[0].max() for r in rows])
                al_, bl_ = np.polyfit(rows, xl, 1); ar_, br_ = np.polyfit(rows, xr, 1)
                ry = np.arange(hh)[:, None]
                left = X < (al_ * ry + bl_ - 1)
                right = X > (ar_ * ry + br_ + 1)
            else:
                creamy = ((cur[..., 0] > 200) & (cur[..., 2] > 180)).mean() > 0.5
                left = np.full((hh, ww), creamy); right = ~left
            keep = left.astype(np.float32)
            if right.any():
                pan = cur[right & (cur.min(axis=2) < 150)]
                col = np.median(pan, axis=0) if len(pan) > 50 else np.array([22, 45, 120], np.float32)
                cur[right] = col
        else:
            diff = np.abs(cur - self.refR).max(axis=2)
            keep = (diff < 38).astype(np.uint8) * 255  # pixels that still show the cream scene
            keep = np.asarray(Image.fromarray(keep).filter(ImageFilter.MinFilter(3)).filter(ImageFilter.GaussianBlur(1.2)), np.float32) / 255
            keep = np.maximum(keep, self.strokes)  # old-logo strokes are always replaced
        p = (t - self.t_in) / self.pop
        sc = 0.7 + 0.3 * ease_out_back(p, 2.2) if p < 1 else 1.0
        al = clamp(p * 3 + 0.6)
        ang = -t * 28.0  # sun keeps turning
        lg = logo_frame(self.width, ang, sc)
        plate = Image.fromarray(np.clip(self.plate, 0, 255).astype(np.uint8)).convert("RGBA")
        if al > 0:
            if al < 1:
                a = np.asarray(lg).copy(); a[..., 3] = (a[..., 3] * al).astype(np.uint8); lg = Image.fromarray(a)
            cx, cy = self.centre
            plate.alpha_composite(lg, (int(cx - lg.size[0] / 2 - x0), int(cy - lg.size[1] / 2 - y0)))
        pl = np.asarray(plate.convert("RGB"), np.float32)
        out = pl * keep[..., None] + cur * (1 - keep[..., None])
        fr[y0:y1, x0:x1] = np.clip(out, 0, 255).astype(np.uint8)

print("preparing big logos...", flush=True)
OPEN = BigLogo(53, (40, 950, 1040, 1370), (540, 1150), 900, 0.0, 0.55,
               mask_frames=range(0, 53, 1))
ENDL = BigLogo(NFR - 20, (150, 714, 935, 992), (540, 848), 640, 91.45, 0.5,
               mask_frames=(), reveal=(2736, 2756))

# ---------------------------------------------------------------- badge card
BADGE = Image.open(os.path.join(A, "badge_card.png"))
BADGE_XY = (44 - 20, 141 - 20)
pres = json.load(open(os.path.join(S, "presence.json")))
BW, BH = BADGE.size
bx0, by0 = BADGE_XY
def badge_alpha(fi):
    for a, b in BADGE_SEGS:
        if a <= fi < b:
            sc = pres[fi][0]
            # fade-in follows the original logo's fade
            return clamp((sc - 15) / 90) if fi - a < 20 else 1.0, (a, b)
    return 0.0, None
badge_refs = {}
def apply_badge(fr, fi):
    al, seg = badge_alpha(fi)
    if al <= 0: return
    a, b = seg
    region = fr[by0:by0 + BH, bx0:bx0 + BW].astype(np.float32)
    bm = np.asarray(BADGE, np.float32)
    alpha = bm[..., 3:4] / 255 * al
    if b - fi <= 12:   # exit wipe: show card only where the scene still matches
        if seg not in badge_refs:
            badge_refs[seg] = grab(b - 13)[by0:by0 + BH, bx0:bx0 + BW].astype(np.float32)
        diff = np.abs(region - badge_refs[seg]).max(axis=2)
        keep = np.asarray(Image.fromarray(((diff < 45) * 255).astype(np.uint8)).filter(ImageFilter.MinFilter(5)).filter(ImageFilter.GaussianBlur(1.5)), np.float32) / 255
        alpha = alpha * keep[..., None]
    out = bm[..., :3] * alpha + region * (1 - alpha)
    fr[by0:by0 + BH, bx0:bx0 + BW] = out.astype(np.uint8)

# ---------------------------------------------------------------- photo card
PH = Image.open(os.path.join(A, "photo_hi.png"))  # 2x of 470x600
PW, PHH = 440, 562
BORDER = 14
FONT = ImageFont.truetype("/usr/share/fonts/opentype/inter/Inter-ExtraBold.otf", 34 * 2)
def rounded_mask(size, r):
    m = Image.new("L", size, 0); ImageDraw.Draw(m).rounded_rectangle([0, 0, size[0] - 1, size[1] - 1], r, fill=255); return m
CW, CH = PW + 2 * BORDER, PHH + 2 * BORDER
CARD_MASK = rounded_mask((CW, CH), 30)
PHOTO_MASK = rounded_mask((PW, PHH), 20)
# caption pill
def make_pill(text):
    tw = FONT.getbbox(text)[2]; ph = 46 * 2
    im = Image.new("RGBA", (tw + 56 * 2, ph), (0, 0, 0, 0))
    d = ImageDraw.Draw(im); d.rounded_rectangle([0, 0, im.size[0] - 1, ph - 1], ph // 2, fill=(242, 101, 34, 255))
    d.text((56, ph // 2), text, font=FONT, fill=(255, 255, 255, 255), anchor="lm")
    return im.resize((im.size[0] // 2, ph // 2), Image.LANCZOS)
PILL = make_pill("Te esperamos aqui!")
def photo_card(t):
    p = (t - PHOTO_IN) / (PHOTO_OUT - PHOTO_IN)
    z = 1.0 + 0.10 * p                          # ken burns inside the frame
    sw, sh = PH.size[0] / z, PH.size[1] / z
    cx, cy = PH.size[0] / 2 + 20 * p, PH.size[1] * 0.45
    crop = PH.crop((int(cx - sw / 2), int(max(0, cy - sh / 2)), int(cx + sw / 2), int(max(0, cy - sh / 2) + sh)))
    crop = crop.resize((PW, PHH), Image.BICUBIC)
    card = Image.new("RGBA", (CW, CH), (0, 0, 0, 0))
    white = Image.new("RGBA", (CW, CH), (255, 255, 255, 255))
    card.paste(white, (0, 0), CARD_MASK)
    card.paste(crop, (BORDER, BORDER), PHOTO_MASK)
    # glossy sweep across the photo once after it lands
    sp = (t - PHOTO_IN - 0.55) / 0.7
    if 0 < sp < 1:
        g = Image.new("L", (CW, CH), 0); gd = ImageDraw.Draw(g)
        xx = -200 + sp * (CW + 400)
        gd.polygon([(xx, 0), (xx + 70, 0), (xx - 130, CH), (xx - 200, CH)], fill=110)
        g = g.filter(ImageFilter.GaussianBlur(18))
        g = Image.fromarray((np.asarray(g, np.float32) * (np.asarray(CARD_MASK, np.float32) / 255)).astype(np.uint8))
        card.paste(Image.new("RGBA", (CW, CH), (255, 255, 255, 255)), (0, 0), g)
    # pill overlapping lower-left
    pp = (t - PHOTO_IN - 0.3) / 0.35
    canvas = Image.new("RGBA", (CW + 80, CH + 60), (0, 0, 0, 0))
    canvas.alpha_composite(card, (40, 10))
    if pp > 0:
        s = 0.3 + 0.7 * ease_out_back(pp, 2.5) if pp < 1 else 1.0
        pl = PILL.resize((max(2, int(PILL.size[0] * s)), max(2, int(PILL.size[1] * s))), Image.LANCZOS)
        canvas.alpha_composite(pl, (int(40 + 30 + (PILL.size[0] - pl.size[0]) / 2), int(10 + CH - 30 + (PILL.size[1] - pl.size[1]) / 2)))
    return canvas
def shadow_of(im, blur=22, off=(0, 18), op=0.45):
    a = im.split()[3].point(lambda v: int(v * op))
    sh = Image.new("RGBA", (im.size[0] + 120, im.size[1] + 120), (0, 0, 0, 0))
    sh.paste(Image.new("RGBA", im.size, (5, 12, 45, 255)), (60 + off[0], 60 + off[1]), a)
    return sh.filter(ImageFilter.GaussianBlur(blur))
def apply_photo(fr, t):
    if not (PHOTO_IN <= t < PHOTO_OUT): return fr
    pin = (t - PHOTO_IN) / 0.55
    pout = (t - (PHOTO_OUT - 0.28)) / 0.28
    sc = (0.25 + 0.75 * ease_out_back(pin, 1.9)) if pin < 1 else 1.0
    rot = -5 + 14 * (1 - ease_out(pin)) + 1.2 * math.sin(2 * math.pi * (t - PHOTO_IN) / 3.2)
    if pout > 0: sc *= 1 - ease_in(pout); rot -= 20 * ease_in(pout)
    if sc < 0.03: return fr
    bob = 7 * math.sin(2 * math.pi * (t - PHOTO_IN) / 2.6)
    c = photo_card(t)
    c = c.resize((max(2, int(c.size[0] * sc)), max(2, int(c.size[1] * sc))), Image.BICUBIC)
    c = c.rotate(rot, resample=Image.BICUBIC, expand=True)
    sh = shadow_of(c)
    cx, cy = 600, 600 + bob
    img = Image.fromarray(fr).convert("RGBA")
    img.alpha_composite(sh, (int(cx - sh.size[0] / 2), int(cy - sh.size[1] / 2 + 10)))
    img.alpha_composite(c, (int(cx - c.size[0] / 2), int(cy - c.size[1] / 2)))
    return np.asarray(img.convert("RGB")).copy()

# ---------------------------------------------------------------- global motion graphics
rng = np.random.default_rng(3)
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
VIG = 1 - 0.13 * (((xx / W - 0.5) ** 2 + (yy / H - 0.5) ** 2 * 0.8) / 0.45) ** 1.5
VIG = VIG[..., None]
def sparkle_sprite(r, color):
    s = int(r * 4); g = np.mgrid[0:s, 0:s].astype(np.float32) - s / 2 + 0.5
    d = np.hypot(g[0], g[1]) / r
    core = np.exp(-d ** 2 * 2.2)
    cross = (np.exp(-(g[0] / (r * 0.12)) ** 2) * np.exp(-(np.abs(g[1]) / (r * 1.8)))
             + np.exp(-(g[1] / (r * 0.12)) ** 2) * np.exp(-(np.abs(g[0]) / (r * 1.8))))
    a = np.clip(core + 0.6 * cross, 0, 1)
    return a[..., None] * np.array(color, np.float32)[None, None, :]
COLORS = [(255, 196, 60), (255, 140, 50), (255, 245, 220), (255, 210, 120)]
PARTS = []
for i in range(26):
    r = rng.uniform(3, 9)
    PARTS.append(dict(x=rng.uniform(0, W), y=rng.uniform(0, H), vy=-rng.uniform(15, 55), vx=rng.uniform(-10, 10),
                      ph=rng.uniform(0, 6.28), fr=rng.uniform(0.4, 1.2), amp=rng.uniform(0.25, 0.6),
                      spr=sparkle_sprite(r, COLORS[i % 4])))
def add_particles(f, t):
    boost = 1.0 + 0.8 * (t < 2.0) + 0.8 * (t > 91.5)
    for p in PARTS:
        x = (p["x"] + p["vx"] * t + 25 * math.sin(t * 0.7 + p["ph"])) % W
        y = (p["y"] + p["vy"] * t) % H
        a = p["amp"] * boost * (0.55 + 0.45 * math.sin(t * p["fr"] * 6.28 + p["ph"])) * 0.55
        s = p["spr"]; h, w = s.shape[:2]
        x0, y0 = int(x - w / 2), int(y - h / 2)
        xa, ya, xb, yb = max(0, x0), max(0, y0), min(W, x0 + w), min(H, y0 + h)
        if xb <= xa or yb <= ya: continue
        f[ya:yb, xa:xb] += s[ya - y0:yb - y0, xa - x0:xb - x0] * a
def landing_dt(t):
    best = None
    for k, L in enumerate(LANDINGS):
        d = t - L
        if -0.001 <= d < 0.6: best = (d, k)
    return best
GRAD = np.linspace(0, 1, W, dtype=np.float32)[:, None] * np.array([3, 67, -34], np.float32) + np.array([242, 101, 34], np.float32)

def fx(fr, t):
    f = fr.astype(np.float32)
    ld = landing_dt(t)
    if ld:
        d, k = ld
        # punch-in zoom + micro shake
        z = 1 + 0.075 * math.exp(-d / 0.11)
        sx = 9 * math.exp(-d / 0.08) * math.sin(d * 90 + k)
        sy = 7 * math.exp(-d / 0.08) * math.cos(d * 75 + k)
        if z > 1.002:
            cw, ch = W / z, H / z
            x0 = (W - cw) / 2 + sx; y0 = (H - ch) / 2 + sy
            im = Image.fromarray(fr).resize((W, H), Image.BICUBIC, box=(x0, y0, x0 + cw, y0 + ch))
            f = np.asarray(im, np.float32).copy()
        # chromatic split
        sh = int(round(12 * math.exp(-d / 0.06)))
        if sh >= 1:
            f[..., 0] = np.roll(f[..., 0], sh, axis=1)
            f[..., 2] = np.roll(f[..., 2], -sh, axis=1)
        # flash
        fl = 0.32 * math.exp(-d / 0.045)
        if fl > 0.01: f = f * (1 - fl) + np.array([255, 248, 230], np.float32) * fl
        # light sweep on every other landing
        if k % 2 == 0 and d < 0.55:
            pos = -400 + (d / 0.55) * (W + 800)
            band = np.exp(-(((xx + yy * 0.35) - (pos + H * 0.175)) / 120) ** 2)[..., None]
            f += band * np.array([255, 235, 200], np.float32) * 0.22 * (1 - d / 0.55)
    add_particles(f, t)
    f *= VIG
    # progress bar (top)
    prog = clamp(t / (NFR / FPS))
    pw = int(W * prog)
    if pw > 0:
        f[0:7, :pw] = GRAD[:pw][None, :, :]
        f[7:10, :pw] = f[7:10, :pw] * 0.6 + GRAD[:pw][None] * 0.4
    return np.clip(f, 0, 255).astype(np.uint8)

# ---------------------------------------------------------------- run
args = ["ffmpeg", "-v", "error"]
if T0: args += ["-ss", f"{T0}"]
args += ["-i", VID]
if DUR: args += ["-t", f"{DUR}"]
args += ["-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
dec = subprocess.Popen(args, stdout=subprocess.PIPE)
enc_args = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-"]
aud = os.path.join(S, "audio_final.wav")
if T0: enc_args += ["-ss", f"{T0}"]
enc_args += ["-i", aud]
if DUR: enc_args += ["-t", f"{DUR}"]
enc_args += ["-map", "0:v", "-map", "1:a", "-vf", "eq=contrast=1.04:saturation=1.08",
             "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-profile:v", "high", "-pix_fmt", "yuv420p",
             "-r", str(FPS), "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-shortest", "-movflags", "+faststart", OUT]
enc = subprocess.Popen(enc_args, stdin=subprocess.PIPE)
fi = F0
while True:
    b = dec.stdout.read(W * H * 3)
    if len(b) < W * H * 3: break
    fr = np.frombuffer(b, np.uint8).reshape(H, W, 3).copy()
    t = fi / FPS
    if fi < OPEN_END: OPEN.apply(fr, t)
    if fi >= END_START: ENDL.apply(fr, t)
    apply_badge(fr, fi)
    fr = apply_photo(fr, t)
    fr = fx(fr, t)
    enc.stdin.write(fr.tobytes())
    fi += 1
    if fi % 150 == 0: print(f"{t:.1f}s", flush=True)
enc.stdin.close(); enc.wait()
print("done", OUT)
