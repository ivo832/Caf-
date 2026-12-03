"""30 Dias de Oração reel: warm camera moves + sacred light + kinetic type.
usage:  python3 edit.py preview t1 t2 ...      -> prev_<t>.png
        python3 edit.py render i n             -> chunks/c<i>.mp4 (part i of n)"""
import sys, os, json, math, subprocess, random
from functools import lru_cache
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageEnhance

D = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(D, "in.mp4")
SW, SH = 478, 850
W, H = 1080, 1920
FPS = 30
NSRC = 1203
TAIL = 84                       # end-card tail (2.8 s)
NTOT = NSRC + TAIL
TEND = NTOT / FPS
WORDS = json.load(open(os.path.join(D, "words.json")))["words"]
def WT(i): return WORDS[i]["s"]
def WE(i): return WORDS[i]["e"]

GOLD = (212, 166, 82)
GOLD2 = (248, 218, 150)
GOLDD = (150, 104, 36)
CREAM = (252, 245, 232)
INK = (30, 21, 12)
WHITE = (255, 255, 255)
FI = "/usr/share/fonts/opentype/inter/"
F_BLACK = FI + "Inter-Black.otf"
F_XB = FI + "Inter-ExtraBold.otf"
F_B = FI + "Inter-Bold.otf"
F_SB = FI + "Inter-SemiBold.otf"
F_SER = "/usr/share/fonts/truetype/liberation/LiberationSerif-BoldItalic.ttf"
F_SERI = "/usr/share/fonts/truetype/liberation/LiberationSerif-Italic.ttf"

# ------------------------------------------------------------------ easing
def clamp(x, a=0.0, b=1.0): return a if x < a else b if x > b else x
def seg(t, a, b): return clamp((t - a) / (b - a)) if b > a else float(t >= a)
def eo(p): p = clamp(p); return 1 - (1 - p) ** 3
def ei(p): p = clamp(p); return p ** 3
def eio(p): p = clamp(p); return p * p * (3 - 2 * p)
def eback(p, s=1.7):
    p = clamp(p) - 1; return 1 + (s + 1) * p ** 3 + s * p ** 2
def lerp(a, b, p): return a + (b - a) * p
def inout(t, a, b, fin=0.25, fout=0.25):
    return eo(seg(t, a, a + fin)) * (1 - ei(seg(t, b - fout, b)))

# ------------------------------------------------------------------ text helpers
@lru_cache(maxsize=None)
def font(path, size): return ImageFont.truetype(path, size)

@lru_cache(maxsize=4096)
def txt(text, path, size, fill=WHITE, stroke=0, sfill=(0, 0, 0), shadow=0.55, track=0):
    f = font(path, size)
    widths = [f.getlength(c) for c in text] if track else None
    tw_ = int(sum(widths) + track * (len(text) - 1)) if track else int(f.getlength(text))
    asc, desc = f.getmetrics()
    pad = stroke + 30 + int(size * 0.15)
    im = Image.new("RGBA", (tw_ + 2 * pad, asc + desc + 2 * pad), (0, 0, 0, 0))
    def draw(dd, col, sw, scol, off=(0, 0)):
        if track:
            x = pad + off[0]
            for c, wdt in zip(text, widths):
                dd.text((x, pad + off[1]), c, font=f, fill=col, stroke_width=sw, stroke_fill=scol)
                x += wdt + track
        else:
            dd.text((pad + off[0], pad + off[1]), text, font=f, fill=col, stroke_width=sw, stroke_fill=scol)
    if shadow:
        sh = Image.new("RGBA", im.size, (0, 0, 0, 0))
        draw(ImageDraw.Draw(sh), (0, 0, 0, int(255 * shadow)), stroke, (0, 0, 0, int(255 * shadow)), (0, int(size * 0.05)))
        sh = sh.filter(ImageFilter.GaussianBlur(max(3, size * 0.07)))
        im.alpha_composite(sh)
    draw(ImageDraw.Draw(im), fill + (255,) if len(fill) == 3 else fill, stroke, sfill + (255,) if len(sfill) == 3 else sfill)
    return im

@lru_cache(maxsize=512)
def glow(text, path, size, col=GOLD, rad=22, track=0):
    return txt(text, path, size, col, shadow=0, track=track).filter(ImageFilter.GaussianBlur(rad))

def tw(text, path, size, track=0):
    f = font(path, size)
    return sum(f.getlength(c) for c in text) + track * (len(text) - 1) if track else f.getlength(text)

def fit(text, path, size, maxw, track=0):
    while size > 20 and tw(text, path, size, track) > maxw: size -= 2
    return size

def put(ov, im, cx, cy, alpha=1.0, scale=1.0, blur=0.0, rot=0.0):
    if alpha <= 0.003 or scale <= 0.01: return
    if abs(scale - 1) > 0.002:
        im = im.resize((max(1, int(im.width * scale)), max(1, int(im.height * scale))), Image.BICUBIC)
    if rot: im = im.rotate(rot, Image.BICUBIC, expand=True)
    if blur > 0.4:
        pad = int(blur * 3)
        big = Image.new("RGBA", (im.width + 2 * pad, im.height + 2 * pad), (0, 0, 0, 0)); big.paste(im, (pad, pad))
        im = big.filter(ImageFilter.GaussianBlur(blur))
    if alpha < 0.999:
        a = im.getchannel("A").point(lambda v: int(v * alpha)); im = im.copy(); im.putalpha(a)
    x, y = int(cx - im.width / 2), int(cy - im.height / 2)
    x0, y0 = max(0, x), max(0, y); x1, y1 = min(ov.width, x + im.width), min(ov.height, y + im.height)
    if x1 <= x0 or y1 <= y0: return
    ov.alpha_composite(im.crop((x0 - x, y0 - y, x1 - x, y1 - y)), (x0, y0))

def fade(im, a):
    if a >= 0.999: return im
    im2 = im.copy(); im2.putalpha(im.getchannel("A").point(lambda v: int(v * a))); return im2

@lru_cache(maxsize=256)
def rrect(w, h, r, fill, outline=None, ow=0, shadow=True):
    pad = 40 if shadow else 0
    im = Image.new("RGBA", (w + 2 * pad, h + 2 * pad), (0, 0, 0, 0))
    if shadow:
        sh = Image.new("RGBA", im.size, (0, 0, 0, 0))
        ImageDraw.Draw(sh).rounded_rectangle([pad, pad + 14, pad + w, pad + h + 14], r, fill=(0, 0, 0, 120))
        im.alpha_composite(sh.filter(ImageFilter.GaussianBlur(18)))
    ImageDraw.Draw(im).rounded_rectangle([pad, pad, pad + w - 1, pad + h - 1], r, fill=fill, outline=outline, width=ow)
    return im

@lru_cache(maxsize=64)
def cross_icon(S, q100, col=GOLD, width=None):
    """latin cross drawn progressively (q 0..100)"""
    q = q100 / 100
    im = Image.new("RGBA", (S, S), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    wd = width or max(3, S // 9)
    v = clamp(q / 0.6); hq = clamp((q - 0.45) / 0.55)
    if v > 0: d.line([(S / 2, 0.04 * S), (S / 2, 0.04 * S + 0.92 * S * eo(v))], fill=col + (255,), width=wd)
    if hq > 0:
        half = 0.32 * S * eo(hq)
        d.line([(S / 2 - half, 0.32 * S), (S / 2 + half, 0.32 * S)], fill=col + (255,), width=wd)
    return im

# ------------------------------------------------------------------ camera
CUTS = [0.0, 6.3, 17.3, 27.1, 99]
FACE = [None, (0.5, 0.20), (0.5, 0.26), (0.5, 0.24)]
ZK = [(6.3, 1.06), (8.05, 1.12), (12.41, 1.20), (14.40, 1.07),
      (17.3, 1.00), (20.45, 1.05), (22.86, 1.09), (24.57, 1.13),
      (27.1, 1.04), (28.55, 1.10), (30.88, 1.06), (33.40, 1.22), (34.37, 1.08), (35.38, 1.12), (36.66, 1.16),
      (38.43, 1.04)]
SHAKES = [(WT(10), 18), (WT(77), 24)]

def camera(t):
    if t < 6.3:   # wide opening: slow push, follow her walk, step in on "joelhos"
        z = lerp(1.0, 1.16, eio(seg(t, 0, 6.3))) + 0.10 * eo(seg(t, WT(10), WT(10) + 0.3))
        fx = lerp(0.33, 0.47, eio(seg(t, 0.0, 5.0)))
        return z, fx, 0.22
    k = max(i for i in range(len(CUTS)) if CUTS[i] <= t)
    z = None; prev = None
    for tk, zk in ZK:
        if tk > t: break
        if prev is None or tk in CUTS: z = zk
        else: z = lerp(z, zk, eio(seg(t, tk, tk + 0.4)))
        prev = tk
    z += 0.02 * seg(t, prev, prev + 4)
    if t >= 38.43: z = lerp(1.04, 1.20, eio(seg(t, 38.43, 41.5)))
    fx, fy = FACE[k]
    return z, fx, fy

def shake(t):
    dx = dy = 0.0
    for t0, amp in SHAKES:
        if t0 <= t < t0 + 0.45:
            d = t - t0; k = amp * math.exp(-d / 0.09)
            dx += k * math.sin(d * 95); dy += k * math.cos(d * 77)
    return dx, dy

def frame_video(src, t):
    z, fx, fy = camera(t)
    dx, dy = shake(t)
    cw, ch = SW / z, SH / z
    x0 = clamp(fx * SW - cw / 2 + dx * SW / W, 0, SW - cw)
    y0 = clamp(fy * SH - ch * 0.30 + dy * SH / H, 0, SH - ch)
    return src.resize((W, H), Image.BICUBIC, box=(x0, y0, x0 + cw, y0 + ch))

# ------------------------------------------------------------------ light layers
@lru_cache(maxsize=1)
def vignette():
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    r = ((xx / W - 0.5) ** 2 * 1.4 + (yy / H - 0.5) ** 2) / 0.32
    a = np.clip(r, 0, 1) ** 2.6 * 80
    grad = np.clip((yy / H - 0.50) / 0.50, 0, 1) ** 1.3 * 130
    top = np.clip((0.10 - yy / H) / 0.10, 0, 1) * 50
    al = np.clip(a + grad + top, 0, 205).astype(np.uint8)
    im = Image.new("RGBA", (W, H), (16, 10, 4, 0)); im.putalpha(Image.fromarray(al)); return im

_RW, _RH = W // 3, H // 3
@lru_cache(maxsize=1)
def _ray_field():
    yy, xx = np.mgrid[0:_RH, 0:_RW].astype(np.float32)
    cx, cy = _RW / 2, -0.10 * _RH
    ang = np.arctan2(yy - cy, xx - cx)
    dist = np.hypot(xx - cx, yy - cy) / _RH
    return ang, dist

def rays(ov, alpha, t, reach=0.9):
    """god-rays from above the frame, slowly turning"""
    if alpha <= 0.01: return
    ang, dist = _ray_field()
    off = t * 0.05
    r = (0.5 + 0.5 * np.cos(14 * (ang + off))) ** 6 * 0.7 + (0.5 + 0.5 * np.cos(9 * (ang - off * 0.7) + 1.3)) ** 8 * 0.6
    fall = np.exp(-dist / reach) * np.clip(dist * 6, 0, 1)
    a = np.clip((r * fall + 0.35 * np.exp(-dist / 0.35)) * 255 * alpha, 0, 255).astype(np.uint8)
    im = Image.new("RGBA", (_RW, _RH), (255, 228, 170, 0)); im.putalpha(Image.fromarray(a))
    ov.alpha_composite(im.resize((W, H), Image.BILINEAR))

@lru_cache(maxsize=1)
def leak_blob():
    S = 520
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    d = np.hypot(xx - S / 2, yy - S / 2) / (S / 2)
    a = (np.clip(1 - d, 0, 1) ** 1.8 * 255).astype(np.uint8)
    im = Image.new("RGBA", (S, S), (255, 170, 80, 0)); im.putalpha(Image.fromarray(a))
    return im.resize((S * 3, S * 3), Image.BILINEAR)

LEAKS = [(0.0, 1.2), (6.15, 0.8), (17.15, 0.8), (26.95, 0.8), (38.3, 1.2)]
def light_leak(ov, t):
    for t0, dur in LEAKS:
        if t0 <= t < t0 + dur:
            p = seg(t, t0, t0 + dur)
            a = math.sin(math.pi * p) * 0.55
            put(ov, leak_blob(), lerp(-300, W + 300, eio(p)), lerp(300, 900, p), a)

random.seed(7)
MOTES = [(random.uniform(0, W), random.uniform(0, H), random.uniform(18, 60), random.uniform(3, 9), random.uniform(0, 6.28)) for _ in range(46)]
@lru_cache(maxsize=16)
def mote(sz):
    S = sz * 6; im = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    ImageDraw.Draw(im).ellipse([S / 2 - sz, S / 2 - sz, S / 2 + sz, S / 2 + sz], fill=(255, 226, 160, 255))
    return im.filter(ImageFilter.GaussianBlur(sz * 0.9))
def motes(ov, t, alpha):
    if alpha <= 0.01: return
    for x, y, sp, sz, ph in MOTES:
        yy = (y - sp * t) % (H + 100) - 50
        xx = x + 26 * math.sin(t * 0.7 + ph)
        put(ov, mote(int(sz)), xx, yy, alpha * (0.45 + 0.55 * math.sin(t * 1.3 + ph) ** 2))

# ------------------------------------------------------------------ captions (only where no graphic speaks)
CAP_ON = [(6.45, 7.98), (27.25, 30.5)]
def build_pages():
    idx = [i for i, w in enumerate(WORDS) if any(a <= w["s"] < b for a, b in CAP_ON)]
    pages, cur = [], []
    for n, i in enumerate(idx):
        cur.append(i)
        line = " ".join(WORDS[j]["w"] for j in cur)
        nxt = idx[n + 1] if n + 1 < len(idx) else None
        brk = nxt is None or nxt != i + 1 or len(cur) >= 3 or WORDS[i]["w"][-1] in ".,:!?" \
            or len(line) + 1 + len(WORDS[nxt]["w"]) > 16
        if brk: pages.append(cur); cur = []
    out = []
    for k, pg in enumerate(pages):
        s = WORDS[pg[0]]["s"] - 0.06; e = WORDS[pg[-1]]["e"] + 0.25
        if k + 1 < len(pages): e = min(e, WORDS[pages[k + 1][0]]["s"] - 0.06)
        out.append((s, e, pg))
    return out
PAGES = build_pages()
def clean(w): return w.strip(",.:!?").upper()

def captions(ov, t):
    for s, e, pg in PAGES:
        if s <= t < e:
            words = [clean(WORDS[i]["w"]) for i in pg]
            size = fit(" ".join(words), F_BLACK, 84, 860)
            sp = font(F_BLACK, size).getlength(" ") + 6
            widths = [tw(w_, F_BLACK, size) * 1.1 for w_ in words]
            x = W / 2 - (sum(widths) + sp * (len(words) - 1)) / 2
            pin = eback(seg(t, s, s + 0.16), 2.0)
            for w_, wd, i in zip(words, widths, pg):
                active = WORDS[i]["s"] <= t < WORDS[i]["e"] + 0.05
                im = txt(w_, F_BLACK, size, GOLD2 if active else CREAM, stroke=7, sfill=(24, 14, 4), shadow=0.6)
                put(ov, im, x + wd / 2, 1330 - (6 if active else 0), 1.0 if t >= WORDS[i]["s"] else 0.85,
                    (0.82 + 0.18 * pin) * (1.1 if active else 1.0))
                x += wd + sp
            return

# ------------------------------------------------------------------ graphics
def g_intro(ov, t):
    a, b = 0.0, 2.62
    if not (a <= t < b): return
    out = seg(t, 2.35, 2.62)
    word = "JANEIRO"; size = 196; track = 12
    f = font(F_BLACK, size)
    ws = [f.getlength(c) for c in word]; tot = sum(ws) + track * (len(word) - 1)
    x = W / 2 - tot / 2
    rnd = random.Random(3)
    for i, c in enumerate(word):
        ti = WT(0) - 0.12 + i * 0.045
        p = eo(seg(t, ti, ti + 0.45))
        cx = x + ws[i] / 2; x += ws[i] + track
        spread = (i - len(word) / 2) * 26 * (1 - p)
        dy = rnd.uniform(-60, 60) * (1 - p)
        sc = lerp(rnd.uniform(0.5, 0.8), 1, p)
        put(ov, glow(c, F_BLACK, size, GOLD, 18), cx + spread, 1130 + dy - out * 80, 0.5 * p * (1 - out), sc)
        put(ov, txt(c, F_BLACK, size, CREAM, shadow=0.6), cx + spread, 1130 + dy - out * 80, p * (1 - out), sc, (1 - p) * 6 + out * 10)
    # thin gold rule growing from centre
    q = eo(seg(t, 0.45, 1.0))
    if q > 0: put(ov, Image.new("RGBA", (int(560 * q) + 2, 4), GOLD + (255,)), W / 2, 1255 - out * 80, 1 - out)
    if t >= WT(1) - 0.05:
        p = eo(seg(t, WT(1) - 0.05, WT(1) + 0.3))
        put(ov, txt("é mês de", F_SERI, 74, CREAM, shadow=0.7), W / 2, 1325 + (1 - p) * 20 - out * 80, p * (1 - out))
    if t >= WT(4) - 0.06:
        p = seg(t, WT(4) - 0.06, WT(4) + 0.32)
        s = 150
        put(ov, glow("recomeço", F_SER, s, GOLD, 24), W / 2, 1450 - out * 80, 0.6 * eo(p) * (1 - out), 1.02)
        put(ov, txt("recomeço", F_SER, s, GOLD2, shadow=0.7), W / 2, 1450 - out * 80, eo(p) * (1 - out), lerp(1.4, 1, eo(p)), (1 - eo(p)) * 8 + out * 10)

def g_joelhos(ov, t):
    a, b = WT(5) - 0.1, 6.28
    if not (a <= t < b): return
    v = 1 - ei(seg(t, b - 0.22, b)); bl = seg(t, b - 0.22, b) * 10
    rows = [(WT(5) - 0.08, "recomeço bom", F_SERI, 92, CREAM, 1110, 0),
            (WT(8) - 0.08, "COMEÇA DE", F_XB, 64, CREAM, 1235, 10)]
    for ts, s_, fp, sz, col, y, tr in rows:
        if t < ts: continue
        p = eo(seg(t, ts, ts + 0.3))
        dim = 1 - 0.35 * eo(seg(t, WT(10), WT(10) + 0.3))
        put(ov, txt(s_, fp, sz, col, shadow=0.75, track=tr), W / 2, y + (1 - p) * 30, p * v * dim, 1, (1 - p) * 6 + bl)
    t0 = WT(10) - 0.04
    if t >= t0:
        p = seg(t, t0, t0 + 0.22)
        s = fit("JOELHOS", F_BLACK, 230, 960)
        breathe = 1 + 0.015 * math.sin((t - t0) * 4)
        put(ov, glow("JOELHOS", F_BLACK, s, GOLD, 28), W / 2, 1420, 0.75 * eo(p) * v, 1.03 * breathe)
        put(ov, txt("JOELHOS", F_BLACK, s, GOLD2, stroke=4, sfill=(60, 36, 6), shadow=0.8), W / 2, 1420,
            eo(p) * v, lerp(2.3, 1, eo(p)) * breathe, (1 - eo(p)) * 10 + bl)

def g_church(ov, t):
    a, b = WT(17) - 0.08, 12.3
    if not (a <= t < b): return
    pin = eback(seg(t, a, a + 0.45), 1.5); v = 1 - ei(seg(t, b - 0.25, b))
    cw, chh = 900, 330
    card = rrect(cw, chh, 40, CREAM + (246,)).copy()
    d = ImageDraw.Draw(card)
    d.rounded_rectangle([40, 40, 40 + 16, 40 + chh - 1], 8, fill=GOLD + (255,))
    ic = cross_icon(150, int(round(eo(seg(t, a + 0.15, a + 0.75)) * 20)) * 5, GOLD, 13)
    card.alpha_composite(ic, (40 + 70, 40 + chh // 2 - 75))
    if t >= WT(18) - 0.08:
        q = eo(seg(t, WT(18) - 0.08, WT(18) + 0.25))
        l1 = txt("3ª IGREJA BATISTA", F_BLACK, fit("3ª IGREJA BATISTA", F_BLACK, 70, 620), INK, shadow=0)
        card.alpha_composite(fade(l1, q), (int(40 + 250 + (1 - q) * 40) - 40, 40 + 105 - l1.height // 2))
    if t >= WT(21) - 0.05:
        q = eo(seg(t, WT(21) - 0.05, WT(22) + 0.2))
        l2 = txt("DE ARACRUZ", F_BLACK, 70, GOLDD, shadow=0, track=6)
        card.alpha_composite(fade(l2, q), (int(40 + 250 + (1 - q) * 40) - 40, 40 + 200 - l2.height // 2))
    put(ov, card, W / 2, 1170 + (1 - eo(seg(t, a, a + 0.4))) * 180, eo(seg(t, a, a + 0.25)) * v, 0.85 + 0.15 * pin)
    if t >= WT(23) - 0.08:
        q = eo(seg(t, WT(23) - 0.08, WT(23) + 0.3))
        put(ov, txt("comunica a todos os", F_SERI, 64, CREAM, shadow=0.8), W / 2, 1430 + (1 - q) * 20, q * v)
    if t >= WT(27) - 0.08:
        q = eback(seg(t, WT(27) - 0.08, WT(27) + 0.35), 1.8)
        text = "MEMBROS E CONGREGADOS"
        s = fit(text, F_BLACK, 52, 760, 3)
        pw = int(tw(text, F_BLACK, s, 3)) + 90
        put(ov, rrect(pw, 100, 50, GOLD + (255,)), W / 2, 1545, eo(seg(t, WT(27) - 0.08, WT(27) + 0.1)) * v, 0.6 + 0.4 * q)
        put(ov, txt(text, F_BLACK, s, INK, shadow=0, track=3), W / 2, 1545, eo(seg(t, WT(27) - 0.08, WT(27) + 0.1)) * v, 0.6 + 0.4 * q)

def g_date(ov, t):
    a, b = WT(30) - 0.12, 14.32
    if not (a <= t < b): return
    p = eback(seg(t, a, a + 0.4), 1.5); v = 1 - ei(seg(t, b - 0.25, b))
    cw, chh = 800, 470
    card = Image.new("RGBA", (cw + 80, chh + 80), (0, 0, 0, 0))
    card.alpha_composite(rrect(cw, chh, 44, CREAM + (250,)), (0, 0))
    d = ImageDraw.Draw(card)
    d.rounded_rectangle([40, 40, 40 + cw - 1, 40 + 130], 44, fill=GOLD + (255,))
    d.rectangle([40, 40 + 90, 40 + cw - 1, 40 + 130], fill=GOLD + (255,))
    for rx in (230, 650):
        d.rounded_rectangle([rx - 12, 18, rx + 12, 78], 10, fill=INK + (255,))
    hd = txt("JANEIRO", F_BLACK, 64, INK, shadow=0, track=12)
    card.alpha_composite(hd, (40 + cw // 2 - hd.width // 2, 40 + 65 - hd.height // 2))
    if t >= WT(31) - 0.05:
        q = eback(seg(t, WT(31) - 0.05, WT(31) + 0.25), 2)
        n1 = txt("1º", F_BLACK, 190, INK, shadow=0)
        im = n1.resize((max(1, int(n1.width * q)), max(1, int(n1.height * q))))
        card.alpha_composite(im, (40 + 190 - im.width // 2, 40 + 300 - im.height // 2))
    if t >= WT(32) - 0.05:
        q = eo(seg(t, WT(32) - 0.05, WT(33)))
        x0, x1 = 40 + 330, 40 + 330 + int(130 * q)
        d.line([x0, 40 + 300, x1, 40 + 300], fill=GOLD + (255,), width=16)
        if q > 0.9: d.polygon([(x1 + 22, 40 + 300), (x1 - 14, 40 + 270), (x1 - 14, 40 + 330)], fill=GOLD + (255,))
    if t >= WT(33) - 0.05:
        q = eback(seg(t, WT(33) - 0.05, WT(33) + 0.3), 2)
        n = int(round(lerp(1, 30, eo(seg(t, WT(33) - 0.05, WT(33) + 0.45)))))
        im = txt(str(n), F_BLACK, 190, GOLDD, shadow=0)
        im = im.resize((max(1, int(im.width * q)), max(1, int(im.height * q))))
        card.alpha_composite(im, (40 + cw - 180 - im.width // 2, 40 + 300 - im.height // 2))
    if t >= WT(35) - 0.1:
        q = eo(seg(t, WT(35) - 0.1, WT(35) + 0.25))
        ft = txt("de janeiro", F_SERI, 54, (110, 90, 60), shadow=0)
        card.alpha_composite(fade(ft, q), (40 + cw // 2 - ft.width // 2, 40 + 420 - ft.height // 2))
    put(ov, card, W / 2, 1260 + (1 - v) * 120, min(1, eo(seg(t, a, a + 0.2))) * v, 0.7 + 0.3 * p)

def g_30(ov, t):
    a, b = WT(36) - 0.1, 17.25
    if not (a <= t < b): return
    v = 1 - ei(seg(t, b - 0.25, b)); pin = eback(seg(t, a, a + 0.45), 1.6)
    cx, cy, R = W / 2, 1150, 250
    S = 2 * R + 140
    im = Image.new("RGBA", (S, S), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    d.ellipse([70 - 40, 70 - 40, S - 70 + 40, S - 70 + 40], fill=(20, 13, 6, 200))
    q = eio(seg(t, a + 0.2, WT(38) + 0.3))
    n = max(1, int(math.ceil(30 * q))) if q > 0 else 0
    for k in range(30):
        ang = -math.pi / 2 + k * 2 * math.pi / 30
        px, py = S / 2 + R * math.cos(ang), S / 2 + R * math.sin(ang)
        on = k < n
        r = 13 if on else 9
        d.ellipse([px - r, py - r, px + r, py + r], fill=(GOLD2 + (255,)) if on else (255, 255, 255, 70))
    num = txt(str(max(1, n)), F_BLACK, 230, CREAM, shadow=0)
    im.alpha_composite(num, (S // 2 - num.width // 2, S // 2 - 20 - num.height // 2))
    lab = txt("DIAS", F_BLACK, 50, GOLD2, shadow=0, track=14)
    im.alpha_composite(lab, (S // 2 - lab.width // 2, S // 2 + 110 - lab.height // 2))
    if n >= 30:
        gp = seg(t, WT(38) + 0.3, WT(38) + 0.9)
        if gp < 1:
            rr = int(R + 20 + 90 * eo(gp))
            ring = Image.new("RGBA", (S + 300, S + 300), (0, 0, 0, 0))
            ImageDraw.Draw(ring).ellipse([(S + 300) / 2 - rr, (S + 300) / 2 - rr, (S + 300) / 2 + rr, (S + 300) / 2 + rr], outline=GOLD2 + (255,), width=6)
            put(ov, ring, cx, cy, (1 - gp) * v)
    put(ov, im, cx, cy + (1 - v) * 100, eo(seg(t, a, a + 0.2)) * v, 0.6 + 0.4 * pin)
    if t >= WT(39) - 0.05:
        p = eo(seg(t, WT(39) - 0.05, WT(39) + 0.3))
        put(ov, txt("dias de", F_SERI, 76, CREAM, shadow=0.8), W / 2, 1480 + (1 - p) * 20, p * v)
    if t >= WT(41) - 0.06:
        p = seg(t, WT(41) - 0.06, WT(41) + 0.3)
        put(ov, glow("ORAÇÃO", F_BLACK, 150, GOLD, 24), W / 2, 1610, 0.6 * eo(p) * v, 1.02)
        put(ov, txt("ORAÇÃO", F_BLACK, 150, GOLD2, shadow=0.8), W / 2, 1610, eo(p) * v, lerp(1.6, 1, eo(p)), (1 - eo(p)) * 8)

LIST = [(47, "pela", "IGREJA"), (49, "pelas", "FAMÍLIAS"), (51, "pelos", "ENFERMOS"), (53, "pela", "NOSSA CIDADE"), (56, "e por", "CADA NOME")]
@lru_cache(maxsize=16)
def bullet(q10):
    q = q10 / 10
    S = 74; im = Image.new("RGBA", (S, S), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    d.ellipse([2, 2, S - 3, S - 3], outline=GOLD + (255,), width=4)
    if q > 0: d.ellipse([S / 2 - 22 * q, S / 2 - 22 * q, S / 2 + 22 * q, S / 2 + 22 * q], fill=GOLD + (255,))
    ic = cross_icon(34, 100, INK, 5)
    if q > 0.6: im.alpha_composite(fade(ic, (q - 0.6) / 0.4), (S // 2 - 17, S // 2 - 15))
    return im

def g_list(ov, t):
    a, b = WT(42) - 0.1, 27.0
    if not (a <= t < b): return
    pin = eo(seg(t, a, a + 0.45)); v = 1 - ei(seg(t, b - 0.3, b))
    cw = 900
    rows = sum(eo(seg(t, WT(wi) - 0.25, WT(wi) + 0.1)) for wi, _, _ in LIST) + 0.55 * eo(seg(t, WT(60) - 0.25, WT(60) + 0.1))
    chh = int(round((280 + 112 * rows) / 16)) * 16
    card = rrect(cw, chh, 46, (22, 15, 8, 222), outline=GOLD + (210,), ow=3).copy()
    # header: "30 DIAS DE" then INTERCESSÃO
    h1 = txt("30 DIAS DE", F_XB, 46, CREAM, shadow=0, track=10)
    card.alpha_composite(h1, (40 + cw // 2 - h1.width // 2, 40 + 62 - h1.height // 2))
    if t >= WT(46) - 0.08:
        q = seg(t, WT(46) - 0.08, WT(46) + 0.3)
        s = fit("INTERCESSÃO", F_BLACK, 116, cw - 90)
        g = glow("INTERCESSÃO", F_BLACK, s, GOLD, 16)
        hh = txt("INTERCESSÃO", F_BLACK, s, GOLD2, shadow=0)
        sc = lerp(1.25, 1, eo(q))
        for im_, al in ((g, 0.5), (hh, 1.0)):
            im2 = im_.resize((int(im_.width * sc), int(im_.height * sc)))
            card.alpha_composite(fade(im2, eo(q) * al), (40 + cw // 2 - im2.width // 2, 40 + 150 - im2.height // 2))
    d = ImageDraw.Draw(card)
    d.line([40 + 330, 40 + 228, 40 + cw - 330, 40 + 228], fill=GOLD + (170,), width=3)
    for k, (wi, prep, noun) in enumerate(LIST):
        ts = WT(wi) - 0.08
        if t < ts: continue
        p = eo(seg(t, ts, ts + 0.3))
        y = 40 + 310 + k * 112
        card.alpha_composite(fade(bullet(int(round(eo(seg(t, ts, ts + 0.4)) * 10))), p), (40 + 70, y - 37))
        pt_ = txt(prep, F_SERI, 56, GOLD2, shadow=0)
        nt = txt(noun, F_BLACK, 62, CREAM, shadow=0)
        x = int(40 + 175 + (1 - p) * 60) - 36
        card.alpha_composite(fade(pt_, p), (x, y - pt_.height // 2 + 4))
        card.alpha_composite(fade(nt, p), (x + pt_.width - 50, y - nt.height // 2))
    if t >= WT(60) - 0.08:
        q = eo(seg(t, WT(60) - 0.08, WT(60) + 0.35))
        ft = txt("que você trouxer", F_SERI, 52, (220, 205, 180), shadow=0)
        card.alpha_composite(fade(ft, q), (40 + 175 + 74 + 30 - 36, 40 + 310 + 4 * 112 + 62 - ft.height // 2))
    put(ov, card, W / 2, 800 + card.height / 2 + (1 - pin) * 260 + (1 - v) * 200, pin * v)

def g_orar(ov, t):
    a, b = WT(71) - 0.1, 34.32
    if not (a <= t < b): return
    v = 1 - ei(seg(t, b - 0.22, b)); bl = seg(t, b - 0.22, b) * 10
    up = eio(seg(t, WT(77) - 0.05, WT(77) + 0.3))
    p = eo(seg(t, a, a + 0.3))
    put(ov, txt("30 DIAS", F_BLACK, 170, CREAM, shadow=0.8), W / 2, 1080 + (1 - p) * 40 - up * 60, p * v * (1 - 0.4 * up),
        lerp(1.3, 1, p) * (1 - 0.25 * up), (1 - p) * 8 + bl)
    if t >= WT(73) - 0.08:
        q = eo(seg(t, WT(73) - 0.08, WT(73) + 0.3))
        put(ov, txt("com um compromisso", F_SERI, 70, CREAM, shadow=0.8), W / 2, 1215 - up * 70, q * v * (1 - 0.4 * up), 1 - 0.15 * up, bl)
    if t >= WT(76) - 0.08:
        q = eo(seg(t, WT(76) - 0.08, WT(76) + 0.3))
        put(ov, txt("simples:", F_SER, 84, GOLD2, shadow=0.8), W / 2, 1305 - up * 80, q * v * (1 - 0.4 * up), 1 - 0.15 * up, bl)
    t0 = WT(77) - 0.04
    if t >= t0:
        q = seg(t, t0, t0 + 0.22)
        s = 300
        br = 1 + 0.02 * math.sin((t - t0) * 5)
        put(ov, glow("ORAR", F_BLACK, s, GOLD, 34), W / 2, 1480, 0.85 * eo(q) * v, 1.04 * br)
        put(ov, txt("ORAR", F_BLACK, s, GOLD2, stroke=5, sfill=(60, 36, 6), shadow=0.8), W / 2, 1480, eo(q) * v,
            lerp(2.4, 1, eo(q)) * br, (1 - eo(q)) * 12 + bl)

SEM = [(78, "PRESSA"), (80, "ENROLAÇÃO"), (82, "DISCURSO LONGO")]
def g_sem(ov, t):
    a, b = WT(78) - 0.1, 38.25
    if not (a <= t < b): return
    v = 1 - ei(seg(t, b - 0.3, b)); bl = seg(t, b - 0.3, b) * 10
    for k, (wi, noun) in enumerate(SEM):
        ts = WT(wi) - 0.08
        if t < ts: continue
        p = eback(seg(t, ts, ts + 0.35), 1.6)
        q = eo(seg(t, ts, ts + 0.25))
        nxt = SEM[k + 1][0] if k + 1 < len(SEM) else None
        dim = 1 - 0.45 * eo(seg(t, WT(nxt) - 0.08, WT(nxt) + 0.2)) if nxt else 1
        y = 1080 + k * 175
        sm = txt("sem", F_SER, 70, GOLD2, shadow=0.8)
        s = fit(noun, F_BLACK, 104, 760)
        nt = txt(noun, F_BLACK, s, CREAM, shadow=0.8)
        tot = sm.width + nt.width - 70
        x0 = W / 2 - tot / 2 + (1 - q) * 80
        put(ov, sm, x0 + sm.width / 2, y + 8, q * v * dim, 1, bl)
        put(ov, nt, x0 + sm.width - 70 + nt.width / 2, y, q * v * dim, 0.85 + 0.15 * p, (1 - q) * 6 + bl)
        # gold rule under each line
        put(ov, Image.new("RGBA", (int(tot * 0.5 * eo(seg(t, ts + 0.15, ts + 0.5))) + 2, 3), GOLD + (255,)), W / 2, y + 78, q * v * dim * 0.8)

def g_final(ov, t):
    a = WT(85) - 0.1
    if t < a: return
    out = eio(seg(t, 40.05, 40.6))
    p1 = eo(seg(t, a, a + 0.35))
    y1 = 1210 - out * 120
    if out < 1:
        put(ov, txt("Só você", F_SER, 150, CREAM, shadow=0.8), W / 2, y1 + (1 - p1) * 30, p1 * (1 - out), 1, (1 - p1) * 6 + out * 12)
        if t >= WT(87) - 0.08:
            p = seg(t, WT(87) - 0.08, WT(88) + 0.35)
            put(ov, glow("e Deus.", F_SER, 200, GOLD, 30), W / 2, y1 + 190, 0.8 * eo(p) * (1 - out), 1.03)
            put(ov, txt("e Deus.", F_SER, 200, GOLD2, shadow=0.8), W / 2, y1 + 190, eo(p) * (1 - out), lerp(1.25, 1, eo(p)), (1 - eo(p)) * 10 + out * 12)

def g_endcard(ov, t):
    a = 40.1
    if t < a: return
    q = lambda d, dur=0.45: eo(seg(t, a + d, a + d + dur))
    y = 560
    ic = cross_icon(260, int(round(eo(seg(t, a, a + 0.9)) * 25)) * 4, GOLD2, 16)
    put(ov, ic.filter(ImageFilter.GaussianBlur(14)), W / 2, y, 0.9 * q(0))
    put(ov, ic, W / 2, y, q(0))
    put(ov, txt("30 DIAS", F_BLACK, 190, CREAM, shadow=0.7), W / 2, y + 300 + (1 - q(0.25)) * 40, q(0.25), lerp(1.2, 1, q(0.25)))
    put(ov, glow("de oração", F_SER, 140, GOLD, 22), W / 2, y + 460, 0.6 * q(0.45))
    put(ov, txt("de oração", F_SER, 140, GOLD2, shadow=0.7), W / 2, y + 460 + (1 - q(0.45)) * 30, q(0.45))
    put(ov, Image.new("RGBA", (int(300 * q(0.7)) + 2, 4), GOLD + (255,)), W / 2, y + 580, q(0.7))
    put(ov, txt("1º A 30 DE JANEIRO", F_XB, 56, CREAM, shadow=0.6, track=6), W / 2, y + 660, q(0.8))
    put(ov, txt("3ª IGREJA BATISTA DE ARACRUZ", F_SB, 38, GOLD2, shadow=0.6, track=5), W / 2, y + 740, q(0.95))
    p = eback(seg(t, a + 1.2, a + 1.6), 1.8)
    text = "PARTICIPE COM SUA FAMÍLIA"
    s = fit(text, F_BLACK, 44, 700, 3)
    pw = int(tw(text, F_BLACK, s, 3)) + 100
    pulse = 1 + 0.02 * math.sin((t - a) * 6)
    put(ov, rrect(pw, 104, 52, GOLD + (255,)), W / 2, y + 900, eo(seg(t, a + 1.2, a + 1.4)), (0.6 + 0.4 * p) * pulse)
    put(ov, txt(text, F_BLACK, s, INK, shadow=0, track=3), W / 2, y + 900, eo(seg(t, a + 1.2, a + 1.4)), (0.6 + 0.4 * p) * pulse)

def g_tag(ov, t):
    a, b = 8.1, 38.3
    if not (a <= t < b): return
    v = inout(t, a, b, 0.35, 0.3)
    p = eback(seg(t, a, a + 0.4), 1.6)
    text = "30 DIAS DE ORAÇÃO"
    im = rrect(int(tw(text, F_BLACK, 28, 3)) + 92, 62, 31, (20, 13, 6, 200), outline=GOLD + (255,), ow=3, shadow=False)
    x = 70 + im.width / 2
    put(ov, im, x, 250, v, 0.7 + 0.3 * p)
    put(ov, txt(text, F_BLACK, 28, GOLD2, shadow=0, track=3), x + 16, 250, v, 0.7 + 0.3 * p)
    put(ov, cross_icon(34, 100, GOLD2, 5), x - im.width / 2 + 34, 250, v * (0.6 + 0.4 * math.sin(t * 3) ** 2) * (0.7 + 0.3 * p))

def flashes(ov, t):
    al = 0
    for t0, s_ in [(0.0, 1.0), (WT(10) - 0.02, 0.45), (6.3, 0.5), (17.3, 0.5), (27.1, 0.5), (WT(77) - 0.02, 0.5)]:
        if t0 <= t < t0 + 0.4: al = max(al, s_ * math.exp(-(t - t0) / 0.08))
    if al > 0.01: ov.alpha_composite(Image.new("RGBA", (W, H), (255, 246, 226, int(255 * al))))

def progress(ov, t):
    pw = int(W * clamp(t / TEND))
    if pw > 0: ov.alpha_composite(Image.new("RGBA", (pw, 10), GOLD + (255,)), (0, 0))

def ray_alpha(t):
    a = 0.0
    a = max(a, 0.55 * inout(t, 0.0, 2.6, 0.2, 0.3))
    a = max(a, 0.75 * inout(t, WT(10) - 0.05, 6.3, 0.25, 0.1))
    a = max(a, 0.35 * inout(t, WT(41) - 0.05, 17.3, 0.3, 0.1))
    a = max(a, 0.62 * inout(t, WT(77) - 0.05, 34.35, 0.25, 0.2))
    a = max(a, 0.6 * eo(seg(t, WT(85), WT(88) + 0.4)))
    return a

# ------------------------------------------------------------------ compose
def grade(src):
    src = ImageEnhance.Contrast(src).enhance(1.06)
    src = ImageEnhance.Color(src).enhance(1.06)
    return src.filter(ImageFilter.UnsharpMask(radius=1.1, percent=70, threshold=2))

def compose(src, t):
    base = frame_video(src, t)
    if t >= 40.0:   # end card: blur and darken the last frame
        k = eio(seg(t, 40.0, 40.7))
        if k > 0: base = base.filter(ImageFilter.GaussianBlur(14 * k))
    base = base.convert("RGBA")
    base.alpha_composite(vignette())
    ov = base
    rays(ov, ray_alpha(t), t)
    if t >= 40.0:
        k = eio(seg(t, 40.0, 40.7))
        ov.alpha_composite(Image.new("RGBA", (W, H), (22, 14, 6, int(185 * k))))
        rays(ov, 0.55 * k, t, 0.7)
    motes(ov, t, max(0.6 * inout(t, 0, 2.6, 0.3, 0.3), 0.7 * eo(seg(t, WT(85), WT(86) + 0.5))))
    g_intro(ov, t); g_joelhos(ov, t); g_church(ov, t); g_date(ov, t); g_30(ov, t); g_list(ov, t)
    g_orar(ov, t); g_sem(ov, t); g_final(ov, t); g_endcard(ov, t)
    captions(ov, t); g_tag(ov, t); light_leak(ov, t); flashes(ov, t); progress(ov, t)
    return ov.convert("RGB")

def read_frames(a, count):
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{a / FPS:.4f}", "-i", SRC, "-frames:v", str(count),
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    pr = subprocess.Popen(cmd, stdout=subprocess.PIPE); sz = SW * SH * 3
    while True:
        buf = pr.stdout.read(sz)
        if len(buf) < sz: break
        yield grade(Image.frombytes("RGB", (SW, SH), buf))
    pr.wait()

def get_frame(fi):
    fi = min(fi, NSRC - 3)
    return next(read_frames(fi, 1))

if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "preview":
        for ts in sys.argv[2:]:
            t = float(ts); fi = int(round(t * FPS))
            compose(get_frame(fi), t).save(os.path.join(D, f"prev_{ts}.png"))
    elif mode == "render":
        i, n = int(sys.argv[2]), int(sys.argv[3])
        a = NTOT * i // n; b = NTOT * (i + 1) // n
        os.makedirs(os.path.join(D, "chunks"), exist_ok=True)
        out = os.path.join(D, "chunks", f"c{i:02d}.mp4")
        enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                                "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "18",
                                "-pix_fmt", "yuv420p", out + ".tmp.mp4"], stdin=subprocess.PIPE)
        gen = read_frames(min(a, NSRC - 1), max(1, min(b, NSRC) - a)) if a < NSRC else iter(())
        last = get_frame(NSRC - 1) if a >= NSRC else None
        for fi in range(a, b):
            if fi < NSRC:
                try: last = next(gen)
                except StopIteration: pass
            enc.stdin.write(compose(last, fi / FPS).tobytes())
        enc.stdin.close(); enc.wait()
        os.replace(out + ".tmp.mp4", out)
        print("ok", i, a, b)
