"""SIPAT reel: dynamic camera + kinetic captions + motion graphics.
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
NSRC = 1633
TAIL = 36                       # freeze-frame tail for the end card
NTOT = NSRC + TAIL
WORDS = json.load(open(os.path.join(D, "words.json")))["words"]
def WT(i): return WORDS[i]["s"]
def WE(i): return WORDS[i]["e"]

GOLD = (232, 178, 64)
GOLD2 = (255, 214, 110)
NAVY = (12, 24, 44)
WHITE = (255, 255, 255)
RED = (235, 52, 52)
FI = "/usr/share/fonts/opentype/inter/"
F_BLACK = FI + "Inter-Black.otf"
F_XB = FI + "Inter-ExtraBold.otf"
F_B = FI + "Inter-Bold.otf"
F_SB = FI + "Inter-SemiBold.otf"
F_M = FI + "Inter-Medium.otf"
F_SER = "/usr/share/fonts/truetype/liberation/LiberationSerif-BoldItalic.ttf"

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
    """visibility 0..1: fades in after a, out before b"""
    return eo(seg(t, a, a + fin)) * (1 - ei(seg(t, b - fout, b)))

# ------------------------------------------------------------------ text helpers
@lru_cache(maxsize=None)
def font(path, size): return ImageFont.truetype(path, size)

@lru_cache(maxsize=4096)
def txt(text, path, size, fill=WHITE, stroke=0, sfill=(0, 0, 0), shadow=0.55, track=0):
    f = font(path, size)
    if track:
        widths = [f.getlength(c) for c in text]
        tw = int(sum(widths) + track * (len(text) - 1))
    else:
        tw = int(f.getlength(text))
    asc, desc = f.getmetrics()
    pad = stroke + 30
    im = Image.new("RGBA", (tw + 2 * pad, asc + desc + 2 * pad), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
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
        draw(ImageDraw.Draw(sh), (0, 0, 0, int(255 * shadow)), stroke, (0, 0, 0, int(255 * shadow)), (0, int(size * 0.06)))
        sh = sh.filter(ImageFilter.GaussianBlur(max(3, size * 0.07)))
        im.alpha_composite(sh)
    draw(d, fill + (255,) if len(fill) == 3 else fill, stroke, sfill + (255,) if len(sfill) == 3 else sfill)
    return im

def tw(text, path, size, track=0):
    f = font(path, size)
    return sum(f.getlength(c) for c in text) + track * (len(text) - 1) if track else f.getlength(text)

def fit(text, path, size, maxw, track=0):
    while size > 20 and tw(text, path, size, track) > maxw: size -= 2
    return size

def put(ov, im, cx, cy, alpha=1.0, scale=1.0, blur=0.0, rot=0.0):
    """composite RGBA `im` centred at (cx, cy) with transforms."""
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
    # clip to canvas
    x0, y0 = max(0, x), max(0, y); x1, y1 = min(ov.width, x + im.width), min(ov.height, y + im.height)
    if x1 <= x0 or y1 <= y0: return
    ov.alpha_composite(im.crop((x0 - x, y0 - y, x1 - x, y1 - y)), (x0, y0))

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

# ------------------------------------------------------------------ camera
WALKS = [(0.0, 2.6), (8.3, 11.6), (19.95, 22.2), (29.55, 31.6), (42.15, 44.6)]
PH = [(0.0, 4.82), (4.82, 8.42), (8.42, 12.79), (12.79, 13.47), (13.47, 16.55), (16.55, 20.03), (20.03, 23.36),
      (23.36, 25.26), (25.26, 29.82), (29.82, 36.11), (36.11, 38.03), (38.03, 39.51), (39.51, 42.18),
      (42.18, 45.2), (45.2, 49.4), (49.4, 53.0), (53.0, 99)]
BASEZ = [1.06, 1.06, 1.06, 1.40, 1.16, 1.04, 1.06, 1.20, 1.10, 1.06, 1.12, 1.24, 1.08, 1.06, 1.16, 1.22, 1.12]
SHAKES = [(4.36, 22), (12.8, 26), (53.22, 22)]

def camera(t):
    for a, b in WALKS:
        if a <= t < b:
            p = eio(seg(t, a, b))
            # find the phrase base zoom at the end of the walk so it lands continuous
            k = max(i for i, (s, e) in enumerate(PH) if s <= b - 0.01)
            z_end = BASEZ[k] + 0.03 * seg(b, *PH[k])
            return lerp(1.62, z_end, p), lerp(0.43, 0.33, p)
    k = max(i for i, (s, e) in enumerate(PH) if s <= t)
    s, e = PH[k]
    z = BASEZ[k] + 0.03 * seg(t, s, min(e, 56))
    if k == 8:  # breathe in/out on "desacelerar, respirar"
        z = 1.10 + 0.05 * math.sin(2 * math.pi * (t - 25.26) / 2.6)
    if k == 16:  # finale: gentle pull back
        z = lerp(1.14, 1.0, eio(seg(t, 53.0, 55.4)))
    return z, 0.33

def shake(t):
    dx = dy = 0.0
    for t0, amp in SHAKES:
        if t0 <= t < t0 + 0.45:
            d = t - t0; k = amp * math.exp(-d / 0.09)
            dx += k * math.sin(d * 95); dy += k * math.cos(d * 77)
    return dx, dy

def frame_video(src, t):
    z, cy = camera(t)
    dx, dy = shake(t)
    cw, ch = SW / z, SH / z
    x0 = (SW - cw) / 2 + dx * SW / W
    y0 = clamp(SH * cy - ch * 0.42, 0, SH - ch) + dy * SH / H
    x0 = clamp(x0, 0, SW - cw); y0 = clamp(y0, 0, SH - ch)
    im = src.resize((W, H), Image.BICUBIC, box=(x0, y0, x0 + cw, y0 + ch))
    return im

# ------------------------------------------------------------------ static layers
@lru_cache(maxsize=1)
def vignette():
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    r = ((xx / W - 0.5) ** 2 * 1.4 + (yy / H - 0.5) ** 2) / 0.32
    a = np.clip(r, 0, 1) ** 2.6 * 85
    grad = np.clip((yy / H - 0.55) / 0.45, 0, 1) ** 1.4 * 110   # bottom darkening for text
    top = np.clip((0.12 - yy / H) / 0.12, 0, 1) * 60
    al = np.clip(a + grad + top, 0, 200).astype(np.uint8)
    im = Image.new("RGBA", (W, H), (6, 8, 14, 0)); im.putalpha(Image.fromarray(al)); return im

# ------------------------------------------------------------------ captions
CAP_OFF = [(4.25, 8.45), (12.72, 16.55), (20.25, 42.2), (42.55, 45.2), (45.2, 49.4), (52.98, 99)]
def build_pages():
    pages = []
    phrase_ends = [e for s, e in PH]
    cur = []
    for i, w in enumerate(WORDS):
        cur.append(i)
        txt_ = " ".join(WORDS[j]["w"] for j in cur)
        end_phrase = any(abs(WORDS[i]["e"] - pe) < 0.25 for pe in phrase_ends) or w["w"][-1] in ".,:!?"
        nxt_long = i + 1 < len(WORDS) and len(txt_) + 1 + len(WORDS[i + 1]["w"]) > 17
        if len(cur) >= 3 or end_phrase or nxt_long:
            pages.append(cur); cur = []
    if cur: pages.append(cur)
    out = []
    for k, pg in enumerate(pages):
        s = WORDS[pg[0]]["s"] - 0.06
        e = WORDS[pg[-1]]["e"] + 0.25
        if k + 1 < len(pages): e = min(e, WORDS[pages[k + 1][0]]["s"] - 0.06)
        out.append((s, e, pg))
    return out
PAGES = build_pages()

def clean(w): return w.strip(",.:!?").upper()

def captions(ov, t):
    for a, b in CAP_OFF:
        if a <= t < b: return
    for s, e, pg in PAGES:
        if s <= t < e:
            big = t >= 49.3
            size0 = 92 if big else 80
            words = [clean(WORDS[i]["w"]) for i in pg]
            line = " ".join(words)
            size = fit(line, F_BLACK, size0, 860)
            sp = font(F_BLACK, size).getlength(" ") + 6
            widths = [tw(w_, F_BLACK, size) * 1.1 for w_ in words]
            total = sum(widths) + sp * (len(words) - 1)
            x = W / 2 - total / 2
            cy = 1330
            pin = eback(seg(t, s, s + 0.16), 2.0)
            for w_, wd, i in zip(words, widths, pg):
                active = WORDS[i]["s"] <= t < (WORDS[i]["e"] + 0.05)
                said = t >= WORDS[i]["s"]
                col = GOLD2 if active else WHITE
                im = txt(w_, F_BLACK, size, col, stroke=8, sfill=(0, 0, 0), shadow=0.6)
                sc = (0.82 + 0.18 * pin) * (1.10 if active else 1.0)
                al = 1.0 if said else 0.85
                put(ov, im, x + wd / 2, cy - (6 if active else 0), al, sc)
                x += wd + sp
            return

# ------------------------------------------------------------------ graphics
def g_hook(ov, t):
    a, b = 0.25, 4.3
    if not (a <= t < b): return
    v = inout(t, a, b, 0.3, 0.2)
    pill_w = 560
    p = eback(seg(t, a, a + 0.4), 1.8)
    im = rrect(pill_w, 92, 46, GOLD + (255,))
    put(ov, im, W / 2, 1160, v, 0.6 + 0.4 * p)
    put(ov, txt("✦  CONVITE ESPECIAL  ✦", F_BLACK, 38, NAVY, shadow=0, track=3), W / 2, 1160, v, 0.6 + 0.4 * p)

SIPAT = "SIPAT"
SUFFIX = ["EMANA", "NTERNA DE", "REVENÇÃO DE", "CIDENTES DO", "RABALHO"]
SUF_T = [WT(11), WT(12), WT(14), WT(16), WT(16) + 0.55]
def g_sipat(ov, t):
    t0 = WT(9) + 0.02          # slam on "SIPAT"
    if not (t0 <= t < 8.5): return
    out_p = seg(t, 8.0, 8.45)
    big, small = 230, 124
    f = font(F_BLACK, big)
    wbig = [f.getlength(c) for c in SIPAT]
    gap = 14
    total = sum(wbig) + gap * 4
    xs_h = []; x = W / 2 - total / 2
    for wd in wbig: xs_h.append(x + wd / 2); x += wd + gap
    col_x, col_y0, row = 128, 840, 148
    morph = eio(seg(t, 4.95, 5.4))
    # dark panel behind the column
    if morph > 0:
        pan = Image.new("RGBA", (W, 860), (0, 0, 0, 0))
        arr = np.zeros((860, W), np.float32)
        arr += np.clip(1 - np.linspace(0, 1, W)[None, :] * 1.05, 0, 1) * 175
        pan.putalpha(Image.fromarray(arr.astype(np.uint8)))
        pan = Image.composite(Image.new("RGBA", pan.size, (6, 10, 22, 255)), Image.new("RGBA", pan.size, (0, 0, 0, 0)), pan.getchannel("A"))
        put(ov, pan, W / 2 - (1 - morph) * 300 - out_p * 600, col_y0 + 2 * row, morph * (1 - out_p))
    for i, c in enumerate(SIPAT):
        ti = t0 + i * 0.045
        if t < ti: continue
        sl = seg(t, ti, ti + 0.22)
        sc_slam = lerp(2.4, 1.0, eo(sl))
        bl = (1 - eo(sl)) * 8
        x = lerp(xs_h[i], col_x, morph); y = lerp(1180, col_y0 + i * row, morph)
        size_sc = lerp(1.0, small / big, morph)
        x -= out_p * 700 * (1 + i * 0.15)
        im = txt(c, F_BLACK, big, GOLD2, stroke=0, shadow=0.7)
        put(ov, im, x, y, eo(sl) * (1 - out_p), sc_slam * size_sc, bl)
    # suffix words
    for i, (sfx, ts) in enumerate(zip(SUFFIX, SUF_T)):
        if t < ts or morph < 1: continue
        p = eo(seg(t, ts, ts + 0.3))
        im = txt(sfx, F_XB, 70, WHITE, shadow=0.7)
        lw = font(F_BLACK, small).getlength(SIPAT[i])
        x = col_x + lw / 2 + 8 + im.width / 2 - 30 + (1 - p) * 60 - out_p * 900
        put(ov, im, x, col_y0 + i * row + 14, p * (1 - out_p), 1.0, (1 - p) * 5)

def g_voce(ov, t):
    a, b = WT(36) - 0.02, 13.55
    if not (a <= t < b): return
    p = seg(t, a, a + 0.2)
    v = 1 - ei(seg(t, b - 0.18, b))
    im = txt("VOCÊ", F_BLACK, 290, GOLD2, stroke=10, sfill=(20, 14, 4), shadow=0.7)
    put(ov, im, W / 2, 1260, eo(p) * v, lerp(2.2, 1.0, eo(p)) * (1 + 0.04 * seg(t, a, b)), (1 - eo(p)) * 10 + (1 - v) * 8)

def g_date(ov, t):
    a, b = WT(37) - 0.1, 16.45
    if not (a <= t < b): return
    p = eback(seg(t, a, a + 0.45), 1.5); v = 1 - ei(seg(t, b - 0.3, b))
    cw, chh = 780, 470
    card = Image.new("RGBA", (cw + 80, chh + 80), (0, 0, 0, 0))
    card.alpha_composite(rrect(cw, chh, 44, (255, 255, 255, 250)), (0, 0))
    d = ImageDraw.Draw(card)
    d.rounded_rectangle([40, 40, 40 + cw - 1, 40 + 130], 44, fill=GOLD + (255,))
    d.rectangle([40, 40 + 90, 40 + cw - 1, 40 + 130], fill=GOLD + (255,))
    for rx in (220, 660):  # calendar rings
        d.rounded_rectangle([rx - 12, 18, rx + 12, 78], 10, fill=NAVY + (255,))
    hd = txt("NOVEMBRO", F_BLACK, 64, NAVY, shadow=0, track=8)
    card.alpha_composite(hd, (40 + cw // 2 - hd.width // 2, 40 + 65 - hd.height // 2))
    n1 = txt("24", F_BLACK, 190, NAVY, shadow=0)
    if t >= WT(38):
        q = eback(seg(t, WT(38), WT(38) + 0.3), 2)
        im = n1.resize((max(1, int(n1.width * q)), max(1, int(n1.height * q))))
        card.alpha_composite(im, (40 + 190 - im.width // 2, 40 + 300 - im.height // 2))
    if t >= WT(39):  # arrow draws
        q = eo(seg(t, WT(39), WT(40)))
        x0, x1 = 40 + 320, 40 + 320 + int(140 * q)
        d.line([x0, 40 + 300, x1, 40 + 300], fill=GOLD + (255,), width=16)
        if q > 0.9:
            d.polygon([(x1 + 22, 40 + 300), (x1 - 14, 40 + 270), (x1 - 14, 40 + 330)], fill=GOLD + (255,))
    if t >= WT(40):
        q = eback(seg(t, WT(40), WT(40) + 0.3), 2)
        n = int(round(lerp(24, 27, eo(seg(t, WT(40), WT(40) + 0.35)))))
        im = txt(str(n), F_BLACK, 190, (200, 40, 40) if False else NAVY, shadow=0)
        im = im.resize((max(1, int(im.width * q)), max(1, int(im.height * q))))
        card.alpha_composite(im, (40 + cw - 190 - im.width // 2, 40 + 300 - im.height // 2))
    if t >= WT(43):
        q = eo(seg(t, WT(43), WT(43) + 0.3))
        ft = txt("acontece a SIPAT", F_SER, 50, (90, 90, 100), shadow=0)
        f2 = ft.copy(); f2.putalpha(ft.getchannel("A").point(lambda x_: int(x_ * q)))
        card.alpha_composite(f2, (40 + cw // 2 - ft.width // 2, 40 + 420 - ft.height // 2))
    put(ov, card, W / 2, 1250 + (1 - v) * 120, min(1, eo(seg(t, a, a + 0.2))) * v, 0.7 + 0.3 * p)

def stat_tile(num, label_lines, q_num):
    tw_, th_ = 420, 400
    im = rrect(tw_, th_, 40, NAVY + (232,), outline=GOLD + (255,), ow=4).copy()
    n = txt(num, F_BLACK, 190, GOLD2, shadow=0.4)
    n = n.resize((max(1, int(n.width * q_num)), max(1, int(n.height * q_num))))
    im.alpha_composite(n, (40 + tw_ // 2 - n.width // 2, 40 + 150 - n.height // 2))
    y = 40 + 280
    for ln in label_lines:
        s = fit(ln, F_BLACK, 50, tw_ - 50)
        l = txt(ln, F_BLACK, s, WHITE, shadow=0, track=2)
        im.alpha_composite(l, (40 + tw_ // 2 - l.width // 2, y - l.height // 2)); y += s + 8
    return im

def g_stats(ov, t):
    a, b = 20.3, 23.3
    if not (a <= t < b): return
    v = 1 - ei(seg(t, b - 0.25, b))
    t1, t2 = WT(56) - 0.05, WT(58) - 0.05
    if t >= t1:
        p = eback(seg(t, t1, t1 + 0.4), 1.8)
        n = int(round(lerp(0, 4, eo(seg(t, t1, t1 + 0.5)))))
        put(ov, stat_tile(str(n), ["DIAS"], 1.0), 300, 1250 + (1 - eo(seg(t, t1, t1 + 0.3))) * 160, v * eo(seg(t, t1, t1 + 0.2)), 0.6 + 0.4 * p)
    if t >= t2:
        p = eback(seg(t, t2, t2 + 0.4), 1.8)
        n = int(round(lerp(0, 2, eo(seg(t, t2, t2 + 0.5)))))
        put(ov, stat_tile(str(n), ["MASSOTERAPEUTAS", "POR DIA"], 1.0), 780, 1250 + (1 - eo(seg(t, t2, t2 + 0.3))) * 160, v * eo(seg(t, t2, t2 + 0.2)), 0.6 + 0.4 * p)

def g_timer(ov, t):
    a, b = 23.4, 25.25
    if not (a <= t < b): return
    p = eback(seg(t, a, a + 0.4), 1.8); v = 1 - ei(seg(t, b - 0.25, b))
    S = 460
    im = Image.new("RGBA", (S + 80, S + 80), (0, 0, 0, 0))
    im.alpha_composite(rrect(S, S, S // 2, NAVY + (225,)), (0, 0))
    d = ImageDraw.Draw(im)
    bb = [40 + 34, 40 + 34, 40 + S - 34, 40 + S - 34]
    d.arc(bb, 0, 360, fill=(255, 255, 255, 60), width=22)
    q = eio(seg(t, WT(63), WT(66) + 0.2))
    if q > 0: d.arc(bb, -90, -90 + 360 * q, fill=GOLD + (255,), width=22)
    n = int(round(20 * q))
    nt = txt(str(n), F_BLACK, 170, WHITE, shadow=0)
    im.alpha_composite(nt, (40 + S // 2 - nt.width // 2, 40 + S // 2 - 40 - nt.height // 2))
    mt = txt("MIN", F_BLACK, 52, GOLD2, shadow=0, track=6)
    im.alpha_composite(mt, (40 + S // 2 - mt.width // 2, 40 + S // 2 + 75 - mt.height // 2))
    put(ov, im, W / 2, 1230, eo(seg(t, a, a + 0.2)) * v, 0.5 + 0.5 * p)
    lab = txt("por sessão", F_SER, 62, WHITE, shadow=0.7)
    q2 = eo(seg(t, WT(66), WT(66) + 0.3))
    put(ov, lab, W / 2, 1530 - (1 - q2) * 30, q2 * v)

def g_verbs(ov, t):
    a, b = WT(69) - 0.1, 29.85
    if not (a <= t < b): return
    v = 1 - ei(seg(t, b - 0.3, b)); bl = seg(t, b - 0.3, b) * 8
    items = [(WT(69), "desacelerar", F_SER, 104, WHITE, 1030),
             (WT(70), "RESPIRAR", F_BLACK, 170, GOLD2, 1200),
             (WT(72), "voltar melhor", F_XB, 100, WHITE, 1380)]
    for ts, s_, fp, sz, col, y in items:
        if t < ts - 0.05: continue
        p = seg(t, ts - 0.05, ts + 0.3)
        sz2 = fit(s_, fp, sz, 940)
        im = txt(s_, fp, sz2, col, shadow=0.75)
        sc = 1.0
        if s_ == "RESPIRAR":
            sc = 1 + 0.05 * math.sin(2 * math.pi * (t - ts) / 1.6)
            gl = txt(s_, fp, sz2, GOLD, shadow=0).filter(ImageFilter.GaussianBlur(16))
            put(ov, gl, W / 2, y, 0.55 * eo(p) * v, sc * 1.02)
        put(ov, im, W / 2, y + (1 - eo(p)) * 40, eo(p) * v, sc * lerp(0.9, 1, eo(p)), (1 - eo(p)) * 6 + bl)
    if t >= WT(74):
        p = eo(seg(t, WT(74), WT(74) + 0.3))
        put(ov, txt("AO TRABALHO", F_BLACK, 48, GOLD2, shadow=0.7, track=8), W / 2, 1480, p * v)

MENU = [("Massagem relaxante", 78), ("Ventosaterapia", 80), ("Bambuterapia", 81), ("Massagem nos pés", 82), ("Eletroterapia", 86)]
@lru_cache(maxsize=8)
def check_icon(q100):
    q = q100 / 100
    S = 76; im = Image.new("RGBA", (S, S), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    d.ellipse([2, 2, S - 3, S - 3], fill=GOLD + (255,))
    pts = [(20, 39), (33, 52), (57, 26)]
    if q > 0:
        l1 = min(1, q * 2); d.line([pts[0], (lerp(pts[0][0], pts[1][0], l1), lerp(pts[0][1], pts[1][1], l1))], fill=NAVY + (255,), width=9)
        if q > 0.5:
            l2 = (q - 0.5) * 2; d.line([pts[1], (lerp(pts[1][0], pts[2][0], l2), lerp(pts[1][1], pts[2][1], l2))], fill=NAVY + (255,), width=9)
    return im

def g_menu(ov, t):
    a, b = WT(76) - 0.15, 36.05
    if not (a <= t < b): return
    pin = eo(seg(t, a, a + 0.4)); v = 1 - ei(seg(t, b - 0.3, b))
    cw, chh = 880, 760
    cx, cy = W / 2, 1150 + (1 - pin) * 200 + (1 - v) * 200
    card = rrect(cw, chh, 46, NAVY + (225,), outline=GOLD + (200,), ow=3).copy()
    hd = txt("NO CARDÁPIO", F_BLACK, 60, GOLD2, shadow=0, track=10)
    card.alpha_composite(hd, (40 + cw // 2 - hd.width // 2, 40 + 70 - hd.height // 2))
    d = ImageDraw.Draw(card)
    d.line([40 + 300, 40 + 130, 40 + cw - 300, 40 + 130], fill=GOLD + (180,), width=3)
    for k, (name, wi) in enumerate(MENU):
        ts = WT(wi) - 0.05
        if t < ts: continue
        p = eo(seg(t, ts, ts + 0.3))
        y = 40 + 200 + k * 112
        ic = check_icon(int(round(eo(seg(t, ts + 0.05, ts + 0.35)) * 100 / 10) * 10))
        ic2 = ic.copy(); ic2.putalpha(ic.getchannel("A").point(lambda x_: int(x_ * p)))
        card.alpha_composite(ic2, (40 + 70, y - 38))
        lt = txt(name, F_B, 58, WHITE, shadow=0)
        l2 = lt.copy(); l2.putalpha(lt.getchannel("A").point(lambda x_: int(x_ * p)))
        card.alpha_composite(l2, (int(40 + 170 + (1 - p) * 60) - 30, y - lt.height // 2))
    put(ov, card, cx, cy, pin * v)

def strike_word(ov, text, y, t_in, t_strike, t_out, t):
    if t < t_in: return
    p = eo(seg(t, t_in, t_in + 0.25))
    out = seg(t, t_out, t_out + 0.25)
    s = fit(text, F_BLACK, 104, 900)
    dim = 1 - 0.45 * eo(seg(t, t_strike + 0.2, t_strike + 0.5))
    im = txt(text, F_BLACK, s, (255, 255, 255), stroke=6, sfill=(0, 0, 0), shadow=0.6)
    x = W / 2 - out * 800
    put(ov, im, x, y + (1 - p) * 30, p * dim * (1 - out))
    if t >= t_strike:
        q = eo(seg(t, t_strike, t_strike + 0.22))
        wpx = tw(text, F_BLACK, s)
        ln = Image.new("RGBA", (int(wpx * q) + 4, 16), RED + (255,))
        put(ov, ln, x - wpx / 2 + ln.width / 2, y + 8, (1 - out), 1.0, 0, 4)

def g_contrast(ov, t):
    if 36.05 <= t < 38.1:
        strike_word(ov, "PALESTRA DISTANTE", 1150, WT(89) - 0.1, WE(90), 37.85, t)
        strike_word(ov, "SLIDE", 1300, WT(93) - 0.1, WE(93) - 0.05, 37.85, t)
    a, b = WT(94) - 0.08, 39.45
    if a <= t < b:   # tarja reveal: "É MÃO NO OMBRO"
        v = 1 - ei(seg(t, b - 0.2, b))
        q = eo(seg(t, a, a + 0.3))
        s = 96; text = "É MÃO NO OMBRO"
        wpx = int(tw(text, F_BLACK, s)) + 80
        bar = Image.new("RGBA", (max(1, int(wpx * q)), 150), (8, 8, 10, 245))
        put(ov, bar, W / 2 - wpx / 2 + bar.width / 2, 1230, v)
        if q > 0.4:
            im = txt(text, F_BLACK, s, WHITE, shadow=0)
            cut = im.crop((0, 0, max(1, int(im.width * min(1, (q - 0.4) / 0.6 + 0.05))), im.height))
            put(ov, cut, W / 2 - im.width / 2 + cut.width / 2, 1230, v)
        ul = eo(seg(t, a + 0.35, a + 0.65))
        if ul > 0:
            put(ov, Image.new("RGBA", (int(wpx * 0.6 * ul) + 2, 12), GOLD + (255,)), W / 2, 1330, v)
    a, b = WT(99) - 0.08, 42.15
    if a <= t < b:
        v = 1 - ei(seg(t, b - 0.25, b))
        p = seg(t, a, a + 0.3)
        s = fit("ALÍVIO REAL", F_BLACK, 170, 940)
        gl = txt("ALÍVIO REAL", F_BLACK, s, GOLD, shadow=0).filter(ImageFilter.GaussianBlur(20))
        put(ov, gl, W / 2, 1180, 0.6 * eo(p) * v, 1.02)
        put(ov, txt("ALÍVIO REAL", F_BLACK, s, GOLD2, shadow=0.75), W / 2, 1180, eo(p) * v, lerp(1.5, 1, eo(p)), (1 - eo(p)) * 8)
        ts = WT(102) - 0.1
        if t >= ts:
            q = eo(seg(t, ts, ts + 0.3))
            put(ov, txt("no meio de um dia pesado", F_SER, 66, WHITE, shadow=0.8), W / 2, 1340 + (1 - q) * 25, q * v)

def g_cta(ov, t):
    a, b = WT(107) - 0.1, 45.15
    if not (a <= t < b): return
    v = 1 - ei(seg(t, b - 0.25, b))
    p = eback(seg(t, a, a + 0.4), 1.8)
    text = "PROCURE A EQUIPE DE TST"
    s = fit(text, F_BLACK, 52, 760)
    pw = int(tw(text, F_BLACK, s)) + 90
    pill = rrect(pw, 104, 52, (255, 255, 255, 250))
    put(ov, pill, W / 2, 1140, eo(seg(t, a, a + 0.2)) * v, 0.6 + 0.4 * p)
    put(ov, txt(text, F_BLACK, s, NAVY, shadow=0), W / 2, 1140, eo(seg(t, a, a + 0.2)) * v, 0.6 + 0.4 * p)
    t2 = WT(113) - 0.08
    if t >= t2:
        p2 = eback(seg(t, t2, t2 + 0.4), 2.0)
        press = 1 - 0.06 * math.sin(math.pi * seg(t, t2 + 0.7, t2 + 0.95))
        pulse = 1 + 0.025 * math.sin((t - t2) * 7)
        btn = rrect(820, 150, 75, GOLD + (255,))
        sc = (0.5 + 0.5 * p2) * press * pulse
        put(ov, btn, W / 2, 1320, eo(seg(t, t2, t2 + 0.15)) * v, sc)
        put(ov, txt("GARANTA SEU HORÁRIO", F_BLACK, 58, NAVY, shadow=0), W / 2, 1320, eo(seg(t, t2, t2 + 0.15)) * v, sc)
        # tap ripple
        r = seg(t, t2 + 0.7, t2 + 1.2)
        if 0 < r < 1:
            R = int(40 + 160 * eo(r))
            rp = Image.new("RGBA", (2 * R + 8, 2 * R + 8), (0, 0, 0, 0))
            ImageDraw.Draw(rp).ellipse([4, 4, 2 * R + 3, 2 * R + 3], outline=(255, 255, 255, 255), width=8)
            put(ov, rp, W / 2 + 230, 1335, (1 - r) * v)

def g_event(ov, t):
    a, b = WT(117) - 0.1, 49.35
    if not (a <= t < b): return
    v = 1 - ei(seg(t, b - 0.25, b))
    p = eback(seg(t, a, a + 0.45), 1.5)
    cw, chh = 860, 560
    card = rrect(cw, chh, 48, NAVY + (232,), outline=GOLD + (255,), ow=4).copy()
    yr = int(round(lerp(2000, 2026, eo(seg(t, WT(118) - 0.1, WT(118) + 0.6))))) if t >= WT(118) - 0.1 else None
    head = txt("SIPAT", F_BLACK, 124, WHITE, shadow=0)
    if yr is None:
        card.alpha_composite(head, (40 + cw // 2 - head.width // 2, 40 + 120 - head.height // 2))
    else:
        yt = txt(str(yr), F_BLACK, 124, GOLD2, shadow=0)
        tot = head.width + yt.width - 30
        x0 = 40 + cw // 2 - tot // 2
        card.alpha_composite(head, (x0, 40 + 120 - head.height // 2))
        card.alpha_composite(yt, (x0 + head.width - 30, 40 + 120 - yt.height // 2))
    if t >= WT(120) - 0.1:
        q = eo(seg(t, WT(120) - 0.1, WT(120) + 0.25))
        dt_ = txt("24 a 27 de novembro", F_XB, 70, WHITE, shadow=0)
        d2 = dt_.copy(); d2.putalpha(dt_.getchannel("A").point(lambda x_: int(x_ * q)))
        card.alpha_composite(d2, (40 + cw // 2 - dt_.width // 2, int(40 + 290 - dt_.height // 2 + (1 - q) * 20)))
    if t >= WT(126) - 0.1:
        q = eback(seg(t, WT(126) - 0.1, WT(126) + 0.3), 1.8)
        lt = "NA SHAIN TRADE"
        pw = int(tw(lt, F_BLACK, 50, 4)) + 80
        pl = rrect(pw, 96, 48, GOLD + (255,), shadow=False)
        tl = txt(lt, F_BLACK, 50, NAVY, shadow=0, track=4)
        sc = max(0.01, 0.6 + 0.4 * q)
        pl2 = pl.resize((max(1, int(pl.width * sc)), max(1, int(pl.height * sc))))
        tl2 = tl.resize((max(1, int(tl.width * sc)), max(1, int(tl.height * sc))))
        card.alpha_composite(pl2, (40 + cw // 2 - pl2.width // 2, 40 + 440 - pl2.height // 2))
        card.alpha_composite(tl2, (40 + cw // 2 - tl2.width // 2, 40 + 440 - tl2.height // 2))
    put(ov, card, W / 2, 1220 + (1 - v) * 150, eo(seg(t, a, a + 0.2)) * v, 0.65 + 0.35 * p)

random.seed(4)
CONF = [(random.uniform(-1, 1), random.uniform(-1.3, -0.2), random.uniform(500, 1300), random.choice([GOLD, GOLD2, WHITE, (255, 140, 60)]),
         random.uniform(8, 20), random.uniform(0, 6.28)) for _ in range(90)]
def g_end(ov, t):
    a = WT(138) - 0.05
    if t < a: return
    # darken for the end card
    dk = eio(seg(t, 54.2, 54.9))
    if dk > 0: ov.alpha_composite(Image.new("RGBA", (W, H), (6, 10, 20, int(150 * dk))))
    p = seg(t, a, a + 0.25)
    y = lerp(1220, 900, eio(seg(t, 54.3, 54.9)))
    gl = txt("PARTICIPE!", F_BLACK, 180, GOLD, shadow=0).filter(ImageFilter.GaussianBlur(22))
    put(ov, gl, W / 2, y, 0.7 * eo(p), 1.03)
    put(ov, txt("PARTICIPE!", F_BLACK, fit("PARTICIPE!", F_BLACK, 180, 960), WHITE, stroke=8, sfill=(30, 20, 0), shadow=0.7), W / 2, y, eo(p), lerp(2.3, 1, eo(p)) * (1 + 0.02 * math.sin((t - a) * 6)), (1 - eo(p)) * 10)
    # confetti burst
    ct = t - a
    if 0 < ct < 2.2:
        for vx, vy, sp, col, sz, ph in CONF:
            x = W / 2 + vx * sp * ct
            yy = 1220 + vy * sp * ct + 900 * ct * ct
            al = 1 - seg(ct, 1.2, 2.2)
            pc = Image.new("RGBA", (int(sz), int(sz * 0.55)), col + (255,))
            put(ov, pc, x, yy, al, 1.0, 0, (ph + ct * 8) * 57)
    # brand seal
    sb = seg(t, 53.7, 54.2)
    if sb > 0:
        q = eo(sb)
        put(ov, txt("SUA SEGURANÇA COMEÇA POR VOCÊ", F_BLACK, 40, GOLD2, shadow=0.6, track=3), W / 2, y + 160, q)
        put(ov, Image.new("RGBA", (int(260 * q) + 2, 4), GOLD + (255,)), W / 2, y + 230, q)
        put(ov, txt("AURÉLIA GRASIELE", F_XB, 58, WHITE, shadow=0.6, track=10), W / 2, y + 300, q)
        put(ov, txt("MASSOTERAPEUTA", F_SB, 36, GOLD2, shadow=0.6, track=14), W / 2, y + 362, q)
        put(ov, txt("SIPAT 2026 · 24 A 27 DE NOVEMBRO", F_SB, 34, WHITE, shadow=0.6, track=4), W / 2, y + 450, q * eo(seg(t, 54.4, 54.8)))

def g_tag(ov, t):
    if not (8.6 <= t < 52.9): return
    v = inout(t, 8.6, 52.9, 0.35, 0.3)
    p = eback(seg(t, 8.6, 9.0), 1.6)
    text = "SIPAT 2026"
    im = rrect(int(tw(text, F_BLACK, 30, 3)) + 70, 62, 31, (8, 12, 24, 200), outline=GOLD + (255,), ow=3, shadow=False)
    x = 70 + im.width / 2
    put(ov, im, x, 250, v, 0.7 + 0.3 * p)
    put(ov, txt(text, F_BLACK, 30, GOLD2, shadow=0, track=3), x + 12, 250, v, 0.7 + 0.3 * p)
    dot = Image.new("RGBA", (16, 16), (0, 0, 0, 0)); ImageDraw.Draw(dot).ellipse([0, 0, 15, 15], fill=(255, 70, 70, 255))
    put(ov, dot, x - im.width / 2 + 30, 250, v * (0.55 + 0.45 * math.sin(t * 5)))

def flashes(ov, t):
    al = 0
    for t0, s_ in [(0.0, 0.9), (WT(9), 0.55), (WT(36), 0.5), (WT(138), 0.6)]:
        if t0 <= t < t0 + 0.3: al = max(al, s_ * math.exp(-(t - t0) / 0.06))
    for a, b in WALKS[1:]:
        if a <= t < a + 0.2: al = max(al, 0.35 * math.exp(-(t - a) / 0.05))
    if al > 0.01: ov.alpha_composite(Image.new("RGBA", (W, H), (255, 250, 235, int(255 * al))))

def progress(ov, t):
    pw = int(W * clamp(t / (NTOT / FPS)))
    if pw > 0:
        ov.alpha_composite(Image.new("RGBA", (pw, 10), GOLD + (255,)), (0, 0))

# ------------------------------------------------------------------ compose
def grade(src):
    src = ImageEnhance.Contrast(src).enhance(1.07)
    src = ImageEnhance.Color(src).enhance(1.12)
    return src.filter(ImageFilter.UnsharpMask(radius=1.2, percent=60, threshold=2))

def compose(src, t):
    base = frame_video(src, t).convert("RGBA")
    base.alpha_composite(vignette())
    ov = base
    g_hook(ov, t); g_sipat(ov, t); g_voce(ov, t); g_date(ov, t); g_stats(ov, t); g_timer(ov, t)
    g_verbs(ov, t); g_menu(ov, t); g_contrast(ov, t); g_cta(ov, t); g_event(ov, t)
    captions(ov, t); g_tag(ov, t); g_end(ov, t); flashes(ov, t); progress(ov, t)
    return ov.convert("RGB")

def read_frames(a, count):
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{a / FPS:.4f}", "-i", SRC, "-frames:v", str(count),
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    pr = subprocess.Popen(cmd, stdout=subprocess.PIPE); sz = SW * SH * 3
    last = None
    while True:
        buf = pr.stdout.read(sz)
        if len(buf) < sz: break
        last = grade(Image.frombytes("RGB", (SW, SH), buf)); yield last
    pr.wait()

def get_frame(fi):
    fi = min(fi, NSRC - 1)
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
        gen = read_frames(min(a, NSRC - 1), max(1, min(b, NSRC) - a))
        last = get_frame(NSRC - 1) if a >= NSRC else None
        for fi in range(a, b):
            if fi < NSRC:
                try: last = next(gen)
                except StopIteration: pass
            enc.stdin.write(compose(last, fi / FPS).tobytes())
        enc.stdin.close(); enc.wait()
        os.replace(out + ".tmp.mp4", out)
        print("ok", i, a, b)
