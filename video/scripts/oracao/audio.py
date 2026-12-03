"""Music bed (ducked under voice) + SFX synced to graphics -> bed.wav (stereo 48k)."""
import numpy as np, json, os, subprocess, wave
D = os.path.dirname(os.path.abspath(__file__))
SR = 48000
DUR = 1287 / 30
N = int(DUR * SR)
WORDS = json.load(open(os.path.join(D, "words.json")))["words"]
def WT(i): return WORDS[i]["s"]
rng = np.random.default_rng(11)
t_all = np.arange(N) / SR

def note(m): return 440 * 2 ** ((m - 69) / 12)
def env_adsr(n, a, d, s, r):
    e = np.ones(n) * s
    A, Dd, R = int(a * SR), int(d * SR), int(r * SR)
    e[:A] = np.linspace(0, 1, A) if A else e[:A]
    e[A:A + Dd] = np.linspace(1, s, len(e[A:A + Dd]))
    if R: e[-R:] *= np.linspace(1, 0, R)
    return e
def add(buf, x, at, gain=1.0, pan=0.0):
    i = max(0, int(at * SR)); j = min(N, i + len(x))
    if j <= i: return
    seg_ = x[:j - i] * gain
    buf[i:j, 0] += seg_ * (1 - max(0, pan)); buf[i:j, 1] += seg_ * (1 + min(0, pan))
def lp(x, a):  # one-pole lowpass, a in (0,1)
    y = np.empty_like(x); s = 0.0
    for i in range(len(x)): s += a * (x[i] - s); y[i] = s
    return y

# ---------------- music (warm worship bed, 76 bpm, C - G/B - Am - F)
BPM = 76; beat = 60 / BPM; bar = 4 * beat
prog = [[48, 55, 64, 67], [47, 55, 62, 67], [45, 52, 60, 64], [41, 53, 57, 60]]
mus = np.zeros((N, 2))
k = 0; tt = 0.0
while tt < DUR + 2:
    ch = prog[k % 4]
    n = int((bar + 0.6) * SR); t = np.arange(n) / SR
    e = env_adsr(n, 0.9, 0.6, 0.85, 1.0)
    s = np.zeros(n)
    for m in ch[1:]:
        for det in (-0.1, 0.1):
            f = note(m + 12) * (1 + det / 100)
            s += sum(np.sin(2 * np.pi * f * h * t + h) / h ** 1.9 for h in (1, 2, 3))
    trem = 1 + 0.08 * np.sin(2 * np.pi * 0.25 * t)
    add(mus, s * e * trem * 0.016, tt, 1, -0.35); add(mus, s * e * trem * 0.016, tt + 0.012, 1, 0.35)
    bn = int(bar * SR); bt = np.arange(bn) / SR
    add(mus, np.sin(2 * np.pi * note(ch[0] - 12) * bt) * env_adsr(bn, 0.05, 0.5, 0.7, 0.4) * 0.11, tt)
    # felt-piano arpeggio (8ths)
    arp = [ch[0] + 24, ch[1] + 24, ch[2] + 12, ch[3] + 12, ch[2] + 24, ch[3] + 12, ch[2] + 12, ch[1] + 24]
    pn = int(1.4 * SR); pt = np.arange(pn) / SR
    for i in range(8):
        f = note(arp[i])
        p = (np.sin(2 * np.pi * f * pt) + 0.25 * np.sin(4 * np.pi * f * pt) + 0.08 * np.sin(6 * np.pi * f * pt)) * np.exp(-pt / 0.45) * (1 - np.exp(-pt / 0.004))
        add(mus, p * 0.032, tt + i * beat / 2, 1, 0.3 if i % 2 else -0.3)
    tt += bar; k += 1
kn = int(0.45 * SR); kt = np.arange(kn) / SR
kick = np.sin(2 * np.pi * (48 * kt + 70 * (1 - np.exp(-kt / 0.035)) * 0.035)) * np.exp(-kt / 0.16)
hn = int(0.09 * SR); shk = rng.standard_normal(hn) * np.sin(np.pi * np.arange(hn) / hn) ** 2
shk = shk - lp(shk, 0.4)
i = 0
while i * beat < DUR - 2:
    tb = i * beat
    if (8.0 < tb < 30.6) or (34.3 < tb < 38.2):
        if i % 4 in (0, 2): add(mus, kick * 0.26, tb)
        add(mus, shk * 0.035, tb + beat / 2, 1, 0.3)
        add(mus, shk * 0.018, tb, 1, -0.3)
    i += 1

# ---------------- duck under voice
raw = subprocess.run(["ffmpeg", "-v", "error", "-i", os.path.join(D, "in.mp4"), "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"], capture_output=True).stdout
v = np.frombuffer(raw, np.float32)
venv = np.sqrt(np.convolve(v ** 2, np.ones(2400) / 2400, mode="same"))
venv = np.pad(venv, (0, max(0, N - len(venv))))[:N]
venv = venv / (np.percentile(venv[venv > 1e-4], 90) + 1e-9)
sm = np.clip(venv, 0, 1)
# smooth with attack/release
g = np.empty(N); s = 0
step = 48
for i in range(0, N, step):
    tgt = sm[i]; s = s + (0.5 if tgt > s else 0.02) * (tgt - s); g[i:i + step] = s
duck = 1 - 0.5 * g
mus *= duck[:, None]
# fade in/out and swell at end
fade = np.clip(t_all / 0.8, 0, 1) * np.clip((DUR - t_all) / 1.8, 0, 1)
mus *= fade[:, None]

# ---------------- sfx
sfx = np.zeros((N, 2))
def whoosh(dur=0.45, up=True):
    n = int(dur * SR); x = rng.standard_normal(n); t = np.arange(n) / n
    a = (0.02 + 0.5 * (t if up else 1 - t) ** 2)
    y = np.empty(n); s_ = 0.0
    for i in range(n): s_ += a[i] * (x[i] - s_); y[i] = s_
    y = y - lp(y, 0.02)
    e = np.sin(np.pi * t) ** 1.5
    return y * e / (np.abs(y).max() + 1e-9)
def impact():
    n = int(0.8 * SR); t = np.arange(n) / SR
    b = np.sin(2 * np.pi * (45 * t + 60 * 0.04 * (1 - np.exp(-t / 0.04)))) * np.exp(-t / 0.25)
    nz = rng.standard_normal(n) * np.exp(-t / 0.05); nz = lp(nz, 0.15)
    return b + 0.5 * nz
def pop(f=900):
    n = int(0.12 * SR); t = np.arange(n) / SR
    return np.sin(2 * np.pi * f * t * (1 + 2 * np.exp(-t / 0.01))) * np.exp(-t / 0.03)
def tick():
    n = int(0.03 * SR); t = np.arange(n) / SR
    return np.sin(2 * np.pi * 2400 * t) * np.exp(-t / 0.005)
def chime(base=76):
    n = int(1.6 * SR); t = np.arange(n) / SR; y = np.zeros(n)
    for j, m in enumerate([base, base + 4, base + 7, base + 12]):
        d = int(j * 0.06 * SR); f = note(m)
        y[d:] += np.sin(2 * np.pi * f * t[:n - d]) * np.exp(-t[:n - d] / 0.5)
    return y
def riser(dur):
    n = int(dur * SR); t = np.arange(n) / SR
    f = 200 + 1800 * (t / dur) ** 2
    ph = 2 * np.pi * np.cumsum(f) / SR
    nz = rng.standard_normal(n); nz = nz - lp(nz, 0.05)
    return (0.4 * np.sin(ph) + 0.6 * nz) * (t / dur) ** 2

def shimmer(dur=2.0):
    n = int(dur * SR); t = np.arange(n) / SR; y = np.zeros(n)
    for m in (84, 88, 91, 96, 100):
        y += np.sin(2 * np.pi * note(m) * t + m) * (0.5 + 0.5 * np.sin(2 * np.pi * (5 + m % 3) * t))
    return y * np.sin(np.pi * t / dur) ** 2 / 5
add(sfx, shimmer(2.4), 0.0, 0.10)
for i in range(7): add(sfx, tick(), WT(0) - 0.12 + i * 0.045, 0.05)
add(sfx, chime(76), WT(4), 0.05)
add(sfx, whoosh(0.4), WT(5) - 0.3, 0.07)
add(sfx, riser(0.7), WT(10) - 0.7, 0.07)
add(sfx, impact(), WT(10) - 0.02, 0.42); add(sfx, chime(72), WT(10), 0.05)
for a_ in (6.3, 17.3, 27.1): add(sfx, whoosh(0.5), a_ - 0.25, 0.09)
add(sfx, whoosh(0.4), WT(17) - 0.3, 0.07); add(sfx, pop(700), WT(18) - 0.05, 0.11); add(sfx, pop(860), WT(21) - 0.05, 0.10)
add(sfx, pop(620), WT(27) - 0.08, 0.12)
add(sfx, whoosh(0.35), WT(30) - 0.3, 0.07); add(sfx, pop(760), WT(31) - 0.05, 0.12)
add(sfx, whoosh(0.25), WT(32), 0.05); add(sfx, pop(900), WT(33) - 0.05, 0.12)
for q in np.linspace(WT(36) + 0.1, WT(38) + 0.3, 30): add(sfx, tick(), q, 0.05)
add(sfx, chime(79), WT(38) + 0.3, 0.05); add(sfx, pop(640), WT(41) - 0.06, 0.12)
add(sfx, whoosh(0.4), WT(42) - 0.35, 0.08); add(sfx, chime(74), WT(46), 0.04)
for wi in (47, 49, 51, 53, 56): add(sfx, pop(820), WT(wi) - 0.08, 0.10)
add(sfx, pop(700), WT(71) - 0.1, 0.12)
add(sfx, riser(1.2), WT(77) - 1.2, 0.08)
add(sfx, impact(), WT(77) - 0.03, 0.48); add(sfx, chime(84), WT(77), 0.06)
for wi in (78, 80, 82): add(sfx, pop(560 + wi * 3), WT(wi) - 0.08, 0.12)
add(sfx, shimmer(2.2), WT(85) - 0.2, 0.09); add(sfx, chime(79), WT(88), 0.06)
add(sfx, whoosh(0.6), 39.9, 0.07); add(sfx, chime(72), 40.15, 0.06); add(sfx, pop(700), 41.3, 0.12)

bed = mus + sfx
bed /= max(1.0, np.abs(bed).max() / 0.9)
pcm = (np.clip(bed, -1, 1) * 32767).astype(np.int16)
with wave.open(os.path.join(D, "bed.wav"), "wb") as f:
    f.setnchannels(2); f.setsampwidth(2); f.setframerate(SR); f.writeframes(pcm.tobytes())
print("bed ok", DUR)
