"""Music bed (ducked under voice) + SFX synced to graphics -> bed.wav (stereo 48k)."""
import numpy as np, json, os, subprocess, wave
D = os.path.dirname(os.path.abspath(__file__))
SR = 48000
DUR = 1669 / 30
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

# ---------------- music
BPM = 100; beat = 60 / BPM; bar = 4 * beat
prog = [[53, 57, 60, 64], [48, 52, 55, 59], [45, 48, 52, 55], [43, 47, 50, 52]]   # Fmaj7 Cmaj7 Am7 G6
mus = np.zeros((N, 2))
pad_len = 2 * bar
k = 0; tt = 0.0
while tt < DUR + 2:
    ch = prog[k % 4]
    n = int(pad_len * SR); t = np.arange(n) / SR
    e = env_adsr(n, 0.6, 0.5, 0.8, 0.8)
    s = np.zeros(n)
    for m in ch:
        for det in (-0.08, 0.08):
            f = note(m + 12) * (1 + det / 100)
            s += sum(np.sin(2 * np.pi * f * h * t + h) / h ** 1.6 for h in (1, 2, 3, 4))
    add(mus, s * e * 0.018, tt, 1, -0.3); add(mus, s * e * 0.018, tt + 0.01, 1, 0.3)
    # bass
    bn = int(bar * SR); bt = np.arange(bn) / SR
    for rep in range(2):
        b = np.sin(2 * np.pi * note(ch[0] - 12) * bt) * env_adsr(bn, 0.01, 0.3, 0.6, 0.2)
        add(mus, b * 0.10, tt + rep * bar)
    # pluck arpeggio 8ths
    arp = [ch[0] + 24, ch[1] + 24, ch[2] + 24, ch[3] + 24, ch[2] + 24, ch[1] + 24, ch[3] + 24, ch[2] + 24]
    pn = int(0.5 * SR); pt = np.arange(pn) / SR
    for i in range(16):
        f = note(arp[i % 8])
        p = (np.sin(2 * np.pi * f * pt) + 0.3 * np.sin(4 * np.pi * f * pt)) * np.exp(-pt / 0.12)
        add(mus, p * 0.035, tt + i * beat / 2, 1, 0.4 if i % 2 else -0.4)
    tt += pad_len; k += 1
# drums
kn = int(0.35 * SR); kt = np.arange(kn) / SR
kick = np.sin(2 * np.pi * (50 * kt + 90 * (1 - np.exp(-kt / 0.03)) * 0.03)) * np.exp(-kt / 0.12)
hn = int(0.06 * SR); hat = rng.standard_normal(hn) * np.exp(-np.arange(hn) / SR / 0.012)
hat = hat - lp(hat, 0.35)
cl = int(0.2 * SR); clap = rng.standard_normal(cl) * np.exp(-np.arange(cl) / SR / 0.05); clap = clap - lp(clap, 0.1)
drop = (25.3, 29.85)      # breathing moment: no drums
i = 0
while i * beat < DUR - 1.2:
    tb = i * beat
    if 2.4 < tb and not (drop[0] <= tb < drop[1]):
        if i % 4 in (0, 2): add(mus, kick * 0.30, tb)
        if i % 4 in (1, 3): add(mus, clap * 0.05, tb)
        add(mus, hat * 0.05, tb + beat / 2, 1, 0.3)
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
duck = 1 - 0.55 * g
mus *= duck[:, None]
# fade in/out and swell at end
fade = np.clip(t_all / 0.8, 0, 1) * np.clip((DUR - t_all) / 1.4, 0, 1)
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

add(sfx, riser(0.75), WT(9) - 0.75, 0.10)
add(sfx, impact(), WT(9), 0.45)
for a in (8.3, 19.95, 29.55, 42.15): add(sfx, whoosh(0.5), a - 0.25, 0.10)
for k_, ts in enumerate([WT(11), WT(12), WT(14), WT(16), WT(16) + 0.55]): add(sfx, pop(700 + k_ * 90), ts, 0.10)
add(sfx, impact(), WT(36) - 0.02, 0.42)
add(sfx, whoosh(0.4), WT(37) - 0.3, 0.09)
add(sfx, pop(620), WT(38), 0.12); add(sfx, whoosh(0.3), WT(39), 0.06); add(sfx, pop(820), WT(40), 0.12)
add(sfx, pop(560), WT(56) - 0.05, 0.14); add(sfx, pop(760), WT(58) - 0.05, 0.14)
for q in np.arange(WT(63), WT(66) + 0.2, 0.1): add(sfx, tick(), q, 0.06)
add(sfx, chime(72), WT(70), 0.05)
add(sfx, whoosh(0.45), WT(76) - 0.35, 0.09)
for wi in (78, 80, 81, 82, 86): add(sfx, pop(980), WT(wi), 0.11)
add(sfx, whoosh(0.25, False), WORDS[90]["e"], 0.08); add(sfx, whoosh(0.25, False), WORDS[93]["e"] - 0.05, 0.08)
add(sfx, whoosh(0.35), WT(94) - 0.2, 0.09)
add(sfx, chime(79), WT(99), 0.06)
add(sfx, pop(640), WT(107) - 0.1, 0.12); add(sfx, pop(840), WT(113) - 0.08, 0.13); add(sfx, tick(), WT(113) + 0.7, 0.25)
add(sfx, whoosh(0.45), WT(117) - 0.35, 0.09)
add(sfx, riser(0.6), WT(138) - 0.6, 0.08)
add(sfx, impact(), WT(138), 0.45); add(sfx, chime(84), WT(138) + 0.05, 0.07)
add(sfx, chime(72), 53.75, 0.05)

bed = mus + sfx
bed /= max(1.0, np.abs(bed).max() / 0.9)
pcm = (np.clip(bed, -1, 1) * 32767).astype(np.int16)
with wave.open(os.path.join(D, "bed.wav"), "wb") as f:
    f.setnchannels(2); f.setsampwidth(2); f.setframerate(SR); f.writeframes(pcm.tobytes())
print("bed ok", DUR)
