"""Original audio + synthesized whoosh/impact SFX on scene landings -> sfx_mix.wav"""
import numpy as np, subprocess, wave, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import VID, LANDINGS
S = os.path.dirname(os.path.abspath(__file__))
SR = 48000
raw = subprocess.run(["ffmpeg", "-v", "error", "-i", VID, "-f", "f32le", "-ac", "2", "-ar", str(SR), "-"], capture_output=True).stdout
x = np.frombuffer(raw, np.float32).reshape(-1, 2).copy()
n = len(x)
rng = np.random.default_rng(7)
sfx = np.zeros(n, np.float32)

def onepole_lp(sig, cut):  # time-varying one-pole lowpass, cut in Hz per sample
    y = np.empty_like(sig); s = 0.0
    a = 1 - np.exp(-2 * np.pi * cut / SR)
    for i in range(len(sig)):
        s += a[i] * (sig[i] - s); y[i] = s
    return y

for k, L in enumerate(LANDINGS):
    # whoosh: 0.28 s rising filtered noise ending at the landing, quick tail
    pre, post = 0.28, 0.12
    m = int((pre + post) * SR)
    t = np.arange(m) / SR
    noise = rng.standard_normal(m).astype(np.float32)
    cut = np.where(t < pre, 300 + 5200 * (t / pre) ** 2, 5500 * np.exp(-(t - pre) / 0.05) + 300)
    w = onepole_lp(noise, cut) - onepole_lp(noise, cut * 0.25)
    env = np.where(t < pre, (t / pre) ** 2.2, np.exp(-(t - pre) / 0.045))
    w = w * env
    w /= np.abs(w).max() + 1e-9
    # impact: low sine thump + short click at the landing
    tt = np.arange(int(0.25 * SR)) / SR
    thump = np.sin(2 * np.pi * (75 * tt - 30 * tt ** 2 / 0.25 / 2)) * np.exp(-tt / 0.07)
    click = rng.standard_normal(len(tt)) * np.exp(-tt / 0.004) * 0.5
    hit = (thump + click).astype(np.float32)
    s0 = int((L - pre) * SR)
    seg = 0.10 * w
    a, b = max(0, s0), min(n, s0 + m)
    sfx[a:b] += seg[a - s0:b - s0]
    h0 = int(L * SR)
    hb = min(n, h0 + len(hit))
    sfx[h0:hb] += 0.16 * hit[:hb - h0]

mix = x + sfx[:, None]
pk = np.abs(mix).max()
if pk > 0.98: mix *= 0.98 / pk
pcm = (np.clip(mix, -1, 1) * 32767).astype(np.int16)
with wave.open(os.path.join(S, "sfx_mix.wav"), "wb") as f:
    f.setnchannels(2); f.setsampwidth(2); f.setframerate(SR); f.writeframes(pcm.tobytes())
print("ok", n / SR)
