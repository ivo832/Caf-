import sherpa_onnx, wave, numpy as np, json, sys
M = "/tmp/claude-0/-home-user-Caf-/3d2cfe43-ecd7-576c-8584-c31c704c1391/scratchpad/models/sherpa-onnx-whisper-small/"
D = "/tmp/claude-0/-home-user-Caf-/3d2cfe43-ecd7-576c-8584-c31c704c1391/scratchpad/ed2/"
rec = sherpa_onnx.OfflineRecognizer.from_whisper(
    encoder=M + "small-encoder.onnx", decoder=M + "small-decoder.onnx", tokens=M + "small-tokens.txt",
    language="pt", num_threads=4, enable_token_timestamps=True, enable_segment_timestamps=True)
w = wave.open(D + "a16.wav"); sr = w.getframerate()
x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
# chunk boundaries at silence midpoints, chunks <= 25 s
sil = [(4.716, 4.921), (8.171, 8.667), (19.823, 20.239), (23.230, 23.498),
       (25.105, 25.408), (26.844, 27.190), (27.875, 28.162), (29.579, 30.056), (30.768, 31.001), (33.772, 33.916),
       (35.977, 36.252), (37.836, 38.221), (39.369, 39.660), (41.885, 42.467)]
cuts = [0.0] + [(a + b) / 2 for a, b in sil] + [len(x) / sr]
out = []
for a, b in zip(cuts[:-1], cuts[1:]):
    s = rec.create_stream(); s.accept_waveform(sr, x[int(a * sr):int(b * sr)])
    rec.decode_stream(s); r = s.result
    toks = list(r.tokens); ts = list(r.timestamps) if r.timestamps else []
    out.append(dict(start=round(a, 3), end=round(b, 3), text=r.text.strip(),
                    tokens=toks, ts=[round(a + t, 3) for t in ts]))
    print(f"{a:6.2f}-{b:6.2f} | {r.text.strip()}", flush=True)
json.dump(out, open(D + "transcript.json", "w"), ensure_ascii=False, indent=1)
