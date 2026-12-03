import sherpa_onnx, wave, numpy as np, json, sys
M = "/tmp/claude-0/-home-user-Caf-/3d2cfe43-ecd7-576c-8584-c31c704c1391/scratchpad/models/sherpa-onnx-whisper-small/"
D = "/tmp/claude-0/-home-user-Caf-/3d2cfe43-ecd7-576c-8584-c31c704c1391/scratchpad/ed3/"
rec = sherpa_onnx.OfflineRecognizer.from_whisper(
    encoder=M + "small-encoder.onnx", decoder=M + "small-decoder.onnx", tokens=M + "small-tokens.txt",
    language="pt", num_threads=4, enable_token_timestamps=True, enable_segment_timestamps=True)
w = wave.open(D + "a16.wav"); sr = w.getframerate()
x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
# chunk boundaries at silence midpoints, chunks <= 25 s
sil = [(2.474,3.377),(6.194,6.570),(12.187,12.434),(14.112,14.428),(17.090,17.505),(20.147,20.477),(22.536,22.887),(24.148,24.603),(26.762,27.387),(34.049,34.391),(37.872,38.460)]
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
