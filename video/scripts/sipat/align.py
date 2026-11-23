"""Corrected transcript phrases -> per-word timings (voiced-time proportional within each phrase)."""
import wave, numpy as np, json, re, os
D = os.path.dirname(os.path.abspath(__file__))
PH = [
    (0.00, 4.82, "A equipe Grasiele Massoterapia convida você para participar da SIPAT."),
    (4.82, 8.42, "A Semana Interna de Prevenção de Acidentes na Shain Trade."),
    (8.42, 12.79, "Todo ano, a Shain Trade para por alguns dias para cuidar do que sustenta a operação:"),
    (12.79, 13.47, "você."),
    (13.47, 16.55, "De 24 a 27 de novembro, acontece a SIPAT,"),
    (16.55, 20.03, "a Semana Interna de Prevenção de Acidentes do Trabalho."),
    (20.03, 23.36, "São quatro dias, duas massoterapeutas por dia"),
    (23.36, 25.26, "e sessões de 20 minutos"),
    (25.26, 27.02, "para você desacelerar,"),
    (27.02, 28.02, "respirar"),
    (28.02, 29.82, "e voltar melhor ao trabalho."),
    (29.82, 30.88, "No cardápio:"),
    (30.88, 33.84, "massagem relaxante, ventosaterapia, bambuterapia,"),
    (33.84, 36.11, "massagem nos pés e eletroterapia."),
    (36.11, 38.03, "Não é palestra distante, não é slide."),
    (38.03, 39.51, "É mão no ombro."),
    (39.51, 42.18, "É alívio real no meio de um dia pesado."),
    (42.18, 45.20, "Procure a equipe de TST e garanta o seu horário."),
    (45.20, 49.40, "SIPAT 2026, de 24 a 27 de novembro, na Shain Trade."),
    (49.40, 51.46, "Sua segurança começa por você"),
    (51.46, 53.00, "e a sua saúde também."),
    (53.00, 54.43, "Participe!"),
]
SPOKEN = {"24": "vinte e quatro", "27": "vinte e sete", "20": "vinte", "2026": "dois mil e vinte e seis",
          "TST": "te esse te", "SIPAT": "sipati"}
w = wave.open(os.path.join(D, "a16.wav")); sr = w.getframerate()
x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
hop = int(0.01 * sr)
rms = np.sqrt(np.convolve(x ** 2, np.ones(hop * 2) / (hop * 2), mode="same"))[::hop]
db = 20 * np.log10(rms + 1e-6)
voiced = db > -32
words = []
for a, b, text in PH:
    toks = text.split()
    wts = []
    for t in toks:
        core = re.sub(r"[^\wÀ-ú]", "", t)
        sp = SPOKEN.get(core, core)
        wts.append(max(2, len(sp.replace(" ", "")) + 1.5))
    i0, i1 = int(a * 100), min(len(voiced), int(b * 100))
    v = voiced[i0:i1].astype(np.float32)
    if v.sum() < 5: v[:] = 1
    cum = np.concatenate([[0], np.cumsum(v)]); tot = cum[-1]
    def t_at(frac):
        k = np.searchsorted(cum, frac * tot + 0.5)
        return a + min(k, len(v)) / 100
    c = np.concatenate([[0], np.cumsum(wts)]) / sum(wts)
    for j, t in enumerate(toks):
        s, e = t_at(c[j]), t_at(c[j + 1])
        words.append(dict(w=t, s=round(s, 3), e=round(max(e, s + 0.08), 3), ph=len(words) and None))
json.dump(dict(phrases=[dict(s=a, e=b, text=t) for a, b, t in PH], words=words),
          open(os.path.join(D, "words.json"), "w"), ensure_ascii=False, indent=0)
for wd in words[:30]: print(wd["s"], wd["e"], wd["w"])
print(len(words))
