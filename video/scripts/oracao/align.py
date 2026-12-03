"""Corrected transcript phrases -> per-word timings (voiced-time proportional within each phrase)."""
import wave, numpy as np, json, re, os
D = os.path.dirname(os.path.abspath(__file__))
PH = [
    (0.20, 2.50, "Janeiro é mês de recomeço."),
    (3.34, 6.22, "E recomeço bom começa de joelhos."),
    (6.54, 7.86, "A gente quer orar com você."),
    (8.05, 12.13, "A Terceira Igreja Batista de Aracruz comunica a todos os membros e congregados:"),
    (12.41, 14.14, "de 1º a 30 de janeiro"),
    (14.40, 17.11, "estaremos realizando 30 dias de oração."),
    (17.48, 20.17, "Serão 30 dias de intercessão pela igreja,"),
    (20.45, 22.56, "pelas famílias, pelos enfermos,"),
    (22.86, 24.17, "pela nossa cidade"),
    (24.57, 26.71, "e por cada nome que você trouxer."),
    (27.36, 30.38, "Convidamos cada irmão a participar com sua família."),
    (30.88, 33.25, "30 dias com um compromisso simples:"),
    (33.44, 33.90, "Orar."),
    (34.37, 35.21, "Sem pressa,"),
    (35.38, 36.39, "sem enrolação,"),
    (36.66, 37.88, "sem discurso longo."),
    (38.43, 39.73, "Só você e Deus."),
]
SPOKEN = {"1º": "primeiro", "30": "trinta"}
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
        core = re.sub(r"[^\wÀ-úº]", "", t)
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
