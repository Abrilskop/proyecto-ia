"""
06_significancia.py - ¿Las diferencias entre experimentos son reales o pueden deberse al azar?

No vuelve a entrenar nada: usa los embeddings de cache/ y las cabezas de resultados/E1..E4.

1. Intervalo de confianza al 95 % del F1 macro de cada modelo (bootstrap, 2 000 remuestreos del test).
2. Diferencia de F1 entre pares de modelos con bootstrap PAREADO (los mismos tweets para ambos modelos).
3. Prueba de McNemar exacta: compara en qué tweets acierta uno y falla el otro.
4. Mismo bootstrap para el ECE contra la etiqueta suave (hipótesis H2: E3 vs. E4).

Salida: resultados/analisis/significancia.json
Uso:    python src/06_significancia.py
"""
import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import f1_score

from comun import CACHE, RESULTADOS, SEMILLA, cargar_dataset, guardar_json

B = 2000  # remuestreos bootstrap
SALIDA = RESULTADOS / "analisis"
SALIDA.mkdir(parents=True, exist_ok=True)


def cargar_cabeza(exp):
    import torch
    ck = torch.load(RESULTADOS / exp / "cabeza.pt", map_location="cpu")
    return {k: v.numpy() for k, v in ck["estado"].items()}, ck["emb"]


def prob_sexista(w, X):
    h = np.maximum(X @ w["red.1.weight"].T + w["red.1.bias"], 0)
    z = h @ w["red.4.weight"].T + w["red.4.bias"]
    return 1 / (1 + np.exp(-z[:, 0]))


def ece(p, y, bins=10):
    bordes = np.linspace(0, 1, bins + 1)
    total = 0.0
    for a, b in zip(bordes[:-1], bordes[1:]):
        sel = (p >= a) & ((p < b) if b < 1 else (p <= b))
        if sel.any():
            total += sel.mean() * abs(p[sel].mean() - y[sel].mean())
    return total


def f1m(y, pred):
    return f1_score(y, pred, average="macro")


def ic95(valores):
    return [round(float(np.percentile(valores, 2.5)), 4), round(float(np.percentile(valores, 97.5)), 4)]


df = cargar_dataset()
idx = np.where(df["particion"].values == "test")[0]
y = df["sexista"].values[idx]
s = df["sexista_soft"].values[idx]
n = len(idx)

P, PRED = {}, {}
for exp in ("E1", "E2", "E3", "E4"):
    w, emb = cargar_cabeza(exp)
    X = np.load(CACHE / f"emb_{emb}.npy").astype(np.float32)[idx]
    P[exp] = prob_sexista(w, X)
    PRED[exp] = (P[exp] >= 0.5).astype(int)

rng = np.random.default_rng(SEMILLA)
muestras = rng.integers(0, n, size=(B, n))  # los mismos remuestreos para todos los modelos (pareado)

res = {"n_test": int(n), "remuestreos_bootstrap": B, "f1_macro": {}, "comparaciones": {}}
boot_f1 = {}
for exp in P:
    boot_f1[exp] = np.array([f1m(y[m], PRED[exp][m]) for m in muestras])
    res["f1_macro"][exp] = {"valor": round(float(f1m(y, PRED[exp])), 4), "ic95": ic95(boot_f1[exp])}

for a, b in (("E3", "E2"), ("E3", "E1"), ("E3", "E4"), ("E2", "E1")):
    dif = boot_f1[a] - boot_f1[b]
    acierta_a, acierta_b = PRED[a] == y, PRED[b] == y
    solo_a, solo_b = int((acierta_a & ~acierta_b).sum()), int((~acierta_a & acierta_b).sum())
    mcnemar_p = binomtest(solo_a, solo_a + solo_b, 0.5).pvalue if solo_a + solo_b else 1.0
    res["comparaciones"][f"{a}_vs_{b}"] = {
        "diferencia_f1": round(float(f1m(y, PRED[a]) - f1m(y, PRED[b])), 4),
        "ic95_diferencia": ic95(dif),
        "p_bootstrap_una_cola": round(float((dif <= 0).mean()), 4),  # prob. de que a NO supere a b
        "mcnemar": {"solo_acierta_" + a: solo_a, "solo_acierta_" + b: solo_b, "p_valor": round(float(mcnemar_p), 4)},
    }

# H2: calibración contra la etiqueta suave, E3 (suave) vs. E4 (duro)
e3 = np.array([ece(P["E3"][m], s[m]) for m in muestras])
e4 = np.array([ece(P["E4"][m], s[m]) for m in muestras])
res["H2_ece_suave"] = {
    "E3": {"valor": round(float(ece(P["E3"], s)), 4), "ic95": ic95(e3)},
    "E4": {"valor": round(float(ece(P["E4"], s)), 4), "ic95": ic95(e4)},
    "ic95_diferencia_E4_menos_E3": ic95(e4 - e3),
    "p_bootstrap_una_cola": round(float((e4 - e3 <= 0).mean()), 4),
}

guardar_json(res, SALIDA / "significancia.json")
for exp, r in res["f1_macro"].items():
    print(f"{exp}: F1 macro {r['valor']:.4f}  IC95 {r['ic95']}")
for k, r in res["comparaciones"].items():
    print(f"{k}: dif {r['diferencia_f1']:+.4f} IC95 {r['ic95_diferencia']}  p_boot {r['p_bootstrap_una_cola']}  "
          f"McNemar p {r['mcnemar']['p_valor']}")
h = res["H2_ece_suave"]
print(f"H2 ECE suave: E3 {h['E3']['valor']} {h['E3']['ic95']} | E4 {h['E4']['valor']} {h['E4']['ic95']} | p {h['p_bootstrap_una_cola']}")
