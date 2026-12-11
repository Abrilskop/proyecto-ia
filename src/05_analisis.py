"""
05_analisis.py - Analisis final para el Entregable III (criterios 3 y 10 de la rubrica).

No vuelve a entrenar nada: usa los embeddings guardados en cache/ y las cabezas de
resultados/E3 (etiquetas suaves) y resultados/E4 (etiquetas duras).

Genera en resultados/analisis/:
  1. Matriz de confusion del mejor modelo (E3)
  2. Tasa de error segun cuantos anotadores (de 6) vieron sexismo -> ¿falla donde los humanos dudan?
  3. Errores por idioma (falsos positivos y falsos negativos)
  4. Sesgo de perspectiva: ¿el modelo coincide mas con las anotadoras o con los anotadores?
  5. Calibracion contra las etiquetas SUAVES (cierra la hipotesis H2) + diagrama de fiabilidad
  6. Temperature scaling (Guo et al., 2017) como mejora de calibracion
Y en cache/ (NO se sube a GitHub, porque contiene tweets del dataset):
  7. Los errores mas confiados (falsos positivos y negativos) para el analisis cualitativo

Uso:  python src/05_analisis.py
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import confusion_matrix, f1_score

from comun import CACHE, RESULTADOS, cargar_dataset, guardar_json

SALIDA = RESULTADOS / "analisis"
SALIDA.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.dpi": 130, "font.size": 10})


# ------------------------------------------------------------------ utilidades
def cargar_cabeza(exp):
    """Lee la cabeza entrenada (.pt) y la devuelve como matrices numpy."""
    import torch
    ck = torch.load(RESULTADOS / exp / "cabeza.pt", map_location="cpu")
    w = {k: v.numpy() for k, v in ck["estado"].items()}
    return w, ck["emb"], ck["tau"]


def predecir(w, X):
    """Misma red que en 03_entrenar.py (el dropout no actua en inferencia)."""
    h = np.maximum(X @ w["red.1.weight"].T + w["red.1.bias"], 0)
    logits = h @ w["red.4.weight"].T + w["red.4.bias"]
    return logits  # columnas: [sexista, directo]


def sigmoide(z):
    return 1 / (1 + np.exp(-z))


def ece(p, y, bins=10):
    """Error de calibracion esperado: y puede ser 0/1 (ECE clasico) o la etiqueta suave."""
    bordes = np.linspace(0, 1, bins + 1)
    total = 0.0
    for a, b in zip(bordes[:-1], bordes[1:]):
        sel = (p >= a) & ((p < b) if b < 1 else (p <= b))
        if sel.any():
            total += sel.mean() * abs(p[sel].mean() - y[sel].mean())
    return float(total)


def ce_suave(p, s, eps=1e-7):
    """Entropia cruzada contra la etiqueta suave (cuanto se aleja p de la proporcion de anotadores)."""
    p = np.clip(p, eps, 1 - eps)
    return float(-np.mean(s * np.log(p) + (1 - s) * np.log(1 - p)))


def ajustar_temperatura(z_val, y_val):
    """Temperature scaling: busca T que minimiza la log-perdida en VALIDACION."""
    mejor_t, mejor = 1.0, 1e9
    for t in np.linspace(0.25, 5, 96):
        perdida = ce_suave(sigmoide(z_val / t), y_val)
        if perdida < mejor:
            mejor_t, mejor = float(t), perdida
    return mejor_t


def votos_por_genero(fila, genero):
    pares = [(g, v) for g, v in zip(fila["genero_anotadores"] or [], fila["votos"]) if g == genero]
    return np.mean([v == "YES" for _, v in pares]) if pares else np.nan


# ------------------------------------------------------------------ datos y predicciones
df = cargar_dataset()
pos = {p: np.where(df["particion"].values == p)[0] for p in ("val", "test")}
te, va = df.iloc[pos["test"]].copy(), df.iloc[pos["val"]].copy()
y, s = te["sexista"].values, te["sexista_soft"].values

modelos = {}
for exp in ("E3", "E4"):
    w, emb, tau = cargar_cabeza(exp)
    X = np.load(CACHE / f"emb_{emb}.npy").astype(np.float32)
    modelos[exp] = {"z_test": predecir(w, X[pos["test"]])[:, 0],
                    "z_val": predecir(w, X[pos["val"]])[:, 0], "tau": tau}

z = modelos["E3"]["z_test"]
p = sigmoide(z)
pred = (p >= 0.5).astype(int)
te["p"], te["pred"] = p, pred
te["error"] = (pred != y).astype(int)
res = {"modelo": "E3 (XLM-T congelado, etiquetas suaves)", "n_test": int(len(te))}

# 1. Matriz de confusion ------------------------------------------------------
cm = confusion_matrix(y, pred)
fig, ax = plt.subplots(figsize=(4.4, 3.8))
ax.imshow(cm, cmap="Blues")
for i in range(2):
    for j in range(2):
        ax.text(j, i, f"{cm[i, j]}\n({cm[i, j] / cm.sum():.0%})", ha="center", va="center",
                color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=11)
ax.set_xticks([0, 1], ["No sexista", "Sexista"]); ax.set_yticks([0, 1], ["No sexista", "Sexista"])
ax.set_xlabel("Prediccion del modelo"); ax.set_ylabel("Etiqueta (mayoria de anotadores)")
ax.set_title("Matriz de confusion - E3 (prueba)")
plt.tight_layout(); plt.savefig(SALIDA / "1_matriz_confusion.png"); plt.close()
tn, fp, fn, tp = cm.ravel()
res["matriz_confusion"] = {"VN": int(tn), "FP": int(fp), "FN": int(fn), "VP": int(tp),
                           "tasa_falsos_positivos": round(fp / (fp + tn), 4),
                           "tasa_falsos_negativos": round(fn / (fn + tp), 4)}

# 2. Error segun el acuerdo humano -------------------------------------------
por_votos = te.groupby("votos_si").agg(n=("error", "size"), tasa_error=("error", "mean"))
fig, ax = plt.subplots(figsize=(6, 3.8))
colores = ["#27ae60" if v in (0, 6) else "#f1c40f" if v in (2, 3, 4) else "#95a5a6" for v in por_votos.index]
ax.bar(por_votos.index.astype(str), por_votos["tasa_error"] * 100, color=colores)
for x, (n, t) in enumerate(zip(por_votos["n"], por_votos["tasa_error"])):
    ax.text(x, t * 100 + 1, f"{t:.0%}\nn={n}", ha="center", fontsize=8)
ax.set_ylim(0, por_votos["tasa_error"].max() * 100 + 12)
ax.set_xlabel("Anotadores (de 6) que vieron sexismo"); ax.set_ylabel("Tasa de error del modelo (%)")
ax.set_title("El modelo se equivoca donde los humanos discrepan")
plt.tight_layout(); plt.savefig(SALIDA / "2_error_por_acuerdo.png"); plt.close()
unanimes = te["votos_si"].isin([0, 6])
ambiguos = te["votos_si"].isin([2, 3, 4])
res["error_segun_acuerdo"] = {
    "tasa_error_unanimes": round(float(te.loc[unanimes, "error"].mean()), 4),
    "tasa_error_ambiguos_2a4": round(float(te.loc[ambiguos, "error"].mean()), 4),
    "pct_errores_en_zona_ambigua": round(float(te.loc[te["error"] == 1, "votos_si"].isin([2, 3, 4]).mean()), 4),
    "por_votos": {int(k): {"n": int(r.n), "tasa_error": round(float(r.tasa_error), 4)} for k, r in por_votos.iterrows()},
}

# 3. Errores por idioma --------------------------------------------------------
por_idioma = {}
for lang, g in te.groupby("idioma"):
    neg, posit = g["sexista"] == 0, g["sexista"] == 1
    por_idioma[lang] = {"n": int(len(g)), "f1_macro": round(f1_score(g["sexista"], g["pred"], average="macro"), 4),
                        "tasa_FP": round(float(g.loc[neg, "pred"].mean()), 4),
                        "tasa_FN": round(float(1 - g.loc[posit, "pred"].mean()), 4)}
res["errores_por_idioma"] = por_idioma

# 4. Sesgo de perspectiva: anotadoras vs anotadores -----------------------------
te["soft_F"] = te.apply(lambda r: votos_por_genero(r, "F"), axis=1)
te["soft_M"] = te.apply(lambda r: votos_por_genero(r, "M"), axis=1)
ok = te["soft_F"].notna() & te["soft_M"].notna()
g = te[ok]
y_F, y_M = (g["soft_F"] > 0.5).astype(int), (g["soft_M"] > 0.5).astype(int)
res["perspectiva_genero"] = {
    "n_tweets": int(ok.sum()),
    "pct_tweets_donde_mujeres_y_hombres_discrepan": round(float((y_F != y_M).mean()), 4),
    "pct_votos_sexista_anotadoras": round(float(g["soft_F"].mean()), 4),
    "pct_votos_sexista_anotadores": round(float(g["soft_M"].mean()), 4),
    "f1_macro_vs_mayoria_anotadoras": round(f1_score(y_F, g["pred"], average="macro"), 4),
    "f1_macro_vs_mayoria_anotadores": round(f1_score(y_M, g["pred"], average="macro"), 4),
    "spearman_p_vs_anotadoras": round(float(spearmanr(g["p"], g["soft_F"]).correlation), 4),
    "spearman_p_vs_anotadores": round(float(spearmanr(g["p"], g["soft_M"]).correlation), 4),
}
dis = g[y_F != y_M]
if len(dis):
    res["perspectiva_genero"]["cuando_discrepan_el_modelo_coincide_con_anotadoras"] = round(
        float((dis["pred"] == (dis["soft_F"] > 0.5)).mean()), 4)

# 5 y 6. Calibracion contra etiquetas suaves (H2) + temperature scaling ----------
cal = {}
fig, ax = plt.subplots(figsize=(5, 4.4))
ax.plot([0, 1], [0, 1], "--", color="gray", label="Calibracion perfecta")
for exp, color in (("E3", "#2980b9"), ("E4", "#c0392b")):
    zt, zv = modelos[exp]["z_test"], modelos[exp]["z_val"]
    pt = sigmoide(zt)
    T = ajustar_temperatura(zv, va["sexista"].values)
    pT = sigmoide(zt / T)
    cal[exp] = {
        "ece_vs_etiqueta_dura": round(ece(pt, y), 4),
        "ece_vs_etiqueta_suave": round(ece(pt, s), 4),
        "brier_vs_suave": round(float(np.mean((pt - s) ** 2)), 4),
        "entropia_cruzada_vs_suave": round(ce_suave(pt, s), 4),
        "temperatura_T": round(T, 2),
        "ece_vs_dura_tras_T": round(ece(pT, y), 4),
        "ece_vs_suave_tras_T": round(ece(pT, s), 4),
    }
    bordes = np.linspace(0, 1, 11)
    xs, ys = [], []
    for a, b in zip(bordes[:-1], bordes[1:]):
        sel = (pt >= a) & (pt < b)
        if sel.sum() >= 5:
            xs.append(pt[sel].mean()); ys.append(s[sel].mean())
    nombre = "E3 suaves" if exp == "E3" else "E4 duras"
    ax.plot(xs, ys, "o-", color=color, label=f"{nombre} (ECE suave {cal[exp]['ece_vs_etiqueta_suave']:.3f})")
ax.set_xlabel("Probabilidad predicha por el modelo"); ax.set_ylabel("Proporcion real de anotadores que vio sexismo")
ax.set_title("Calibracion frente a las etiquetas suaves"); ax.legend(fontsize=8)
plt.tight_layout(); plt.savefig(SALIDA / "3_calibracion_suave.png"); plt.close()
res["calibracion_H2"] = cal

# 7. Errores mas confiados (para analisis cualitativo; quedan en cache/, fuera de Git) ---
cols = ["idioma", "text", "p", "votos_si", "sexista_soft"]
fps = te[(te["pred"] == 1) & (te["sexista"] == 0)].sort_values("p", ascending=False).head(20)[cols]
fns = te[(te["pred"] == 0) & (te["sexista"] == 1)].sort_values("p").head(20)[cols]
pd.concat([fps.assign(tipo="falso_positivo"), fns.assign(tipo="falso_negativo")]) \
  .to_csv(CACHE / "errores_para_revisar.csv", index=False, encoding="utf-8-sig")

guardar_json(res, SALIDA / "metricas_analisis.json")
print(json.dumps(res, indent=2, ensure_ascii=False))
print(f"\nGraficos y metricas en {SALIDA}")
print(f"Ejemplos de errores (NO subir a GitHub) en {CACHE / 'errores_para_revisar.csv'}")
