"""
03_entrenar.py - Entrena la cabeza de clasificacion sobre los embeddings
congelados y evalua los experimentos E1-E4 (criterios 5 y 9).

Cabeza: embedding -> 256 -> 2 salidas (sexista, directo)
Perdida: entropia cruzada binaria con etiquetas SUAVES (o duras en E4).
La perdida de intencion (directo) solo cuenta si el tweet es sexista.

Uso:  python src/03_entrenar.py
"""
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import spearmanr
from sklearn.metrics import f1_score, precision_score, recall_score

from comun import CACHE, RESULTADOS, cargar_dataset, fijar_semillas, guardar_json

dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
df = cargar_dataset()
LAMBDA_IMP = 1.0
PACIENCIA = 5
MAX_EPOCAS = 200


class Cabeza(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.red = nn.Sequential(nn.Dropout(0.2), nn.Linear(dim, 256), nn.ReLU(),
                                 nn.Dropout(0.2), nn.Linear(256, 2))

    def forward(self, x):
        return self.red(x)  # logits: [sexista, directo]


def objetivos(sub, etiquetas):
    if etiquetas == "suaves" and "sexista_soft" in sub.columns:
        y_st = sub["sexista_soft"].fillna(sub["sexista"]).values
        y_im = sub["directo_soft"].fillna(sub["directo"]).values if "directo_soft" in sub.columns else sub["directo"].values
    else:
        y_st, y_im = sub["sexista"].values, sub["directo"].values
    mascara = (sub["sexista"].values == 1).astype(np.float32)  # la intencion solo tiene sentido si es sexista
    return [torch.tensor(a, dtype=torch.float32) for a in (y_st, y_im, mascara)]


def perdida(logits, y_st, y_im, m):
    bce = nn.functional.binary_cross_entropy_with_logits
    l_st = bce(logits[:, 0], y_st)
    l_im = (bce(logits[:, 1], y_im, reduction="none") * m).sum() / m.sum().clamp(min=1)
    return l_st + LAMBDA_IMP * l_im


def ece(p, y, bins=10):
    """Expected Calibration Error: cuanto se aleja la confianza del acierto real."""
    bordes = np.linspace(0, 1, bins + 1)
    total = 0.0
    for a, b in zip(bordes[:-1], bordes[1:]):
        sel = (p >= a) & (p < b) if b < 1 else (p >= a) & (p <= b)
        if sel.any():
            total += sel.mean() * abs(p[sel].mean() - y[sel].mean())
    return float(total)


def umbrales_triaje(p, y, objetivo=0.90):
    """tau1: debajo, casi todo es 'no sexista'; tau2: encima, casi todo
    es 'sexista'. Se eligen en VALIDACION con precision >= 90%."""
    t1, t2 = 0.3, 0.7
    for t in np.arange(0.05, 0.5, 0.01):
        sel = p < t
        if sel.sum() >= 20 and (y[sel] == 0).mean() >= objetivo:
            t1 = float(t)
    for t in np.arange(0.95, 0.5, -0.01):
        sel = p > t
        if sel.sum() >= 20 and (y[sel] == 1).mean() >= objetivo:
            t2 = float(t)
    return round(t1, 2), round(t2, 2)


def correr(nombre_exp, emb, etiquetas, descripcion):
    fijar_semillas()
    X = np.load(CACHE / f"emb_{emb}.npy")
    parts = {p: df.index[df["particion"] == p] for p in ("train", "val", "test")}
    pos = {p: np.where(df["particion"].values == p)[0] for p in parts}
    Xt = {p: torch.tensor(X[pos[p]]).to(dispositivo) for p in parts}
    Y = {p: [t.to(dispositivo) for t in objetivos(df.iloc[pos[p]], etiquetas)] for p in parts}

    modelo = Cabeza(X.shape[1]).to(dispositivo)
    opt = torch.optim.AdamW(modelo.parameters(), lr=1e-3, weight_decay=1e-2)
    curva = {"train": [], "val": []}
    mejor, mejor_estado, sin_mejora = 1e9, None, 0
    t0 = time.perf_counter()
    gen = torch.Generator().manual_seed(42)
    for epoca in range(MAX_EPOCAS):
        modelo.train()
        orden = torch.randperm(len(pos["train"]), generator=gen)
        acum = 0.0
        for i in range(0, len(orden), 64):
            idx = orden[i:i + 64].to(dispositivo)
            l = perdida(modelo(Xt["train"][idx]), *[y[idx] for y in Y["train"]])
            opt.zero_grad(); l.backward(); opt.step()
            acum += l.item() * len(idx)
        modelo.eval()
        with torch.no_grad():
            lv = perdida(modelo(Xt["val"]), *Y["val"]).item()
        curva["train"].append(acum / len(orden)); curva["val"].append(lv)
        if lv < mejor - 1e-4:
            mejor, sin_mejora = lv, 0
            mejor_estado = {k: v.clone() for k, v in modelo.state_dict().items()}
        else:
            sin_mejora += 1
            if sin_mejora >= PACIENCIA:  # early stopping
                break
    seg_entreno = time.perf_counter() - t0
    modelo.load_state_dict(mejor_estado)
    modelo.eval()

    with torch.no_grad():
        p_val = torch.sigmoid(modelo(Xt["val"])).cpu().numpy()
        t0 = time.perf_counter()
        p_test = torch.sigmoid(modelo(Xt["test"])).cpu().numpy()
        ms_inf = 1000 * (time.perf_counter() - t0) / len(pos["test"])

    te = df.iloc[pos["test"]]
    y_st = te["sexista"].values
    pred_st = (p_test[:, 0] >= 0.5).astype(int)
    con = y_st == 1
    pred_im = (p_test[con, 1] >= 0.5).astype(int)
    y_im = te["directo"].values[con]

    tau1, tau2 = umbrales_triaje(p_val[:, 0], df.iloc[pos["val"]]["sexista"].values)
    p = p_test[:, 0]
    zona = np.where(p < tau1, "verde", np.where(p > tau2, "roja", "amarilla"))
    auto = zona != "amarilla"
    desacuerdo = np.minimum(te["sexista_soft"].values, 1 - te["sexista_soft"].values) \
        if "sexista_soft" in te.columns else np.full(len(te), np.nan)

    f1_idioma = {l: round(f1_score(y_st[te["idioma"].values == l], pred_st[te["idioma"].values == l], average="macro"), 4)
                 for l in ("es", "en")}
    m = {
        "f1_macro_por_idioma": f1_idioma,
        "experimento": nombre_exp, "descripcion": descripcion,
        "embeddings": emb, "etiquetas": etiquetas,
        "epocas": len(curva["train"]), "segundos_entrenamiento": round(seg_entreno, 2),
        "ms_inferencia_cabeza_por_texto": round(ms_inf, 4),
        "T1_sexismo": {
            "f1_macro": round(f1_score(y_st, pred_st, average="macro"), 4),
            "f1_positiva": round(f1_score(y_st, pred_st), 4),
            "precision": round(precision_score(y_st, pred_st, zero_division=0), 4),
            "recall": round(recall_score(y_st, pred_st), 4),
            "ece": round(ece(p, y_st), 4),
        },
        "T2_directo": {
            "f1_macro": round(f1_score(y_im, pred_im, average="macro"), 4) if con.any() else None,
            "n_textos": int(con.sum()),
        },
        "aprendizaje_con_desacuerdo": {
            "spearman_p_vs_soft": round(spearmanr(p, te["sexista_soft"].values).correlation, 4)
            if "sexista_soft" in te.columns else None,
        },
        "triaje": {
            "tau1": tau1, "tau2": tau2,
            "pct_verde": round(100 * (zona == "verde").mean(), 1),
            "pct_amarilla_revision": round(100 * (zona == "amarilla").mean(), 1),
            "pct_roja": round(100 * (zona == "roja").mean(), 1),
            "f1_macro_zonas_automaticas": round(f1_score(y_st[auto], pred_st[auto], average="macro"), 4) if auto.sum() else None,
            "desacuerdo_humano_medio_amarilla": round(float(np.nanmean(desacuerdo[~auto])), 4) if (~auto).any() else None,
            "desacuerdo_humano_medio_automaticas": round(float(np.nanmean(desacuerdo[auto])), 4) if auto.any() else None,
        },
    }
    carpeta = RESULTADOS / nombre_exp
    guardar_json(m, carpeta / "metricas.json")
    torch.save({"estado": mejor_estado, "dim": X.shape[1], "emb": emb, "tau": [tau1, tau2]}, carpeta / "cabeza.pt")

    # curva de aprendizaje (sobreajuste / subajuste)
    plt.figure(figsize=(6, 4))
    plt.plot(curva["train"], label="Entrenamiento"); plt.plot(curva["val"], label="Validacion")
    plt.xlabel("Epoca"); plt.ylabel("Perdida"); plt.title(f"Curva de aprendizaje - {nombre_exp}")
    plt.legend(); plt.tight_layout(); plt.savefig(carpeta / "curva_aprendizaje.png", dpi=130); plt.close()
    print(f"{nombre_exp}: F1 macro T1={m['T1_sexismo']['f1_macro']}  "
          f"T2={m['T2_directo']['f1_macro']}  revision={m['triaje']['pct_amarilla_revision']}%")
    return m


resultados = [
    correr("E1", "beto_texto", "suaves", "BETO congelado (solo espanol)"),
    correr("E2", "xlmr_texto", "suaves", "XLM-RoBERTa congelado (multilingue)"),
    correr("E3", "twxlmr_texto", "suaves", "XLM-T congelado (multilingue, tweets)"),
]
mejor = max(resultados, key=lambda r: r["T1_sexismo"]["f1_macro"])
resultados.append(correr("E4", mejor["embeddings"], "duras", f"Igual que {mejor['experimento']} pero etiquetas duras"))

# F1 por idioma del mejor modelo: BETO solo sabe espanol, la mitad es ingles
filas = [{"Exp": r["experimento"], "Descripcion": r["descripcion"],
          "F1 macro T1": r["T1_sexismo"]["f1_macro"], "F1 T1 (+)": r["T1_sexismo"]["f1_positiva"],
          "ECE": r["T1_sexismo"]["ece"], "F1 macro T2 (directo)": r["T2_directo"]["f1_macro"],
          "Spearman vs soft": r["aprendizaje_con_desacuerdo"]["spearman_p_vs_soft"],
          "F1 es": r["f1_macro_por_idioma"]["es"], "F1 en": r["f1_macro_por_idioma"]["en"], "% revision": r["triaje"]["pct_amarilla_revision"]} for r in resultados]
tabla = pd.DataFrame(filas)
tabla.to_csv(RESULTADOS / "resumen_experimentos.csv", index=False)
print("\n" + tabla.to_string(index=False))
