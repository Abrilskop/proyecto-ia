"""
01_eda.py - Analisis exploratorio (criterio 7 de la rubrica).
Genera graficos en resultados/eda/ y un resumen en texto.
Uso:  python src/01_eda.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from comun import RESULTADOS, cargar_dataset

SALIDA = RESULTADOS / "eda"
SALIDA.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.dpi": 130, "font.size": 10})

df = cargar_dataset(forzar=True)
df["n_palabras"] = df["text"].astype(str).str.split().str.len()
lineas = [f"Total de tweets: {len(df)}"]

# 1. Distribucion de clases por idioma
tab = pd.crosstab(df["idioma"], df["sexista"], normalize="index") * 100
tab.plot(kind="bar", stacked=True, color=["#9db4c0", "#c0392b"], figsize=(6, 4))
plt.ylabel("% de tweets"); plt.title("Sexismo por idioma (etiqueta dura)")
plt.legend(["No sexista", "Sexista"]); plt.xticks(rotation=0)
plt.tight_layout(); plt.savefig(SALIDA / "1_clases_por_idioma.png"); plt.close()
lineas.append("Tweets por idioma:\n" + df["idioma"].value_counts().to_string())
lineas.append("% sexista por idioma:\n" + tab.round(1).to_string())

# 2. Intencion (directo vs indirecto) dentro de los sexistas
con = df[df["sexista"] == 1]
imp = pd.crosstab(con["idioma"], con["directo"], normalize="index") * 100
imp.plot(kind="bar", stacked=True, color=["#e67e22", "#8e44ad"], figsize=(6, 4))
plt.ylabel("% de tweets sexistas"); plt.title("Intencion: directo vs reportado/juicio")
plt.legend(["Indirecto (reportado/juicio)", "Directo"]); plt.xticks(rotation=0)
plt.tight_layout(); plt.savefig(SALIDA / "2_intencion.png"); plt.close()
lineas.append("% directo dentro de los sexistas:\n" + imp.round(1).to_string())

# 3. Longitud de los tweets
fig, ax = plt.subplots(figsize=(6, 4))
for s, g in df.groupby("idioma"):
    ax.hist(g["n_palabras"].clip(upper=80), bins=40, alpha=0.6, label=s)
ax.set_xlabel("Palabras por tweet"); ax.set_ylabel("Frecuencia")
ax.set_title("Longitud de los tweets"); ax.legend()
plt.tight_layout(); plt.savefig(SALIDA / "3_longitud.png"); plt.close()
lineas.append("Palabras por tweet:\n" + df.groupby("idioma")["n_palabras"].describe().round(1).to_string())

# 4. Desacuerdo entre anotadores: cuantos de los 6 dijeron SI
votos = pd.crosstab(df["votos_si"], df["idioma"])
votos.plot(kind="bar", figsize=(6, 4), color=["#2980b9", "#27ae60"])
plt.xlabel("Anotadores (de 6) que vieron sexismo"); plt.ylabel("Tweets")
plt.title("Grado de acuerdo de los anotadores"); plt.xticks(rotation=0)
plt.tight_layout(); plt.savefig(SALIDA / "4_votos_anotadores.png"); plt.close()
unanimes = df["votos_si"].isin([0, 6]).mean() * 100
empates = (df["votos_si"] == 3).mean() * 100
ambiguos = df["votos_si"].isin([2, 3, 4]).mean() * 100
lineas.append("Tweets segun cuantos anotadores (de 6) vieron sexismo:\n" + votos.to_string())
lineas.append(f"Unanimes (0 o 6 votos): {unanimes:.1f}% | Empates 3-3: {empates:.1f}% | "
              f"Zona ambigua (2-4 votos): {ambiguos:.1f}%")

# 5. Sesgo de anotacion por genero: % de SI de anotadoras vs anotadores
filas = []
for _, r in df.iterrows():
    if r["genero_anotadores"]:
        for g, v in zip(r["genero_anotadores"], r["votos"]):
            filas.append((g, v == "YES"))
gen = pd.DataFrame(filas, columns=["genero", "si"]).groupby("genero")["si"].mean() * 100
gen.plot(kind="bar", color=["#d35400", "#2c3e50"], figsize=(5, 4))
plt.ylabel("% de votos 'sexista'"); plt.title("Votos de sexismo segun genero del anotador")
plt.xticks(rotation=0); plt.tight_layout(); plt.savefig(SALIDA / "5_genero_anotadores.png"); plt.close()
lineas.append("% de votos 'sexista' por genero del anotador:\n" + gen.round(1).to_string())

part = pd.crosstab(df["particion"], df["sexista"])
lineas.append("Particiones (filas) x sexista (columnas):\n" + part.to_string())

resumen = "\n\n".join(lineas)
(SALIDA / "resumen_eda.txt").write_text(resumen, encoding="utf-8")
print(resumen)
print(f"\nGraficos guardados en {SALIDA}")
