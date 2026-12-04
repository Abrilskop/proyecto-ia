"""
04_baseline_zeroshot.py - E0: modelo preentrenado SIN ajustar (baseline).
Un modelo NLI multilingue decide si el tweet tiene "contenido sexista"
Se evalua sobre la misma particion de prueba que E1-E4.

Uso:  python src/04_baseline_zeroshot.py
"""
import time

import torch
from sklearn.metrics import f1_score, precision_score, recall_score
from transformers import pipeline

from comun import MODELO_ZEROSHOT, RESULTADOS, cargar_dataset, guardar_json

df = cargar_dataset()
te = df[df["particion"] == "test"]
clf = pipeline("zero-shot-classification", model=MODELO_ZEROSHOT,
               device=0 if torch.cuda.is_available() else -1)
ETIQUETAS = ["contenido sexista", "un comentario neutral"]

t0 = time.perf_counter()
salidas = clf(te["text"].astype(str).tolist(), candidate_labels=ETIQUETAS,
              hypothesis_template="Este texto contiene {}.", batch_size=32)
seg = time.perf_counter() - t0
p = [s["scores"][s["labels"].index(ETIQUETAS[0])] for s in salidas]
pred = [int(x >= 0.5) for x in p]
y = te["sexista"].values

m = {
    "experimento": "E0", "descripcion": f"Zero-shot {MODELO_ZEROSHOT}",
    "T1_sexismo": {
        "f1_macro": round(f1_score(y, pred, average="macro"), 4),
        "f1_positiva": round(f1_score(y, pred), 4),
        "precision": round(precision_score(y, pred, zero_division=0), 4),
        "recall": round(recall_score(y, pred), 4),
    },
    "ms_por_texto": round(1000 * seg / len(te), 2),
    "vram_pico_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else None,
}
guardar_json(m, RESULTADOS / "E0" / "metricas.json")
print(m)
