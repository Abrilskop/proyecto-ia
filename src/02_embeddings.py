"""
02_embeddings.py - Pasa cada texto por el Transformer CONGELADO y guarda
un vector (embedding) por texto. Se hace UNA sola vez por combinacion
modelo x entrada (aqui solo texto: los tweets no traen hilo), y ademas mide VRAM y tiempo (criterio 8).

Por que congelado: no calculamos gradientes (torch.no_grad), asi que
la memoria es mucho menor que en un fine-tuning.

Uso:  python src/02_embeddings.py
"""
import time

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from comun import CACHE, MAX_TOKENS, MODELOS, RESULTADOS, cargar_dataset, fijar_semillas, guardar_json

fijar_semillas()
dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
print("Dispositivo:", dispositivo, torch.cuda.get_device_name(0) if dispositivo == "cuda" else "")

df = cargar_dataset()
textos = df["text"].astype(str).tolist()
contextos = df["contexto"].astype(str).tolist()
COMBINACIONES = [("beto", "texto"), ("xlmr", "texto"), ("twxlmr", "texto")]
LOTE = 64
import json
_prev = RESULTADOS / "recursos_embeddings.json"
mediciones = json.loads(_prev.read_text(encoding="utf-8")) if _prev.exists() else {}


@torch.no_grad()
def extraer(nombre, entrada):
    tok = AutoTokenizer.from_pretrained(MODELOS[nombre])
    modelo = AutoModel.from_pretrained(MODELOS[nombre]).to(dispositivo).eval()
    if dispositivo == "cuda":
        torch.cuda.reset_peak_memory_stats()
    vectores, t0 = [], time.perf_counter()
    for i in range(0, len(textos), LOTE):
        a = textos[i:i + LOTE]
        b = contextos[i:i + LOTE] if entrada == "contexto" else None
        if b is not None:
            b = [c if c else " " for c in b]
        # [CLS] texto [SEP] contexto [SEP]; si no entra en 256 tokens se
        # recorta lo mas largo (casi siempre el contexto)
        enc = tok(a, b, truncation="longest_first", max_length=MAX_TOKENS,
                  padding=True, return_tensors="pt").to(dispositivo)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=dispositivo == "cuda"):
            salida = modelo(**enc).last_hidden_state
        # mean pooling: promedio de los tokens reales (sin el padding)
        mascara = enc["attention_mask"].unsqueeze(-1).float()
        vec = (salida.float() * mascara).sum(1) / mascara.sum(1)
        vectores.append(vec.cpu().numpy())
        print(f"\r  {nombre}/{entrada}: {min(i + LOTE, len(textos))}/{len(textos)}", end="")
    seg = time.perf_counter() - t0
    X = np.concatenate(vectores).astype(np.float32)
    np.save(CACHE / f"emb_{nombre}_{entrada}.npy", X)
    mediciones[f"{nombre}_{entrada}"] = {
        "modelo": MODELOS[nombre],
        "parametros_millones": round(sum(p.numel() for p in modelo.parameters()) / 1e6, 1),
        "segundos_totales": round(seg, 1),
        "ms_por_texto": round(1000 * seg / len(textos), 2),
        "vram_pico_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if dispositivo == "cuda" else None,
        "dimension": int(X.shape[1]),
    }
    print(f"\n  -> {mediciones[f'{nombre}_{entrada}']}")
    del modelo
    if dispositivo == "cuda":
        torch.cuda.empty_cache()


for nombre, entrada in COMBINACIONES:
    if (CACHE / f"emb_{nombre}_{entrada}.npy").exists():
        print(f"Ya existe emb_{nombre}_{entrada}, lo salto")
        continue
    extraer(nombre, entrada)

guardar_json(mediciones, RESULTADOS / "recursos_embeddings.json")
print("Listo. Mediciones en resultados/recursos_embeddings.json")
