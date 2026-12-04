"""
comun.py - Funciones compartidas por todos los scripts.

Dataset: EXIST 2025 (sEXism Identification in Social neTworks), tweets en
espanol e ingles, cada uno etiquetado por 6 anotadores.

Aqui se hace la preparacion de datos:
  1. Encontrar y cargar EXIST2025_training.json y EXIST2025_dev.json
     (el test oficial NO trae etiquetas: se evalua solo en la web EvALL)
  2. Convertir los votos de los 6 anotadores en etiquetas SUAVES y duras
  3. Partir en train / validacion / prueba (70/15/15)
"""
import json
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
RESULTADOS = RAIZ / "resultados"
CACHE = RAIZ / "cache"
SEMILLA = 42

# Transformers encoder-only que usamos CONGELADOS
MODELOS = {
    "beto": "dccuchile/bert-base-spanish-wwm-cased",       # solo espanol
    "xlmr": "FacebookAI/xlm-roberta-base",                  # multilingue general
    "twxlmr": "cardiffnlp/twitter-xlm-roberta-base",       # multilingue preentrenado en tweets
}
MODELO_ZEROSHOT = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"
MAX_TOKENS = 128  # los tweets son cortos


def fijar_semillas(semilla=SEMILLA):
    """Reproducibilidad: misma semilla en todas las librerias."""
    random.seed(semilla)
    np.random.seed(semilla)
    os.environ["PYTHONHASHSEED"] = str(semilla)
    try:
        import torch
        torch.manual_seed(semilla)
        torch.cuda.manual_seed_all(semilla)
    except ImportError:
        pass


def _buscar(nombre):
    """Busca el archivo en datos/ o en la carpeta hermana EXIST2021-2025_datasets."""
    for base in (RAIZ / "datos", RAIZ.parent / "EXIST2021-2025_datasets"):
        if base.exists():
            # solo el dataset de TWEETS (el de memes tiene archivos con el mismo nombre)
            hallados = sorted(h for h in base.rglob(nombre) if "Tweets" in str(h) or base.name == "datos")
            if hallados:
                return hallados[0]
    raise FileNotFoundError(f"No encontre {nombre}. Ponlo en datos/ o junto a la carpeta del proyecto.")


def _a_filas(ruta):
    datos = json.loads(Path(ruta).read_text(encoding="utf-8"))
    filas = []
    for r in datos.values():
        t1 = r["labels_task1_1"]                    # YES / NO de cada anotador
        t2 = r["labels_task1_2"]                    # DIRECT / REPORTED / JUDGEMENTAL / -
        n = len(t1)
        n_si = sum(v == "YES" for v in t1)
        n_directo = sum(v == "DIRECT" for v in t2)
        filas.append({
            "id": str(r["id_EXIST"]),
            "idioma": r["lang"],
            "text": r["tweet"],
            "n_anotadores": n,
            "votos_si": n_si,
            # etiqueta SUAVE: proporcion de anotadores que vieron sexismo
            "sexista_soft": n_si / n,
            # etiqueta dura: mayoria estricta (un empate 3-3 cuenta como NO)
            "sexista": int(n_si / n > 0.5),
            # Tarea 2: de quienes vieron sexismo, cuantos dicen que es DIRECTO
            # (vs. reportado o de juicio, que es una forma mas indirecta)
            "directo_soft": (n_directo / n_si) if n_si else 0.0,
            "directo": int(n_si and n_directo / n_si > 0.5),
            "genero_anotadores": r.get("gender_annotators"),
            "votos": t1,
        })
    return filas


def cargar_dataset(forzar=False):
    """Devuelve el dataframe listo y con la columna 'particion'.
    La primera vez lo calcula y lo guarda en cache/dataset.pkl."""
    CACHE.mkdir(exist_ok=True)
    archivo = CACHE / "dataset.pkl"
    if archivo.exists() and not forzar:
        return pd.read_pickle(archivo)
    rutas = [_buscar("EXIST2025_training.json"), _buscar("EXIST2025_dev.json")]
    for r in rutas:
        print("Leyendo", r)
    df = pd.DataFrame(_a_filas(rutas[0]) + _a_filas(rutas[1]))
    df["contexto"] = ""  # los tweets de EXIST no traen hilo conversacional
    df = particionar(df)
    df.to_pickle(archivo)
    print(f"Total: {len(df)} tweets")
    print(df["particion"].value_counts().to_string())
    return df


def particionar(df):
    """70/15/15 estratificado por idioma + etiqueta, con semilla fija."""
    from sklearn.model_selection import train_test_split
    estrato = df["idioma"] + "_" + df["sexista"].astype(str)
    resto, test = train_test_split(df.index, test_size=0.15, stratify=estrato, random_state=SEMILLA)
    train, val = train_test_split(resto, test_size=0.15 / 0.85, stratify=estrato[resto], random_state=SEMILLA)
    df = df.copy()
    df["particion"] = "train"
    df.loc[val, "particion"] = "val"
    df.loc[test, "particion"] = "test"
    return df


def guardar_json(obj, ruta):
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
