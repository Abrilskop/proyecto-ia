"""
Demo en la nube (Streamlit) del sistema de apoyo a la moderación de contenido sexista.
Encoder XLM-T congelado + cabeza MLP entrenada con etiquetas suaves de EXIST 2025 (experimento E3).
Los pesos de la cabeza se exportaron de resultados/E3/cabeza.pt a cabeza_e3.npz (float16).
"""
from pathlib import Path

import numpy as np
import streamlit as st
import torch
from transformers import AutoModel, AutoTokenizer

MODELO = "cardiffnlp/twitter-xlm-roberta-base"
MAX_TOKENS = 128
AQUI = Path(__file__).parent

st.set_page_config(page_title="Moderación de contenido sexista", page_icon="🛡️")


@st.cache_resource  # se carga una sola vez y se reutiliza entre visitas
def cargar():
    w = np.load(AQUI / "cabeza_e3.npz")
    cabeza = torch.nn.Sequential(torch.nn.Linear(768, 256), torch.nn.ReLU(), torch.nn.Linear(256, 2))
    for capa, nombre in ((cabeza[0], "red.1"), (cabeza[2], "red.4")):
        capa.weight.data = torch.tensor(w[f"{nombre}.weight"], dtype=torch.float32)
        capa.bias.data = torch.tensor(w[f"{nombre}.bias"], dtype=torch.float32)
    tok = AutoTokenizer.from_pretrained(MODELO)
    encoder = AutoModel.from_pretrained(MODELO).eval()
    return tok, encoder, cabeza.eval(), [float(x) for x in w["tau"]]


@torch.no_grad()
def analizar(tweet, tok, encoder, cabeza):
    enc = tok([tweet], truncation=True, max_length=MAX_TOKENS, return_tensors="pt")
    h = encoder(**enc).last_hidden_state
    m = enc["attention_mask"].unsqueeze(-1).float()
    vec = (h * m).sum(1) / m.sum(1)  # mean pooling, igual que en el entrenamiento
    return torch.sigmoid(cabeza(vec))[0].tolist()


st.title("🛡️ Apoyo a la moderación de contenido sexista")
st.caption("Transformer XLM-T congelado + cabeza entrenada con etiquetas suaves (EXIST 2025, 6 anotadores por tweet). "
           "Proyecto SIS070 – Inteligencia Artificial, Universidad Andina del Cusco, 2026-II. Demostración académica.")

with st.spinner("Cargando el modelo (solo la primera vez, ~1 minuto)..."):
    tok, encoder, cabeza, (tau1, tau2) = cargar()

ejemplos = ["", "Las mujeres no saben conducir, deberían quedarse en casa.",
            "Hoy presentamos el informe sobre la brecha salarial entre hombres y mujeres.",
            "Me dijeron en la entrevista que una mujer no podía liderar el equipo, increíble.",
            "Women should stay in the kitchen where they belong."]
ej = st.selectbox("Ejemplos (opcional)", ejemplos, format_func=lambda x: x or "— escribe el tuyo —")
tweet = st.text_area("Tweet (español o inglés)", value=ej, height=120)

if st.button("Analizar", type="primary") and tweet.strip():
    p_sex, p_dir = analizar(tweet, tok, encoder, cabeza)
    if p_sex < tau1:
        st.success("🟢 **NO SEXISTA** — se puede publicar.")
    elif p_sex > tau2:
        tipo = "directo" if p_dir >= 0.5 else "reportado o de juicio"
        st.error(f"🔴 **SEXISTA** ({tipo}) — marcar para el moderador.")
    else:
        st.warning("🟡 **AMBIGUO** — enviar a revisión humana. En casos así los anotadores humanos también suelen discrepar.")
    st.progress(p_sex, text=f"Probabilidad de sexismo: {p_sex:.2f}")
    st.caption(f"Umbrales del triaje (elegidos en validación): τ1 = {tau1:.2f}, τ2 = {tau2:.2f}")
