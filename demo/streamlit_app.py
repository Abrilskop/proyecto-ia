"""
Sistema inteligente de apoyo a la moderación de contenido sexista (SIS070 - UAC, 2026-II).

Encoder XLM-T congelado + cabeza MLP entrenada con etiquetas suaves de EXIST 2025 (experimento E3).
Pestañas:
  1. Analizar           -> un tweet: zona de triaje + palabras que influyeron (explicabilidad por oclusión)
  2. Cola de moderación -> muchos tweets a la vez (pegar o CSV), ordenados por prioridad y descargables
  3. Cómo funciona      -> arquitectura, resultados y limitaciones
"""
from pathlib import Path
import html

import numpy as np
import pandas as pd
import streamlit as st
import torch
from transformers import AutoModel, AutoTokenizer

MODELO = "cardiffnlp/twitter-xlm-roberta-base"
MAX_TOKENS = 128
AQUI = Path(__file__).parent

st.set_page_config(page_title="Moderación de contenido sexista · SIS070", page_icon="🛡️", layout="wide")

# ----------------------------------------------------------------- estilo
st.markdown("""
<style>
.block-container {padding-top: 2rem; max-width: 1150px;}
.hero {background: linear-gradient(135deg, #1f3b63 0%, #3a6ea5 100%); color: white;
       padding: 1.6rem 2rem; border-radius: 16px; margin-bottom: 1.2rem;}
.hero h1 {color: white; font-size: 2rem; margin: 0 0 .3rem 0;}
.hero p {color: #dbe7f5; margin: 0; font-size: .95rem;}
.zona {padding: 1.1rem 1.3rem; border-radius: 12px; font-size: 1.15rem; font-weight: 600; margin-bottom: .6rem;}
.verde {background: #e8f8ef; color: #1e7e46; border-left: 6px solid #27ae60;}
.amarilla {background: #fff8e1; color: #8a6d00; border-left: 6px solid #f1c40f;}
.roja {background: #fdecea; color: #a93226; border-left: 6px solid #e74c3c;}
.palabras {line-height: 2.3rem; font-size: 1.05rem; padding: .8rem 1rem; background: #fafafa;
           border-radius: 10px; border: 1px solid #eee; color: #222;}
.palabras span {padding: .15rem .35rem; border-radius: 6px; margin: 0 .1rem;}
.nota {color: #777; font-size: .85rem;}
</style>""", unsafe_allow_html=True)


# ----------------------------------------------------------------- modelo
@st.cache_resource(show_spinner=False)  # se carga una sola vez y se comparte entre visitas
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
def predecir(textos, tok, encoder, cabeza, lote=32):
    """Devuelve una matriz (n, 2): [p_sexista, p_directo] por texto."""
    salida = []
    for i in range(0, len(textos), lote):
        enc = tok(textos[i:i + lote], truncation=True, max_length=MAX_TOKENS, padding=True, return_tensors="pt")
        h = encoder(**enc).last_hidden_state
        m = enc["attention_mask"].unsqueeze(-1).float()
        vec = (h * m).sum(1) / m.sum(1)  # mean pooling, igual que en el entrenamiento
        salida.append(torch.sigmoid(cabeza(vec)).numpy())
    return np.concatenate(salida)


def zona_de(p, t1, t2):
    if p < t1:
        return "verde", "🟢 No sexista", "Se puede publicar."
    if p > t2:
        return "roja", "🔴 Sexista", "Marcar para el moderador."
    return "amarilla", "🟡 Ambiguo", "Enviar a revisión humana: en estos casos los anotadores humanos también suelen discrepar."


def explicar(tweet, p_base, tok, encoder, cabeza):
    """Explicabilidad por oclusión: se quita cada palabra y se mide cuánto cambia la probabilidad.
    Si al quitarla la probabilidad baja, esa palabra empujaba hacia 'sexista'."""
    palabras = tweet.split()[:60]
    if len(palabras) < 2:
        return palabras, np.zeros(len(palabras))
    variantes = [" ".join(palabras[:i] + palabras[i + 1:]) for i in range(len(palabras))]
    p_sin = predecir(variantes, tok, encoder, cabeza)[:, 0]
    return palabras, p_base - p_sin


def resaltar(palabras, pesos):
    tope = max(float(np.abs(pesos).max()), 1e-6)
    trozos = []
    for w, s in zip(palabras, pesos):
        a = min(abs(s) / tope, 1.0) * 0.75
        color = f"rgba(231,76,60,{a:.2f})" if s > 0 else f"rgba(46,134,193,{a:.2f})"
        trozos.append(f'<span style="background:{color}">{html.escape(w)}</span>')
    return '<div class="palabras">' + " ".join(trozos) + "</div>"


def registrar(decision):
    tweet, p, sistema = st.session_state.ultimo
    st.session_state.historial.append({"tweet": tweet, "p_sexismo": p, "sistema": sistema, "moderador": decision})


# ----------------------------------------------------------------- cabecera
st.markdown("""
<div class="hero">
  <h1>🛡️ Apoyo inteligente a la moderación de contenido sexista</h1>
  <p>No reemplaza al moderador: le dice en qué publicaciones sí necesita pensar.
  Transformer XLM-T congelado + cabeza entrenada con etiquetas suaves de 6 anotadores (EXIST 2025).</p>
</div>""", unsafe_allow_html=True)

with st.spinner("Cargando el modelo (solo la primera vez, ~1 minuto)..."):
    tok, encoder, cabeza, (tau1, tau2) = cargar()

if "historial" not in st.session_state:
    st.session_state.historial = []  # decisiones del moderador en esta sesión

ejemplos = {
    "— escribe el tuyo —": "",
    "Estereotipo directo": "Las mujeres no saben conducir, deberían quedarse en casa.",
    "Noticia neutral": "Hoy presentamos el informe sobre la brecha salarial entre hombres y mujeres.",
    "Denuncia (reportado)": "Me dijeron en la entrevista que una mujer no podía liderar el equipo, increíble.",
    "English": "Women should stay in the kitchen where they belong.",
}

tab1, tab2, tab3 = st.tabs(["🔎 Analizar un tweet", "📋 Cola de moderación", "🧠 Cómo funciona"])

# ----------------------------------------------------------------- 1. analizar
with tab1:
    c1, c2 = st.columns([3, 2], gap="large")
    with c1:
        elegido = st.selectbox("Ejemplos", list(ejemplos))
        tweet = st.text_area("Tweet (español o inglés)", value=ejemplos[elegido], height=130,
                             placeholder="Pega aquí un tweet o comentario...")
        explicar_on = st.toggle("Mostrar qué palabras influyeron en la decisión", value=True)
        analizar = st.button("Analizar", type="primary", use_container_width=True)

    if analizar and tweet.strip():
        p_sex, p_dir = (float(x) for x in predecir([tweet], tok, encoder, cabeza)[0])
        clase, titulo, accion = zona_de(p_sex, tau1, tau2)
        if clase == "roja":
            titulo += " · directo" if p_dir >= 0.5 else " · reportado o de juicio"
        st.session_state.ultimo = (tweet, p_sex, titulo)
        st.session_state.vista = (clase, titulo, accion, p_sex, p_dir)
        st.session_state.expl = explicar(tweet, p_sex, tok, encoder, cabeza) if explicar_on else None

    if "vista" in st.session_state:
        clase, titulo, accion, p_sex, p_dir = st.session_state.vista
        with c2:
            st.markdown(f'<div class="zona {clase}">{titulo}<br>'
                        f'<span style="font-weight:400;font-size:.95rem">{accion}</span></div>', unsafe_allow_html=True)
            m1, m2 = st.columns(2)
            m1.metric("Probabilidad de sexismo", f"{p_sex:.0%}")
            m2.metric("Intención directa", f"{p_dir:.0%}" if clase == "roja" else "—")
            st.progress(p_sex)
            st.markdown(f'<p class="nota">Zona de revisión entre τ1 = {tau1:.2f} y τ2 = {tau2:.2f} '
                        f'(umbrales elegidos en validación).</p>', unsafe_allow_html=True)
        if st.session_state.get("expl"):
            palabras, pesos = st.session_state.expl
            st.markdown("##### ¿Por qué? Palabras que influyeron")
            st.markdown(resaltar(palabras, pesos), unsafe_allow_html=True)
            st.markdown('<p class="nota">🔴 Rojo: empuja hacia "sexista" · 🔵 Azul: empuja hacia "no sexista". '
                        'Se calcula quitando cada palabra y midiendo cuánto cambia la probabilidad (oclusión).</p>',
                        unsafe_allow_html=True)

        st.markdown("##### Decisión del moderador")
        b1, b2, _ = st.columns([1, 1, 3])
        if b1.button("✅ De acuerdo", use_container_width=True):
            registrar("de acuerdo")
            st.toast("Decisión registrada")
        if b2.button("❌ Corregir", use_container_width=True):
            registrar("corrige")
            st.toast("Corrección registrada: este tipo de casos sirve para mejorar el modelo")
        if st.session_state.historial:
            h = pd.DataFrame(st.session_state.historial)
            st.caption(f"Decisiones en esta sesión: {len(h)} · acuerdo con el sistema: "
                       f"{(h['moderador'] == 'de acuerdo').mean():.0%}")

# ----------------------------------------------------------------- 2. lote
with tab2:
    st.markdown("Pega varios tweets (uno por línea) o sube un CSV con una columna `text`. "
                "El sistema los ordena por prioridad para que el moderador empiece por lo que importa.")
    c1, c2 = st.columns(2)
    pegados = c1.text_area("Tweets, uno por línea", height=180, value="\n".join(v for v in ejemplos.values() if v))
    archivo = c2.file_uploader("…o sube un CSV", type="csv")
    if st.button("Procesar cola", type="primary"):
        textos = [t.strip() for t in pegados.splitlines() if t.strip()]
        if archivo is not None:
            df_in = pd.read_csv(archivo)
            col = "text" if "text" in df_in.columns else df_in.columns[0]
            textos = df_in[col].dropna().astype(str).tolist()
        textos = textos[:500]
        if textos:
            with st.spinner(f"Analizando {len(textos)} tweets..."):
                P = predecir(textos, tok, encoder, cabeza)
            orden = {"roja": 0, "amarilla": 1, "verde": 2}
            filas = []
            for t, (ps, _) in zip(textos, P):
                clase, titulo, _ = zona_de(float(ps), tau1, tau2)
                filas.append({"Zona": titulo, "Prob. sexismo": float(ps), "Tweet": t, "Prioridad": orden[clase]})
            res = pd.DataFrame(filas).sort_values(["Prioridad", "Prob. sexismo"], ascending=[True, False])
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Total", len(res))
            k2.metric("🔴 Sexistas", int((res["Prioridad"] == 0).sum()))
            k3.metric("🟡 A revisar", int((res["Prioridad"] == 1).sum()))
            k4.metric("🟢 Publicables", int((res["Prioridad"] == 2).sum()))
            st.info(f"El sistema resuelve automáticamente el {(res['Prioridad'] != 1).mean():.0%} de la cola; "
                    f"el moderador solo necesita revisar {int((res['Prioridad'] == 1).sum())} publicaciones.")
            vista = res.drop(columns="Prioridad")
            st.dataframe(vista, use_container_width=True, hide_index=True,
                         column_config={"Prob. sexismo": st.column_config.ProgressColumn(format="%.2f", min_value=0.0, max_value=1.0)})
            st.download_button("⬇️ Descargar resultados (CSV)", vista.to_csv(index=False).encode("utf-8"),
                               "cola_moderacion.csv", "text/csv")

# ----------------------------------------------------------------- 3. cómo funciona
with tab3:
    st.markdown("#### Arquitectura")
    st.image(str(AQUI / "arquitectura.png"), use_container_width=True)
    st.markdown("""
#### ¿Por qué etiquetas suaves?
En EXIST 2025 cada tweet fue etiquetado por **6 personas**. Solo el **32.9 %** de los tweets tiene acuerdo unánime y el
**37.6 %** cae en una zona ambigua (2 a 4 votos de 6). En lugar de forzar un "sí" o "no", el modelo aprende la
**proporción de anotadores** que vio sexismo, y esa duda se convierte en la zona amarilla del triaje.
""")
    st.markdown("#### Resultados en la partición de prueba (1 194 tweets)")
    st.dataframe(pd.DataFrame({
        "Experimento": ["E0 · mDeBERTa zero-shot (baseline)", "E1 · BETO congelado", "E2 · XLM-RoBERTa congelado",
                        "E3 · XLM-T congelado (este modelo)", "E4 · XLM-T con etiquetas duras"],
        "F1 macro": [0.573, 0.694, 0.735, 0.752, 0.744],
        "F1 español": [None, 0.712, 0.736, 0.762, 0.767],
        "F1 inglés": [None, 0.665, 0.726, 0.738, 0.709],
    }), use_container_width=True, hide_index=True)
    st.markdown("""
- Los tweets enviados a revisión tienen un **55 % más de desacuerdo humano** que los decididos automáticamente:
  el sistema duda donde los humanos dudan.
- Extracción de características en una RTX 5070: **menos de 5 s** para 7 958 tweets y **1.5 GB** de VRAM.

#### Limitaciones
- Demostración académica: puede equivocarse y heredar sesgos de los datos de entrenamiento.
- El 44 % de los tweets se envía a revisión humana: útil para priorizar, aún no para automatizar por completo.
- El encoder está congelado (sin ajuste fino), lo que limita el desempeño máximo.

**Código y experimentos:** [github.com/Abrilskop/proyecto-ia](https://github.com/Abrilskop/proyecto-ia) ·
Proyecto SIS070 – Inteligencia Artificial, Universidad Andina del Cusco, 2026-II.
""")
