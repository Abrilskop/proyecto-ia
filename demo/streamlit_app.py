"""
Sistema inteligente de apoyo a la moderación de contenido sexista (SIS070 - UAC, 2026-II).

Encoder XLM-T congelado + cabeza MLP entrenada con etiquetas suaves de EXIST 2025 (experimento E3).

Dos vistas en la misma app:
  * Panel principal (URL normal), con pestañas:
      1. Simulador en vivo   -> código QR + panel del moderador que se actualiza solo
      2. Analizar un tweet   -> zona de triaje + palabras que influyeron (explicabilidad por oclusión)
      3. Cola de moderación  -> muchos tweets a la vez (pegar o CSV), ordenados por prioridad
      4. Cómo funciona       -> arquitectura, resultados y limitaciones
  * Vista "red social" (URL con ?vista=red): lo que abre el público desde el celular al escanear el QR.
    Si un comentario parece sexista, antes de publicarlo se muestra un aviso ("empujón") para que lo revise.

Todas las personas conectadas comparten la misma "sala" en memoria (st.cache_resource), así el panel del
moderador ve en tiempo real lo que se comenta desde los celulares.
"""
import html
import io
import threading
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch
from transformers import AutoModel, AutoTokenizer

MODELO = "cardiffnlp/twitter-xlm-roberta-base"
MAX_TOKENS = 128
AQUI = Path(__file__).parent
ES_RED = st.query_params.get("vista") == "red"

st.set_page_config(page_title="Moderación de contenido sexista · SIS070", page_icon="🛡️",
                   layout="centered" if ES_RED else "wide")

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
.palabras {line-height: 2.1rem; font-size: 1rem; padding: .6rem .9rem; background: #fafafa;
           border-radius: 10px; border: 1px solid #eee; color: #222;}
.palabras span {padding: .12rem .3rem; border-radius: 6px; margin: 0 .08rem;}
.nota {color: #777; font-size: .85rem;}
.post {border: 1px solid #e6e6e6; border-radius: 14px; padding: 1rem 1.1rem; background: white; margin-bottom: .8rem; color: #222;}
.post .cab {font-weight: 700;} .post .meta {color: #888; font-size: .82rem;}
.comentario {border-bottom: 1px solid #f0f0f0; padding: .6rem 0; color: #222;}
.comentario b {color: #1f3b63;}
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


# Frases escritas por el equipo (no son del dataset EXIST, cuya licencia no permite mostrarlo en público).
# Mezclan casos claros y casos en los que la gente suele discrepar.
FRASES = [
    "Las mujeres son demasiado emocionales para dirigir una empresa.",
    "Mi jefe me dijo que sonriera más si quería el ascenso.",
    "Qué bien cocina, se nota que va a ser una buena esposa.",
    "El fútbol femenino también merece transmisión en televisión abierta.",
    "Típico, otra vez una mujer estacionando mal.",
    "No es por machismo, pero los hombres son mejores ingenieros.",
    "Las chicas de mi salón ganaron la olimpiada de matemática.",
    "Con esa falda, ¿qué esperaba?",
    "Me explicó durante diez minutos mi propia tesis, como si yo no la hubiera escrito.",
    "Ellas siempre exageran cuando hablan de acoso.",
]


@st.cache_resource
def sala():
    """Estado compartido por todas las personas conectadas (celulares + panel del moderador)."""
    return {"lock": threading.Lock(), "comentarios": [], "siguiente": 1,
            "avisos_mostrados": 0, "avisos_revisados": 0,
            "votos": {i: [0, 0] for i in range(len(FRASES))}}  # [sexista, no sexista] por frase


@torch.no_grad()
def predecir(textos, lote=32):
    """Devuelve una matriz (n, 2): [p_sexista, p_directo] por texto."""
    salida = []
    for i in range(0, len(textos), lote):
        enc = TOK(textos[i:i + lote], truncation=True, max_length=MAX_TOKENS, padding=True, return_tensors="pt")
        h = ENCODER(**enc).last_hidden_state
        m = enc["attention_mask"].unsqueeze(-1).float()
        vec = (h * m).sum(1) / m.sum(1)  # mean pooling, igual que en el entrenamiento
        salida.append(torch.sigmoid(CABEZA(vec)).numpy())
    return np.concatenate(salida)


def zona_de(p):
    if p < TAU1:
        return "verde", "🟢 No sexista", "Se puede publicar."
    if p > TAU2:
        return "roja", "🔴 Sexista", "Marcar para el moderador."
    return "amarilla", "🟡 Ambiguo", "Enviar a revisión humana: en estos casos los anotadores humanos también suelen discrepar."


def explicar(texto, p_base):
    """Explicabilidad por oclusión: se quita cada palabra y se mide cuánto cambia la probabilidad.
    Si al quitarla la probabilidad baja, esa palabra empujaba hacia 'sexista'."""
    palabras = texto.split()[:60]
    if len(palabras) < 2:
        return palabras, np.zeros(len(palabras))
    variantes = [" ".join(palabras[:i] + palabras[i + 1:]) for i in range(len(palabras))]
    return palabras, p_base - predecir(variantes)[:, 0]


def resaltar(palabras, pesos):
    tope = max(float(np.abs(pesos).max()) if len(pesos) else 0.0, 1e-6)
    trozos = []
    for w, s in zip(palabras, pesos):
        a = min(abs(s) / tope, 1.0) * 0.75
        color = f"rgba(231,76,60,{a:.2f})" if s > 0 else f"rgba(46,134,193,{a:.2f})"
        trozos.append(f'<span style="background:{color}">{html.escape(w)}</span>')
    return '<div class="palabras">' + " ".join(trozos) + "</div>"


def publicar(alias, texto, p, ignoro_aviso=False):
    """Guarda el comentario en la sala compartida según su zona de triaje."""
    clase, titulo, _ = zona_de(p)
    estado = {"verde": "publicado", "amarilla": "pendiente", "roja": "retenido"}[clase]
    expl = resaltar(*explicar(texto, p)) if clase != "verde" else ""
    s = sala()
    with s["lock"]:
        s["comentarios"].append({"id": s["siguiente"], "alias": alias or "Anónimo", "texto": texto, "p": p,
                                 "clase": clase, "zona": titulo, "estado": estado, "expl": expl,
                                 "ignoro_aviso": ignoro_aviso, "hora": datetime.now().strftime("%H:%M:%S")})
        s["siguiente"] += 1
        del s["comentarios"][:-300]  # memoria acotada
    return clase


def cambiar_estado(cid, nuevo):
    s = sala()
    with s["lock"]:
        for c in s["comentarios"]:
            if c["id"] == cid:
                c["estado"] = nuevo


def url_red():
    host = st.context.headers.get("host", "localhost:8501")
    esquema = "http" if host.startswith(("localhost", "127.", "192.168.", "10.")) else "https"
    return f"{esquema}://{host}/?vista=red"


with st.spinner("Cargando el modelo (solo la primera vez, ~1 minuto)..."):
    TOK, ENCODER, CABEZA, (TAU1, TAU2) = cargar()

@st.cache_data(show_spinner=False)
def prob_frases():
    return [float(x) for x in predecir(FRASES)[:, 0]]


P_FRASES = prob_frases()

NOTICIA = ("📰 **Diario Digital** · El Congreso aprueba la ley de igualdad salarial: las empresas deberán "
           "publicar la brecha de sueldos entre hombres y mujeres a partir de 2027.")

# =================================================================== VISTA RED SOCIAL (celular)
def anotar():
    """'Tú eres anotador': cada persona vota las frases, como los 6 anotadores de EXIST."""
    i = st.session_state.get("frase", 0)
    if i >= len(FRASES):
        st.success("🙌 ¡Gracias! Votaste todas las frases. Mira la pantalla: ahí se ve cuánto coincidieron ustedes con la IA.")
        if st.button("Volver a empezar"):
            st.session_state.frase = 0
            st.rerun()
        return
    st.progress(i / len(FRASES), text=f"Frase {i + 1} de {len(FRASES)}")
    st.markdown(f'<div class="post" style="font-size:1.15rem">“{html.escape(FRASES[i])}”</div>', unsafe_allow_html=True)
    st.markdown("**¿Te parece sexista?**")
    c1, c2 = st.columns(2)
    voto = None
    if c1.button("👍 Sí, es sexista", width="stretch", key=f"si{i}"):
        voto = 0
    if c2.button("👎 No es sexista", width="stretch", key=f"no{i}"):
        voto = 1
    if voto is not None:
        s = sala()
        with s["lock"]:
            s["votos"][i][voto] += 1
            si, no = s["votos"][i]
        st.session_state.ultimo_voto = (i, si, no)
        st.session_state.frase = i + 1
        st.rerun()
    if "ultimo_voto" in st.session_state:
        j, si, no = st.session_state.ultimo_voto
        clase, titulo, _ = zona_de(P_FRASES[j])
        st.info(f"Frase anterior: el **{si / (si + no):.0%}** de las personas dijo que es sexista "
                f"({si + no} votos). La IA le dio **{P_FRASES[j]:.0%}** → {titulo}.")


if ES_RED:
    t_votar, t_comentar = st.tabs(["🗳️ ¿Es sexista?", "💬 Comentar la noticia"])
    with t_votar:
        st.caption("Eres uno de los anotadores: vota y compara tu opinión con la de los demás y con la IA.")
        anotar()
    with t_comentar:
        st.markdown(f'<div class="post"><div class="cab">Diario Digital ✔️</div><div class="meta">hace 1 h</div>'
                    f'<p style="margin:.5rem 0 0 0">{NOTICIA.replace("📰 **Diario Digital** · ", "")}</p></div>',
                    unsafe_allow_html=True)
        st.caption("Simulación académica · SIS070 UAC. Los comentarios pasan por un sistema de IA de apoyo a la moderación.")

        with st.form("comentar", clear_on_submit=True):
            alias = st.text_input("Tu nombre o alias", max_chars=20, value=st.session_state.get("alias", ""))
            texto = st.text_area("Escribe un comentario", max_chars=280, height=90)
            enviar = st.form_submit_button("Publicar", type="primary", width="stretch")

        if enviar and texto.strip():
            st.session_state.alias = alias
            p = float(predecir([texto])[0][0])
            if zona_de(p)[0] == "roja":
                # Empujón: antes de publicar, se invita a revisar el comentario
                st.session_state.borrador = (alias, texto, p)
                s = sala()
                with s["lock"]:
                    s["avisos_mostrados"] += 1
            else:
                st.session_state.resultado = publicar(alias, texto, p)

        if "borrador" in st.session_state:
            a, t, p = st.session_state.borrador
            st.warning(f"⚠️ **Tu comentario podría resultar ofensivo.** ¿Quieres revisarlo antes de publicarlo?\n\n> {t}")
            b1, b2 = st.columns(2)
            if b1.button("✏️ Prefiero revisarlo", width="stretch"):
                s = sala()
                with s["lock"]:
                    s["avisos_revisados"] += 1
                del st.session_state.borrador
                st.session_state.resultado = "revisado"
                st.rerun()
            if b2.button("Publicar de todas formas", width="stretch"):
                st.session_state.resultado = publicar(a, t, p, ignoro_aviso=True)
                del st.session_state.borrador
                st.rerun()

        mensajes = {"verde": ("success", "✅ ¡Comentario publicado!"),
                    "amarilla": ("info", "⏳ Tu comentario está en revisión por un moderador."),
                    "roja": ("error", "🚫 Tu comentario fue retenido: un moderador lo revisará."),
                    "revisado": ("success", "🙌 Gracias por revisarlo. Puedes escribir uno nuevo arriba.")}
        if "resultado" in st.session_state:
            tipo, msg = mensajes[st.session_state.pop("resultado")]
            getattr(st, tipo)(msg)

        @st.fragment(run_every=4)
        def feed():
            s = sala()
            with s["lock"]:
                visibles = [c for c in s["comentarios"] if c["estado"] in ("publicado", "aprobado")]
            st.markdown(f"**💬 Comentarios ({len(visibles)})**")
            for c in reversed(visibles[-40:]):
                st.markdown(f'<div class="comentario"><b>{html.escape(c["alias"])}</b> '
                            f'<span class="nota">{c["hora"]}</span><br>{html.escape(c["texto"])}</div>',
                            unsafe_allow_html=True)
        feed()
    st.stop()

# =================================================================== PANEL PRINCIPAL
st.markdown("""
<div class="hero">
  <h1>🛡️ Apoyo inteligente a la moderación de contenido sexista</h1>
  <p>No reemplaza al moderador: le dice en qué publicaciones sí necesita pensar.
  Transformer XLM-T congelado + cabeza entrenada con etiquetas suaves de 6 anotadores (EXIST 2025).</p>
</div>""", unsafe_allow_html=True)

if "historial" not in st.session_state:
    st.session_state.historial = []

ejemplos = {
    "— escribe el tuyo —": "",
    "Estereotipo directo": "Las mujeres no saben conducir, deberían quedarse en casa.",
    "Noticia neutral": "Hoy presentamos el informe sobre la brecha salarial entre hombres y mujeres.",
    "Denuncia (reportado)": "Me dijeron en la entrevista que una mujer no podía liderar el equipo, increíble.",
    "English": "Women should stay in the kitchen where they belong.",
}

tabH, tab0, tab1, tab2, tab3 = st.tabs(["🗳️ Humanos vs. IA", "🎪 Simulador en vivo", "🔎 Analizar un tweet",
                                       "📋 Cola de moderación", "🧠 Cómo funciona"])


def qr(url, ancho=230, pie="Escanea con tu celular"):
    try:
        import segno
        buf = io.BytesIO()
        segno.make(url, error="m").save(buf, kind="png", scale=8, border=2)
        st.image(buf.getvalue(), caption=pie, width=ancho)
    except ImportError:
        st.info("Instala `segno` para mostrar el código QR.")


# ----------------------------------------------------------------- H. humanos vs IA
with tabH:
    c1, c2 = st.columns([1, 2], gap="large")
    with c1:
        qr(url_red(), 250, "Escanea, vota y compárate con la IA")
    with c2:
        st.markdown("#### ¿Estamos de acuerdo sobre qué es sexista?")
        st.markdown("En EXIST 2025, **6 personas** etiquetaron cada tweet y solo coincidieron todas en **1 de cada 3**. "
                    "Ahora los anotadores son ustedes: voten 10 frases desde el celular y comparen su opinión con la "
                    "probabilidad que da el modelo, que aprendió **de la proporción de votos**, no de un sí o un no.")
        if st.button("🗑️ Reiniciar votación"):
            s = sala()
            with s["lock"]:
                s["votos"] = {i: [0, 0] for i in range(len(FRASES))}
            st.rerun()

    @st.fragment(run_every=3)
    def humanos_vs_ia():
        s = sala()
        with s["lock"]:
            votos = {i: list(v) for i, v in s["votos"].items()}
        filas = []
        for i, f in enumerate(FRASES):
            si, no = votos[i]
            n = si + no
            filas.append({"Frase": f"F{i + 1}", "Texto": f, "Votos": n,
                          "Personas": si / n * 100 if n else None, "IA": P_FRASES[i] * 100,
                          "Zona IA": zona_de(P_FRASES[i])[1]})
        df = pd.DataFrame(filas)
        con = df[df["Votos"] > 0]
        k = st.columns(4)
        k[0].metric("Votos recibidos", int(df["Votos"].sum()))
        divididas = con[(con["Personas"] > 25) & (con["Personas"] < 75)]
        k[1].metric("Frases donde ustedes se dividieron", f"{len(divididas)} de {len(con)}" if len(con) else "—")
        if len(con):
            dif = (con["Personas"] - con["IA"]).abs().mean()
            k[2].metric("Distancia media IA ↔ personas", f"{dif:.0f} pts")
        if len(divididas):
            dudo = divididas["Zona IA"].str.contains("Ambiguo").sum()
            k[3].metric("…y la IA también dudó en", f"{dudo} de {len(divididas)}")
        if len(con):
            graf = con.set_index("Frase")[["Personas", "IA"]]
            st.bar_chart(graf, stack=False, horizontal=True, color=["#3a6ea5", "#e67e22"],
                         y_label="% que lo considera sexista", height=360)
        else:
            st.caption("Esperando los primeros votos…")
        st.dataframe(df[["Frase", "Texto", "Votos", "Personas", "IA", "Zona IA"]], hide_index=True, width="stretch",
                     column_config={"Personas": st.column_config.ProgressColumn("Personas (%)", format="%.0f",
                                                                                min_value=0, max_value=100),
                                    "IA": st.column_config.ProgressColumn("IA (%)", format="%.0f",
                                                                          min_value=0, max_value=100)})
        st.caption("Si la IA está bien calibrada, sus barras se parecen a las de ustedes: alta donde casi todos ven "
                   "sexismo, media donde se dividen y baja donde casi nadie lo ve.")
    humanos_vs_ia()

# ----------------------------------------------------------------- 0. simulador en vivo
with tab0:
    c1, c2 = st.columns([1, 2], gap="large")
    with c1:
        url = st.text_input("Enlace para el público", value=url_red(),
                            help="En la nube se detecta solo. En local, usa la 'Network URL' que muestra Streamlit.")
        qr(url, 230, "Escanea y comenta la noticia (pestaña 💬)")
        st.markdown(f"[Abrir la vista del público en otra pestaña]({url})")
    with c2:
        st.markdown(f"#### La noticia que se está comentando\n{NOTICIA}")
        st.markdown("Cada comentario pasa por el modelo: los 🟢 se publican solos, los 🔴 se retienen (y antes se "
                    "le pide al autor que lo revise) y los 🟡 llegan a la **cola del moderador**, que decide en vivo.")
        if st.button("🗑️ Reiniciar simulación"):
            s = sala()
            with s["lock"]:
                s["comentarios"].clear()
                s["avisos_mostrados"] = s["avisos_revisados"] = 0
            st.rerun()

    @st.fragment(run_every=3)  # el panel se actualiza solo cada 3 segundos
    def panel_moderador():
        s = sala()
        with s["lock"]:
            coms = [dict(c) for c in s["comentarios"]]
            mostrados, revisados = s["avisos_mostrados"], s["avisos_revisados"]
        total = len(coms)
        n = {k: sum(c["clase"] == k for c in coms) for k in ("verde", "amarilla", "roja")}
        k = st.columns(5)
        k[0].metric("Comentarios", total)
        k[1].metric("🟢 Publicados solos", n["verde"])
        k[2].metric("🟡 Para revisar", n["amarilla"])
        k[3].metric("🔴 Retenidos", n["roja"])
        k[4].metric("Automatizado", f"{(n['verde'] + n['roja']) / total:.0%}" if total else "—")
        if mostrados:
            st.caption(f"💡 Avisos antes de publicar: {mostrados} · personas que decidieron revisar su comentario: "
                       f"{revisados} ({revisados / mostrados:.0%})")

        izq, der = st.columns(2, gap="large")
        with izq:
            pendientes = [c for c in coms if c["estado"] == "pendiente"]
            st.markdown(f"#### 🟡 Cola del moderador ({len(pendientes)})")
            if not pendientes:
                st.caption("Sin comentarios pendientes.")
            for c in pendientes[:8]:
                with st.container(border=True):
                    st.markdown(f"**{html.escape(c['alias'])}** · {c['hora']} · probabilidad {c['p']:.2f}")
                    st.markdown(c["expl"] or html.escape(c["texto"]), unsafe_allow_html=True)
                    b1, b2 = st.columns(2)
                    if b1.button("✅ Aprobar", key=f"ap{c['id']}", width="stretch"):
                        cambiar_estado(c["id"], "aprobado")
                        st.rerun(scope="fragment")
                    if b2.button("🚫 Rechazar", key=f"re{c['id']}", width="stretch"):
                        cambiar_estado(c["id"], "rechazado")
                        st.rerun(scope="fragment")
        with der:
            st.markdown("#### 🔴 Retenidos por el sistema")
            retenidos = [c for c in coms if c["estado"] == "retenido"]
            if not retenidos:
                st.caption("Ninguno por ahora.")
            for c in reversed(retenidos[-5:]):
                with st.container(border=True):
                    aviso = " · ignoró el aviso" if c["ignoro_aviso"] else ""
                    st.markdown(f"**{html.escape(c['alias'])}** · {c['hora']} · probabilidad {c['p']:.2f}{aviso}")
                    st.markdown(c["expl"], unsafe_allow_html=True)
        if coms:
            st.markdown("#### Actividad reciente")
            st.dataframe(pd.DataFrame([{"Hora": c["hora"], "Autor": c["alias"], "Zona": c["zona"], "Estado": c["estado"],
                                        "Prob.": round(c["p"], 2), "Comentario": c["texto"]} for c in reversed(coms[-15:])]),
                         width="stretch", hide_index=True)
    panel_moderador()

# ----------------------------------------------------------------- 1. analizar
with tab1:
    c1, c2 = st.columns([3, 2], gap="large")
    with c1:
        elegido = st.selectbox("Ejemplos", list(ejemplos))
        tweet = st.text_area("Tweet (español o inglés)", value=ejemplos[elegido], height=130,
                             placeholder="Pega aquí un tweet o comentario...")
        explicar_on = st.toggle("Mostrar qué palabras influyeron en la decisión", value=True)
        analizar = st.button("Analizar", type="primary", width="stretch")

    if analizar and tweet.strip():
        p_sex, p_dir = (float(x) for x in predecir([tweet])[0])
        clase, titulo, accion = zona_de(p_sex)
        if clase == "roja":
            titulo += " · directo" if p_dir >= 0.5 else " · reportado o de juicio"
        st.session_state.ultimo = (tweet, p_sex, titulo)
        st.session_state.vista = (clase, titulo, accion, p_sex, p_dir)
        st.session_state.expl = explicar(tweet, p_sex) if explicar_on else None

    if "vista" in st.session_state:
        clase, titulo, accion, p_sex, p_dir = st.session_state.vista
        with c2:
            st.markdown(f'<div class="zona {clase}">{titulo}<br>'
                        f'<span style="font-weight:400;font-size:.95rem">{accion}</span></div>', unsafe_allow_html=True)
            m1, m2 = st.columns(2)
            m1.metric("Probabilidad de sexismo", f"{p_sex:.0%}")
            m2.metric("Intención directa", f"{p_dir:.0%}" if clase == "roja" else "—")
            st.progress(p_sex)
            st.markdown(f'<p class="nota">Zona de revisión entre τ1 = {TAU1:.2f} y τ2 = {TAU2:.2f} '
                        f'(umbrales elegidos en validación).</p>', unsafe_allow_html=True)
        if st.session_state.get("expl"):
            st.markdown("##### ¿Por qué? Palabras que influyeron")
            st.markdown(resaltar(*st.session_state.expl), unsafe_allow_html=True)
            st.markdown('<p class="nota">🔴 Rojo: empuja hacia "sexista" · 🔵 Azul: empuja hacia "no sexista". '
                        'Se calcula quitando cada palabra y midiendo cuánto cambia la probabilidad (oclusión).</p>',
                        unsafe_allow_html=True)

        st.markdown("##### Decisión del moderador")
        b1, b2, _ = st.columns([1, 1, 3])
        acuerdo = b1.button("✅ De acuerdo", width="stretch")
        corrige = b2.button("❌ Corregir", width="stretch")
        decision = "de acuerdo" if acuerdo else "corrige" if corrige else None
        if decision:
            t, p, sistema = st.session_state.ultimo
            st.session_state.historial.append({"tweet": t, "p_sexismo": p, "sistema": sistema, "moderador": decision})
            st.toast("Decisión registrada")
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
                P = predecir(textos)
            orden = {"roja": 0, "amarilla": 1, "verde": 2}
            filas = []
            for t, (ps, _) in zip(textos, P):
                clase, titulo, _ = zona_de(float(ps))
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
            st.dataframe(vista, width="stretch", hide_index=True,
                         column_config={"Prob. sexismo": st.column_config.ProgressColumn(format="%.2f", min_value=0.0, max_value=1.0)})
            st.download_button("⬇️ Descargar resultados (CSV)", vista.to_csv(index=False).encode("utf-8"),
                               "cola_moderacion.csv", "text/csv")

# ----------------------------------------------------------------- 3. cómo funciona
with tab3:
    st.markdown("#### Arquitectura")
    st.image(str(AQUI / "arquitectura.png"), width="stretch")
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
    }), width="stretch", hide_index=True)
    st.markdown("""
- Los tweets enviados a revisión tienen un **55 % más de desacuerdo humano** que los decididos automáticamente:
  el sistema duda donde los humanos dudan.
- Extracción de características en una RTX 5070: **menos de 5 s** para 7 958 tweets y **1.5 GB** de VRAM.
- **Calibración frente al juicio humano:** comparado con la proporción real de anotadores, este modelo tiene un
  error de calibración (ECE) de **0.020**, cuatro veces menor que el mismo modelo entrenado con voto mayoritario (0.086).
- **Sesgos:** el modelo coincide por igual con anotadoras (F1 0.737) y anotadores (F1 0.736), y el 65 % de sus errores
  está en tweets donde los humanos no se ponen de acuerdo. Su sesgo más claro es léxico: las palabras vulgares
  pueden disparar falsos positivos, por eso la revisión humana es parte del diseño.

#### Limitaciones
- Demostración académica: puede equivocarse y heredar sesgos de los datos de entrenamiento.
- El 44 % de los tweets se envía a revisión humana: útil para priorizar, aún no para automatizar por completo.
- El encoder está congelado (sin ajuste fino), lo que limita el desempeño máximo.

**Código y experimentos:** [github.com/Abrilskop/proyecto-ia](https://github.com/Abrilskop/proyecto-ia) ·
Proyecto SIS070 – Inteligencia Artificial, Universidad Andina del Cusco, 2026-II. Esta app no guarda los textos más allá de la sesión de la demostración (Ley N.º 29733).
""")
