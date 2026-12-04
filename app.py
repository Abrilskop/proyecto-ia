"""
app.py - Interfaz de demostracion (Gradio) del sistema de apoyo al moderador.
Usa el mejor modelo (E3: XLM-T congelado + cabeza entrenada con soft labels).

Uso:  python app.py   -> abre http://127.0.0.1:7860 en el navegador
"""
import sys
from pathlib import Path

import gradio as gr
import torch
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent / "src"))
from comun import MAX_TOKENS, MODELOS, RESULTADOS  # noqa: E402

EXPERIMENTO = "E3"
dispositivo = "cuda" if torch.cuda.is_available() else "cpu"

# 1. Cabeza entrenada (pesos + umbrales del triaje)
ckpt = torch.load(RESULTADOS / EXPERIMENTO / "cabeza.pt", map_location=dispositivo)
nombre_encoder = ckpt["emb"].split("_")[0]          # "twxlmr"
tau1, tau2 = ckpt["tau"]
cabeza = torch.nn.Sequential(torch.nn.Dropout(0.2), torch.nn.Linear(ckpt["dim"], 256), torch.nn.ReLU(),
                             torch.nn.Dropout(0.2), torch.nn.Linear(256, 2))
cabeza.load_state_dict({k.replace("red.", ""): v for k, v in ckpt["estado"].items()})
cabeza.to(dispositivo).eval()

# 2. Encoder congelado (el mismo que genero los embeddings)
tok = AutoTokenizer.from_pretrained(MODELOS[nombre_encoder])
encoder = AutoModel.from_pretrained(MODELOS[nombre_encoder]).to(dispositivo).eval()


@torch.no_grad()
def analizar(tweet):
    if not tweet or not tweet.strip():
        return "Escribe un tweet para analizarlo.", {}
    enc = tok([tweet], truncation=True, max_length=MAX_TOKENS, return_tensors="pt").to(dispositivo)
    h = encoder(**enc).last_hidden_state
    m = enc["attention_mask"].unsqueeze(-1).float()
    vec = (h * m).sum(1) / m.sum(1)                   # mean pooling, igual que en el entrenamiento
    p_sex, p_dir = torch.sigmoid(cabeza(vec))[0].tolist()

    if p_sex < tau1:
        zona = "🟢 **NO SEXISTA**: se puede publicar."
    elif p_sex > tau2:
        tipo = "directo" if p_dir >= 0.5 else "reportado o de juicio"
        zona = f"🔴 **SEXISTA** ({tipo}): marcar para el moderador."
    else:
        zona = ("🟡 **AMBIGUO**: enviar a revisión humana.\n\n"
                "En casos así los anotadores humanos también suelen discrepar.")
    detalle = (f"{zona}\n\n---\nProbabilidad de sexismo: **{p_sex:.2f}**  \n"
               f"Umbrales del triaje: τ1 = {tau1}, τ2 = {tau2}")
    return detalle, {"Sexista": p_sex, "No sexista": 1 - p_sex}


with gr.Blocks(title="Moderación de contenido sexista") as demo:
    gr.Markdown("# Sistema inteligente de apoyo a la moderación de contenido sexista\n"
                f"Modelo: {MODELOS[nombre_encoder]} congelado + cabeza entrenada con etiquetas suaves "
                "(EXIST 2025). Proyecto SIS070 – UAC.")
    with gr.Row():
        with gr.Column():
            entrada = gr.Textbox(label="Tweet (español o inglés)", lines=4)
            boton = gr.Button("Analizar", variant="primary")
            gr.Examples(["Las mujeres no saben conducir, deberían quedarse en casa.",
                         "Hoy presentamos el informe sobre la brecha salarial entre hombres y mujeres.",
                         "Me dijeron en la entrevista que una mujer no podía liderar el equipo, increíble.",
                         "Women should stay in the kitchen where they belong."], inputs=entrada)
        with gr.Column():
            salida = gr.Markdown()
            barras = gr.Label(label="Probabilidades")
    boton.click(analizar, entrada, [salida, barras])
    entrada.submit(analizar, entrada, [salida, barras])

if __name__ == "__main__":
    demo.launch(inbrowser=True)
