# Sistema inteligente de apoyo a la moderación de contenido sexista en redes sociales

Proyecto SIS070 – Inteligencia Artificial (UAC, 2026-II).
Transformer *encoder-only* congelado (BETO / XLM-RoBERTa / XLM-T) + cabeza de clasificación entrenada con
**etiquetas suaves** (aprendizaje con desacuerdo) y **triaje** en tres zonas para el moderador.

## Datos
EXIST 2025 (tweets en español e inglés, 6 anotadores por tweet). **No se incluye en el repositorio.**
Se solicita a los organizadores de EXIST (UNED) y se coloca en `datos/`.

## Instalación (Windows, todo dentro de la carpeta)
Ver comandos con `uv` en este README del equipo; después, en cada sesión: `. .\activar.ps1`

## Ejecución
| Paso | Script | Salida |
|---|---|---|
| Análisis exploratorio | `python src/01_eda.py` | `resultados/eda/` |
| Embeddings congelados + VRAM/tiempo | `python src/02_embeddings.py` | `cache/`, `resultados/recursos_embeddings.json` |
| Entrenamiento E1–E4 + curvas | `python src/03_entrenar.py` | `resultados/E*/`, `resultados/resumen_experimentos.csv` |
| Baseline zero-shot E0 | `python src/04_baseline_zeroshot.py` | `resultados/E0/` |

Semilla fija: 42. Partición 70/15/15 de training+dev oficiales, estratificada por idioma y etiqueta.

| Análisis de errores, sesgos y calibración | `python src/05_analisis.py` | `resultados/analisis/` |

## Demostración en vivo
https://proyecto-ia-entregableii.streamlit.app — simulador de red social con código QR (el público comenta desde el
celular y el moderador decide en vivo), análisis de un tweet con explicación por palabras y cola de moderación.
Código en `demo/streamlit_app.py`.

## Entregables
- `docs/Informe_Final_SIS070_EXIST.docx` (y PDF): informe final de investigación formativa (APA 7).
- `docs/poster_SIS070_EXIST2025_A1.pdf`: póster técnico en inglés.
- `papers/<apellido>/`: fichas de análisis de papers de cada integrante.
