# Ficha 1: Overview of EXIST 2025

**Integrante:** Ramos Ticahuanca, Gianella Alexandra
**Referencia (APA 7):** Plaza, L., Carrillo-de-Albornoz, J., Arcos, I., Rosso, P., Spina, D., Amigó, E., Gonzalo, J., & Morante, R. (2025). Overview of EXIST 2025: Learning with disagreement for sexism identification and characterization in tweets, memes, and TikTok videos. En *Experimental IR Meets Multilinguality, Multimodality, and Interaction: CLEF 2025*. Springer. https://doi.org/10.1007/978-3-032-04354-2_16
**Indexación:** Actas de CLEF 2025, Lecture Notes in Computer Science (Springer). Se incluye como excepción justificada: es la publicación oficial del dataset que usamos.

## 1. Problema que aborda
Detectar y caracterizar el sexismo en redes sociales, en español e inglés, desde el sexismo explícito hasta formas sutiles como los estereotipos o el paternalismo.

## 2. Método
Es la quinta edición de la competencia EXIST. Propone nueve tareas sobre tres tipos de contenido (tweets, memes y videos de TikTok), organizadas en tres objetivos: identificar si hay sexismo, la intención del autor (directa, reportada o de juicio) y la categoría de sexismo. Cada publicación fue anotada por seis personas de perfiles demográficos diversos (género y edad), y la competencia adopta el paradigma *Learning With Disagreement*: se publican todas las etiquetas individuales, no solo la mayoritaria, y se evalúa tanto con etiquetas duras como suaves.

## 3. Resultados principales
Describe los conjuntos de datos, la metodología de evaluación en la plataforma EvALL y los sistemas de los equipos participantes, en su mayoría basados en Transformers ajustados y en modelos de lenguaje grandes.

## 4. Análisis crítico
- **Fortaleza:** es el único benchmark grande de sexismo bilingüe que conserva el desacuerdo de los anotadores y registra su perfil demográfico, lo que permite estudiar sesgos de perspectiva.
- **Limitación:** las etiquetas del test oficial no son públicas; solo se puede evaluar subiendo predicciones a EvALL. Por eso nuestra comparación con el ranking es aproximada.
- **Limitación:** seis anotadores por tweet es mejor que uno, pero sigue siendo una muestra pequeña de opiniones; otras culturas podrían juzgar distinto.

## 5. Relación con nuestro proyecto
Es la fuente de nuestro dataset (7 958 tweets de training y dev). De aquí salen las tareas T1 (sexismo) y T2 (intención) y la idea de usar la proporción de votos como etiqueta suave. Usamos los géneros de los anotadores para el análisis de sesgo de perspectiva del informe (sección 4.5), donde encontramos que nuestro modelo no favorece la opinión de anotadoras ni de anotadores (F1 de 0.737 frente a 0.736).
