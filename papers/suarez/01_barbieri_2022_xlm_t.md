# Ficha 1: XLM-T: Multilingual Language Models in Twitter for Sentiment Analysis and Beyond

**Integrante:** Suárez Condori, Juan Gabriel
**Referencia (APA 7):** Barbieri, F., Espinosa Anke, L., & Camacho-Collados, J. (2022). XLM-T: Multilingual language models in Twitter for sentiment analysis and beyond. En *Proceedings of the Thirteenth Language Resources and Evaluation Conference* (pp. 258–266). European Language Resources Association. https://aclanthology.org/2022.lrec-1.27
**Indexación:** LREC, congreso CORE B. Se incluye como excepción justificada: es el paper del modelo que usamos como encoder principal.

## 1. Problema que aborda
Los modelos multilingües como XLM-R se preentrenan con texto web relativamente formal, y rinden peor con el lenguaje de Twitter: abreviaturas, emojis, menciones, jerga y errores de escritura.

## 2. Método
Toman XLM-R base y continúan su preentrenamiento con millones de tweets en más de 30 idiomas. Además publican un benchmark unificado de análisis de sentimiento en ocho idiomas y comparan el modelo adaptado con el original.

## 3. Resultados principales
El modelo adaptado a Twitter (twitter-xlm-roberta-base) es más consistente que XLM-R en las tareas de redes sociales y en varios idiomas, lo que muestra que adaptar el dominio vale la pena aunque el modelo ya sea multilingüe.

## 4. Análisis crítico
- **Fortaleza:** modelo abierto y listo para usar en Hugging Face, con mejoras claras para texto de redes sociales.
- **Limitación:** se evalúa sobre todo en sentimiento, no en sexismo ni discurso de odio.
- **Limitación:** hereda los sesgos de los tweets con los que se preentrenó, que no fueron filtrados por contenido ofensivo.

## 5. Relación con nuestro proyecto
Es nuestro encoder principal (experimento E3). Nuestros resultados replican su hallazgo en otra tarea: XLM-T obtiene el mejor F1 macro (0.752 frente a 0.735 de XLM-R) y reduce la zona de revisión del 55.3 % al 44.0 %. Con las pruebas de significancia vimos que la ventaja en F1 frente a XLM-R no es estadísticamente significativa (p = 0.14), lo que matiza la conclusión: la adaptación a Twitter ayuda, pero menos de lo que sugiere la diferencia bruta.
