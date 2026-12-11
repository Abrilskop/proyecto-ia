# Ficha 4: ChatGPT Outperforms Crowd Workers for Text-Annotation Tasks

**Integrante:** Suárez Condori, Juan Gabriel
**Referencia (APA 7):** Gilardi, F., Alizadeh, M., & Kubli, M. (2023). ChatGPT outperforms crowd workers for text-annotation tasks. *Proceedings of the National Academy of Sciences, 120*(30), Artículo e2305016120. https://doi.org/10.1073/pnas.2305016120
**Indexación:** PNAS, revista Q1 (SCImago).

## 1. Problema que aborda
Anotar datos con personas es caro y lento. ¿Puede un LLM hacer ese trabajo con la misma calidad?

## 2. Método
Comparan ChatGPT, sin entrenamiento adicional, con trabajadores de la plataforma MTurk y con anotadores entrenados, en tareas de clasificación de tweets y noticias (relevancia, postura, temas y marcos).

## 3. Resultados principales
ChatGPT supera a los trabajadores de MTurk en la mayoría de las tareas, tiene mayor consistencia entre repeticiones y cuesta unas treinta veces menos por anotación.

## 4. Análisis crítico
- **Fortaleza:** evidencia publicada en una revista de alto impacto, con comparación directa frente a humanos.
- **Limitación:** las tareas evaluadas son relativamente objetivas; no mide tareas muy subjetivas como el sexismo, donde el desacuerdo es parte de la respuesta.
- **Limitación:** un solo LLM produce una sola perspectiva, sin la diversidad de varios anotadores.

## 5. Relación con nuestro proyecto
Es una tendencia clave del campo y la contrastamos con nuestro enfoque. En EXIST solo el 32.9 % de los tweets es unánime: el desacuerdo es información, no ruido. Un LLM daría una única respuesta y perdería esa información, que es justo lo que nuestro modelo aprende con etiquetas suaves. Por eso concluimos que los LLMs pueden ayudar a anotar, pero no sustituyen a anotadores humanos diversos en tareas subjetivas (en línea con Beck et al., 2024).
