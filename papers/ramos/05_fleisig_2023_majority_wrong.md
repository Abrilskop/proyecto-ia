# Ficha 5: When the Majority is Wrong: Modeling Annotator Disagreement for Subjective Tasks

**Integrante:** Ramos Ticahuanca, Gianella Alexandra
**Referencia (APA 7):** Fleisig, E., Abebe, R., & Klein, D. (2023). When the majority is wrong: Modeling annotator disagreement for subjective tasks. En *Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing* (pp. 6715–6726). https://doi.org/10.18653/v1/2023.emnlp-main.415
**Indexación:** EMNLP, congreso CORE A*.

## 1. Problema que aborda
En la detección de discurso de odio, las personas del grupo atacado por un mensaje pueden ser minoría entre los anotadores. Si se usa el voto mayoritario, su opinión, que es la más relevante, se pierde.

## 2. Método
Entrena un modelo que predice la calificación de cada anotador a partir del texto y de información sobre el anotador (como su grupo demográfico), y luego combina esas predicciones teniendo en cuenta a qué grupo apunta el texto.

## 3. Resultados principales
Mejora la predicción de las opiniones individuales y de la variación entre anotadores frente a los modelos que solo aprenden la mayoría. Permite, por ejemplo, estimar qué pensaría el grupo afectado aunque haya sido minoría en la anotación.

## 4. Análisis crítico
- **Fortaleza:** convierte una discusión ética (¿quién decide qué es ofensivo?) en un método concreto y medible.
- **Limitación:** usar datos demográficos de los anotadores plantea temas de privacidad y puede reforzar estereotipos si se aplica mal.
- **Limitación:** definir "el grupo afectado" no siempre es sencillo.

## 5. Relación con nuestro proyecto
Inspiró nuestro análisis de sesgo de perspectiva: comparamos el modelo con la opinión de anotadoras y anotadores por separado. En EXIST, las dos perspectivas discrepan en el 22.9 % de los tweets de prueba, y nuestro modelo coincide con el lado femenino el 50.2 % de las veces, es decir, no favorece a ningún grupo. Siguiendo este paper, en las recomendaciones del informe proponemos entrenar una salida por grupo para que la plataforma pueda dar más peso a la perspectiva de las mujeres cuando el contenido trata sobre ellas.
