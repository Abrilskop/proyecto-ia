# Ficha 2: Toward a Perspectivist Turn in Ground Truthing for Predictive Computing

**Integrante:** del Aguila Garcia, Jesus
**Referencia (APA 7):** Cabitza, F., Campagner, A., & Basile, V. (2023). Toward a perspectivist turn in ground truthing for predictive computing. *Proceedings of the AAAI Conference on Artificial Intelligence, 37*(6), 6860–6868. https://doi.org/10.1609/aaai.v37i6.25840
**Indexación:** AAAI, congreso CORE A*.

## 1. Problema que aborda
En aprendizaje automático se asume que cada dato tiene una única etiqueta correcta. En tareas subjetivas, resolver el desacuerdo con el voto mayoritario borra perspectivas legítimas, a menudo las de minorías.

## 2. Método
Es un artículo de posición. Distingue un perspectivismo "débil" (usar el desacuerdo para entrenar mejor un único modelo) de uno "fuerte" (modelar por separado la perspectiva de cada anotador o grupo), y discute ventajas, riesgos y una agenda de investigación.

## 3. Resultados principales
Propone abandonar la idea de una única verdad en tareas subjetivas y cambiar la pregunta de "¿qué etiqueta es correcta?" a "¿correcta para quién?".

## 4. Análisis crítico
- **Fortaleza:** ofrece un marco conceptual claro para discutir la ética de las etiquetas.
- **Limitación:** al ser un artículo de posición, no presenta experimentos propios.
- **Limitación:** el perspectivismo fuerte exige datos de cada anotador, que muchas veces no se publican por privacidad.

## 5. Relación con nuestro proyecto
Nuestro sistema aplica el perspectivismo débil: las etiquetas suaves conservan la proporción de anotadores y el triaje envía a un humano los casos en que las perspectivas chocan. La pestaña "Humanos vs. IA" de la app lo muestra en vivo: la audiencia vota y ve que no se pone de acuerdo. Como mejora futura, proponemos el perspectivismo fuerte: una salida del modelo por grupo de anotadores.
