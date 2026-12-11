# Ficha 2: HateXplain: A Benchmark Dataset for Explainable Hate Speech Detection

**Integrante:** Mendoza Torres, Lincol Jhon
**Referencia (APA 7):** Mathew, B., Saha, P., Yimam, S. M., Biemann, C., Goyal, P., & Mukherjee, A. (2021). HateXplain: A benchmark dataset for explainable hate speech detection. *Proceedings of the AAAI Conference on Artificial Intelligence, 35*(17), 14867–14875. https://doi.org/10.1609/aaai.v35i17.17745
**Indexación:** AAAI, congreso CORE A*.

## 1. Problema que aborda
Los modelos de discurso de odio rara vez explican sus decisiones, y sin explicación es difícil confiar en ellos o detectar sus sesgos.

## 2. Método
Crean un dataset de unos 20 000 posts de Twitter y Gab en el que los anotadores marcan la clase (odio, ofensivo o normal), el grupo atacado y las palabras que justifican su decisión. Evalúan modelos tanto por su exactitud como por la calidad de sus explicaciones.

## 3. Resultados principales
Un modelo puede clasificar bien y aun así explicar mal. Entrenar usando las palabras señaladas por los humanos mejora la explicabilidad y reduce el sesgo contra los grupos atacados.

## 4. Análisis crítico
- **Fortaleza:** primer benchmark que evalúa a la vez la clasificación y la explicación.
- **Limitación:** las explicaciones humanas también son subjetivas y varían entre anotadores.
- **Limitación:** solo en inglés.

## 5. Relación con nuestro proyecto
Respalda la función "¿Por qué?" de nuestra app, que resalta las palabras que empujaron la decisión, calculadas por oclusión (quitar cada palabra y medir cuánto cambia la probabilidad). Esa explicación ayuda al moderador a decidir en la zona amarilla y a detectar el sesgo léxico que encontramos: cuando una palabra vulgar aparece en rojo en un mensaje que no es sexista, el moderador ve que es un falso positivo.
