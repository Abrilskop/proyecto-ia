# Ficha 5: On Calibration of Modern Neural Networks

**Integrante:** Suárez Condori, Juan Gabriel
**Referencia (APA 7):** Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On calibration of modern neural networks. En *Proceedings of the 34th International Conference on Machine Learning* (Vol. 70, pp. 1321–1330). PMLR.
**Indexación:** ICML, congreso CORE A*.

## 1. Problema que aborda
Una red neuronal puede acertar mucho y aun así estar mal calibrada: si dice 90 % de confianza, debería acertar 9 de cada 10 veces, pero las redes modernas suelen ser demasiado confiadas.

## 2. Método
Miden la calibración con el error de calibración esperado (ECE) y diagramas de fiabilidad en varias arquitecturas y datasets, analizan qué factores la empeoran (profundidad, ancho, normalización, regularización) y comparan métodos de corrección, entre ellos *temperature scaling*: dividir los logits por un único parámetro T ajustado en validación.

## 3. Resultados principales
Las redes profundas modernas están peor calibradas que las antiguas, y *temperature scaling*, pese a su simplicidad, es el método más efectivo en la mayoría de los casos.

## 4. Análisis crítico
- **Fortaleza:** define el ECE y el diagrama de fiabilidad, que hoy son estándar.
- **Limitación:** asume que existe una etiqueta "verdadera" de 0 o 1; en tareas subjetivas esa suposición no se cumple.
- **Limitación:** *temperature scaling* no cambia el orden de las predicciones, solo su confianza.

## 5. Relación con nuestro proyecto
Es la base de nuestra métrica ECE y del experimento de calibración (sección 4.6). Aplicamos *temperature scaling* y encontramos un matiz importante: en E3 mejora el ECE contra etiquetas duras (de 0.082 a 0.060) pero empeora contra etiquetas suaves (de 0.020 a 0.052), porque vuelve al modelo más extremo y pierde la información del desacuerdo. Por eso mantenemos T = 1. Esto muestra un límite del enfoque de Guo et al. en tareas subjetivas.
