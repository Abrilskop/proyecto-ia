# Ficha 2: Learning from Disagreement: A Survey

**Integrante:** Ramos Ticahuanca, Gianella Alexandra
**Referencia (APA 7):** Uma, A. N., Fornaciari, T., Hovy, D., Paun, S., Plank, B., & Poesio, M. (2021). Learning from disagreement: A survey. *Journal of Artificial Intelligence Research, 72*, 1385–1470. https://doi.org/10.1613/jair.1.12752
**Indexación:** Journal of Artificial Intelligence Research, revista Q1 (SCImago).

## 1. Problema que aborda
En muchas tareas de lenguaje y visión, los anotadores humanos no coinciden, pero los modelos se entrenan como si existiera una única respuesta correcta (el voto mayoritario o *gold standard*). Eso descarta información y puede producir modelos demasiado seguros.

## 2. Método
Es una revisión sistemática. Recopila evidencia de que el desacuerdo es frecuente y, muchas veces, legítimo (ambigüedad real, no solo errores). Luego clasifica y compara los enfoques para aprender de varias etiquetas por ejemplo: agregar las etiquetas, filtrar ejemplos dudosos, entrenar con la distribución de etiquetas (etiquetas suaves) o modelar a cada anotador. También propone formas de evaluar estos modelos con métricas "suaves", como la entropía cruzada contra la distribución humana.

## 3. Resultados principales
Muestra que entrenar con etiquetas suaves suele igualar o mejorar a la etiqueta dura en exactitud y, sobre todo, produce probabilidades que reflejan mejor la incertidumbre humana. Concluye que el desacuerdo debe tratarse como información y no como ruido.

## 4. Análisis crítico
- **Fortaleza:** es la referencia más completa del tema y le da un marco teórico claro a algo que muchos trabajos hacían de forma intuitiva.
- **Limitación:** es de 2021, anterior a los modelos de lenguaje grandes, por lo que no discute si un LLM puede reemplazar a varios anotadores (lo analizan trabajos posteriores, como Beck et al., 2024).
- **Limitación:** la mayoría de los experimentos que revisa son en inglés.

## 5. Relación con nuestro proyecto
Es el fundamento teórico de nuestra función de pérdida (entropía cruzada binaria contra la proporción de anotadores) y del experimento E4, que compara etiquetas suaves y duras. Nuestros resultados confirman su tesis: con etiquetas suaves el F1 es equivalente al de etiquetas duras (diferencia no significativa), pero la calibración frente al juicio humano es cuatro veces mejor (ECE de 0.020 frente a 0.086, p < 0.001).
