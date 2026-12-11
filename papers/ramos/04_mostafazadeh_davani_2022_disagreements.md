# Ficha 4: Dealing with Disagreements: Looking Beyond the Majority Vote in Subjective Annotations

**Integrante:** Ramos Ticahuanca, Gianella Alexandra
**Referencia (APA 7):** Mostafazadeh Davani, A., Díaz, M., & Prabhakaran, V. (2022). Dealing with disagreements: Looking beyond the majority vote in subjective annotations. *Transactions of the Association for Computational Linguistics, 10*, 92–110. https://doi.org/10.1162/tacl_a_00449
**Indexación:** Transactions of the ACL, revista Q1 (SCImago).

## 1. Problema que aborda
En tareas subjetivas como detectar discurso de odio o emociones, el voto mayoritario esconde desacuerdos sistemáticos entre anotadores. Un modelo entrenado solo con la mayoría no sabe cuándo un caso es dudoso.

## 2. Método
Propone un modelo multitarea: un encoder compartido (BERT) con una salida por anotador, de modo que el modelo aprende a predecir la opinión de cada persona. Lo compara con entrenar con la etiqueta mayoritaria en siete tareas binarias de clasificación subjetiva.

## 3. Resultados principales
El modelo multianotador rinde igual o mejor que el de etiqueta mayoritaria. Además, la variación entre sus salidas permite estimar la incertidumbre, y esa incertidumbre se correlaciona mejor con el desacuerdo real de los humanos que las medidas tradicionales de confianza del modelo.

## 4. Análisis crítico
- **Fortaleza:** demuestra que modelar el desacuerdo no cuesta exactitud y da una señal útil de incertidumbre.
- **Limitación:** necesita saber qué anotador puso cada etiqueta y que haya suficientes anotaciones por persona, algo que no siempre existe.
- **Limitación:** se evalúa en inglés.

## 5. Relación con nuestro proyecto
Es el respaldo más directo de nuestra hipótesis H3 y del triaje. Nosotros usamos una versión más simple (la proporción de votos como etiqueta suave, sin una salida por anotador), y llegamos a la misma conclusión: la incertidumbre del modelo sigue al desacuerdo humano. El 65 % de nuestros errores ocurre en tweets ambiguos (2 a 4 votos de 6) y la zona de revisión tiene un desacuerdo medio de 0.246 frente a 0.159 en las zonas automáticas. Su modelo de una salida por anotador es una mejora futura para el nuestro.
