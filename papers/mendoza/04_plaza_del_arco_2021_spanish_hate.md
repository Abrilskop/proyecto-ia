# Ficha 4: Comparing Pre-trained Language Models for Spanish Hate Speech Detection

**Integrante:** Mendoza Torres, Lincol Jhon
**Referencia (APA 7):** Plaza-del-Arco, F. M., Molina-González, M. D., Ureña-López, L. A., & Martín-Valdivia, M. T. (2021). Comparing pre-trained language models for Spanish hate speech detection. *Expert Systems with Applications, 166*, Artículo 114120. https://doi.org/10.1016/j.eswa.2020.114120
**Indexación:** Expert Systems with Applications, revista Q1 (SCImago).

## 1. Problema que aborda
Para detectar discurso de odio en español, ¿conviene un modelo preentrenado solo en español o uno multilingüe?

## 2. Método
Comparan BETO (BERT en español) con modelos multilingües como mBERT y XLM, y con enfoques clásicos, en datasets de discurso de odio en español.

## 3. Resultados principales
Los modelos preentrenados basados en Transformers obtienen los mejores resultados, y el modelo específico para español rinde muy bien en esta tarea.

## 4. Análisis crítico
- **Fortaleza:** comparación sistemática en español, un idioma con menos estudios que el inglés.
- **Limitación:** no incluye modelos adaptados a Twitter como XLM-T.
- **Limitación:** los datasets que usa son anteriores a EXIST.

## 5. Relación con nuestro proyecto
Lo contrastamos con nuestro hallazgo: en EXIST, XLM-T superó a BETO incluso en español (F1 de 0.762 frente a 0.712), y la diferencia global entre E3 y BETO es significativa (p < 0.001). Una explicación es que XLM-T se preentrenó con tweets, el mismo tipo de texto de EXIST, y que nuestro corpus es bilingüe. Esto sugiere que la adaptación al dominio pesa tanto como el idioma.
