# Ficha 2: Unsupervised Cross-lingual Representation Learning at Scale (XLM-R)

**Integrante:** Suárez Condori, Juan Gabriel
**Referencia (APA 7):** Conneau, A., Khandelwal, K., Goyal, N., Chaudhary, V., Wenzek, G., Guzmán, F., Grave, E., Ott, M., Zettlemoyer, L., & Stoyanov, V. (2020). Unsupervised cross-lingual representation learning at scale. En *Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics* (pp. 8440–8451). https://doi.org/10.18653/v1/2020.acl-main.747
**Indexación:** ACL, congreso CORE A*.

## 1. Problema que aborda
Se busca un solo modelo que entienda muchos idiomas sin perder calidad en cada uno, y que permita transferir lo aprendido en un idioma con muchos datos a otros con pocos.

## 2. Método
Entrenan un Transformer *encoder-only* (arquitectura RoBERTa) con modelado de lenguaje enmascarado sobre más de 2 TB de texto web filtrado (CommonCrawl) en 100 idiomas, sin necesidad de texto paralelo. Estudian además el compromiso entre el número de idiomas y la capacidad del modelo.

## 3. Resultados principales
XLM-R supera ampliamente a mBERT en benchmarks multilingües de clasificación, respuesta a preguntas y reconocimiento de entidades, con mejoras grandes en idiomas de pocos recursos, y compite con modelos monolingües.

## 4. Análisis crítico
- **Fortaleza:** demostró que un modelo multilingüe grande puede rendir casi como uno monolingüe, lo que cambió la práctica en PLN multilingüe.
- **Limitación:** su tamaño (278 M de parámetros en la versión base) lo hace más pesado que modelos como BETO.
- **Limitación:** identifica la "maldición del multilingüismo": al agregar idiomas, cada uno recibe menos capacidad.

## 5. Relación con nuestro proyecto
Es nuestra variante E2 y la base sobre la que se construyó XLM-T. Explica por qué los modelos multilingües superan a BETO en inglés (hipótesis H1): XLM-R logra F1 de 0.726 en inglés frente a 0.665 de BETO, y la diferencia global es significativa (p = 0.005 en la prueba de McNemar). Medimos su costo en 1.53 GB de VRAM, todavía manejable para una GPU de consumo.
