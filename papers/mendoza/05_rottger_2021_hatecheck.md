# Ficha 5: HateCheck: Functional Tests for Hate Speech Detection Models

**Integrante:** Mendoza Torres, Lincol Jhon
**Referencia (APA 7):** Röttger, P., Vidgen, B., Nguyen, D., Waseem, Z., Margetts, H., & Pierrehumbert, J. (2021). HateCheck: Functional tests for hate speech detection models. En *Proceedings of the 59th Annual Meeting of the Association for Computational Linguistics* (pp. 41–58). https://doi.org/10.18653/v1/2021.acl-long.4
**Indexación:** ACL, congreso CORE A*.

## 1. Problema que aborda
Medir solo el F1 en un conjunto de prueba puede sobrestimar a un modelo y esconder fallas importantes, porque el test suele parecerse demasiado al entrenamiento.

## 2. Método
Inspirados en las pruebas de software, crean pruebas funcionales de "caja negra": casos escritos a propósito para revisar capacidades concretas, como negaciones ("no odio a..."), insultos citados para denunciarlos, menciones neutrales de grupos o lenguaje vulgar sin odio. Las aplican a modelos Transformer y a sistemas comerciales.

## 3. Resultados principales
Todos los modelos muestran debilidades críticas: por ejemplo, marcan como odio las denuncias o las menciones neutrales y fallan con negaciones.

## 4. Análisis crítico
- **Fortaleza:** convierte la evaluación en un diagnóstico de qué falla y por qué.
- **Limitación:** los casos son sintéticos y pueden no reflejar la distribución real.
- **Limitación:** se centra en el inglés.

## 5. Relación con nuestro proyecto
Nuestro análisis de errores encontró exactamente las fallas que HateCheck predice: falsos positivos por lenguaje vulgar y por menciones neutrales de mujeres o del feminismo, y falsos negativos con sexismo reportado o irónico. En las recomendaciones del informe proponemos crear una batería de pruebas funcionales de sexismo en español para evaluar futuras versiones del modelo.
