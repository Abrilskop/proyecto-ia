# Ficha 1: The Risk of Racial Bias in Hate Speech Detection

**Integrante:** del Aguila Garcia, Jesus
**Referencia (APA 7):** Sap, M., Card, D., Gabriel, S., Choi, Y., & Smith, N. A. (2019). The risk of racial bias in hate speech detection. En *Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics* (pp. 1668–1678). https://doi.org/10.18653/v1/P19-1163
**Indexación:** ACL, congreso CORE A*.

## 1. Problema que aborda
Los detectores de discurso de odio pueden castigar más a ciertos grupos, en lugar de protegerlos.

## 2. Método
Analizan datasets de odio en inglés y encuentran que los tweets escritos en inglés afroamericano se etiquetan como ofensivos con más frecuencia. Muestran que los modelos entrenados con esos datos reproducen el sesgo y prueban si informar a los anotadores sobre el dialecto y la identidad del autor cambia sus etiquetas.

## 3. Resultados principales
Los modelos aprenden y amplifican el sesgo de los anotadores. Cuando a los anotadores se les da contexto sobre el dialecto, marcan menos tweets como ofensivos.

## 4. Análisis crítico
- **Fortaleza:** mostró con datos que un sistema de moderación puede discriminar justo a los grupos que debería proteger.
- **Limitación:** estudia raza y dialecto en inglés, no género ni español.
- **Limitación:** la identificación automática del dialecto es aproximada.

## 5. Relación con nuestro proyecto
Es el modelo que seguimos para el análisis de sesgos (sección 4.5). Comparamos los errores por idioma (F1 de 0.762 en español y 0.738 en inglés) y la coincidencia del modelo con anotadoras y anotadores (F1 de 0.737 y 0.736): no encontramos sesgo de género. Sí encontramos un sesgo léxico análogo al que describe Sap et al.: palabras vulgares disparan falsos positivos aunque el mensaje no sea sexista. Por eso la revisión humana es parte del diseño.
