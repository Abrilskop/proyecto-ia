# Ficha 1: SemEval-2023 Task 10: Explainable Detection of Online Sexism

**Integrante:** Mendoza Torres, Lincol Jhon
**Referencia (APA 7):** Kirk, H. R., Yin, W., Vidgen, B., & Röttger, P. (2023). SemEval-2023 Task 10: Explainable detection of online sexism. En *Proceedings of the 17th International Workshop on Semantic Evaluation* (pp. 2193–2210). https://doi.org/10.18653/v1/2023.semeval-1.305
**Indexación:** SemEval 2023, taller de ACL. Se incluye como excepción justificada: es el benchmark de referencia en detección de sexismo en inglés.

## 1. Problema que aborda
Decir solo "sexista" o "no sexista" no explica por qué un texto es sexista, y eso limita la utilidad del sistema para moderadores y usuarios.

## 2. Método
Proponen una taxonomía jerárquica del sexismo (amenazas, desprecio, animosidad y discusiones con prejuicios, cada una con subcategorías) y un dataset de 20 000 comentarios de Gab y Reddit en inglés etiquetados en tres niveles de detalle. Lo usan en una competencia internacional.

## 3. Resultados principales
Analizan los sistemas participantes, en su mayoría Transformers ajustados, y sus errores: la detección binaria funciona bastante bien, pero las categorías finas son mucho más difíciles.

## 4. Análisis crítico
- **Fortaleza:** la taxonomía hace la detección más explicable y útil.
- **Limitación:** solo en inglés y en foros distintos de Twitter.
- **Limitación:** usa etiquetas agregadas, sin conservar el desacuerdo como EXIST.

## 5. Relación con nuestro proyecto
Sirve como guía para nuestro análisis de errores (sección 4.4), donde agrupamos los fallos por tipo: sesgo léxico, tema, sexismo reportado e ironía. Su resultado coincide con el nuestro: las tareas más finas son más difíciles, y en nuestro caso la intención (T2) obtiene un F1 algo menor que la detección binaria (0.734 frente a 0.752). Como trabajo futuro, su dataset permitiría probar nuestro modelo fuera de Twitter.
