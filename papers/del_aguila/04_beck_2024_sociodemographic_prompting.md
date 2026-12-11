# Ficha 4: Sensitivity, Performance, Robustness: Deconstructing the Effect of Sociodemographic Prompting

**Integrante:** del Aguila Garcia, Jesus
**Referencia (APA 7):** Beck, T., Schuff, H., Lauscher, A., & Gurevych, I. (2024). Sensitivity, performance, robustness: Deconstructing the effect of sociodemographic prompting. En *Proceedings of the 18th Conference of the European Chapter of the Association for Computational Linguistics* (pp. 2589–2615). Association for Computational Linguistics. https://aclanthology.org/2024.eacl-long.159
**Indexación:** EACL, congreso CORE A.

## 1. Problema que aborda
¿Se puede simular la diversidad de anotadores pidiéndole a un LLM que responda "como si fuera" una persona con cierto perfil (por ejemplo, una mujer joven)?

## 2. Método
Prueban muchos LLMs en tareas subjetivas como la detección de toxicidad, cambiando el perfil sociodemográfico incluido en el prompt, y miden cuánto cambian las respuestas, si mejoran y qué tan estables son.

## 3. Resultados principales
El prompting sociodemográfico a veces mejora el desempeño, pero el efecto varía mucho según el modelo, el dataset y la redacción del prompt. No es una forma fiable de reproducir las opiniones de grupos reales.

## 4. Análisis crítico
- **Fortaleza:** evaluación sistemática con muchos modelos, que desmiente una idea muy difundida.
- **Limitación:** se centra en el inglés.
- **Limitación:** los modelos cambian rápido y los resultados pueden variar con nuevas versiones.

## 5. Relación con nuestro proyecto
Es un argumento ético y metodológico para nuestro proyecto: los seis anotadores reales de EXIST, con perfiles diversos, valen más que simular perspectivas con un LLM. Lo usamos en la sección de tendencias emergentes (4.9) para justificar por qué entrenamos con anotaciones humanas reales y no con etiquetas generadas por un modelo.
