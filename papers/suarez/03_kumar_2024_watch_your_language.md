# Ficha 3: Watch Your Language: Investigating Content Moderation with Large Language Models

**Integrante:** Suárez Condori, Juan Gabriel
**Referencia (APA 7):** Kumar, D., AbuHashem, Y., & Durumeric, Z. (2024). Watch your language: Investigating content moderation with large language models. *Proceedings of the International AAAI Conference on Web and Social Media, 18*(1), 865–878. https://doi.org/10.1609/icwsm.v18i1.31358
**Indexación:** ICWSM, congreso CORE A.

## 1. Problema que aborda
¿Pueden los modelos de lenguaje grandes (LLMs) comerciales reemplazar a los clasificadores especializados para moderar contenido?

## 2. Método
Evalúan LLMs en dos tareas: aplicar las reglas propias de 95 comunidades de Reddit (creando un "moderador" por comunidad con GPT-3.5) y detectar toxicidad, comparando GPT-3, GPT-3.5, GPT-4, Gemini Pro y Llama 2 con clasificadores comerciales.

## 3. Resultados principales
Los LLMs superan a los clasificadores de toxicidad comerciales, pero usar modelos más grandes apenas mejora el resultado y el desempeño puede cambiar sin aviso cuando el proveedor actualiza el modelo.

## 4. Análisis crítico
- **Fortaleza:** evaluación amplia y realista, con reglas de comunidades reales.
- **Limitación:** los modelos comerciales cambian con el tiempo, así que los resultados pueden no reproducirse.
- **Limitación:** no analiza el costo por mensaje ni la privacidad de enviar contenido de usuarios a un tercero.

## 5. Relación con nuestro proyecto
Lo usamos en la evaluación crítica de tendencias (sección 4.9 del informe). Nuestro sistema es la alternativa opuesta: un modelo pequeño, estable, gratuito y que corre localmente, sin enviar datos personales a terceros, lo que importa para la Ley N.º 29733. Nuestro baseline *zero-shot* (E0) muestra el mismo riesgo que discute el paper: sin entrenamiento específico, marca como sexista el 59 % de los tweets inocuos.
