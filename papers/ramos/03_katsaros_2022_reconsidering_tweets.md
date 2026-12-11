# Ficha 3: Reconsidering Tweets: Intervening During Tweet Creation Decreases Offensive Content

**Integrante:** Ramos Ticahuanca, Gianella Alexandra
**Referencia (APA 7):** Katsaros, M., Yang, K., & Fratamico, L. (2022). Reconsidering tweets: Intervening during tweet creation decreases offensive content. *Proceedings of the International AAAI Conference on Web and Social Media, 16*(1), 477–487. https://doi.org/10.1609/icwsm.v16i1.19308
**Indexación:** ICWSM, congreso CORE A.

## 1. Problema que aborda
La moderación tradicional actúa después: el contenido ofensivo se publica, alguien lo reporta y luego se borra. Para entonces el daño ya ocurrió. ¿Se puede prevenir antes de que se publique?

## 2. Método
Experimento aleatorizado a gran escala dentro de Twitter. Cuando un usuario intentaba publicar una respuesta que un clasificador consideraba potencialmente ofensiva, a un grupo se le mostraba un aviso invitándolo a revisarla y al grupo de control no. Se midió qué hacían con el tweet y cómo cambiaba su comportamiento posterior.

## 3. Resultados principales
Los usuarios que vieron el aviso cancelaron su tweet en alrededor del 9 % de los casos y, en conjunto, publicaron un 6 % menos de tweets ofensivos. El efecto se mantuvo en sus publicaciones futuras, lo que sugiere que el aviso también educa.

## 4. Análisis crítico
- **Fortaleza:** es evidencia causal en una plataforma real, no un experimento de laboratorio.
- **Limitación:** el efecto es moderado; el aviso no sustituye a la moderación, la complementa.
- **Limitación:** depende de un clasificador; si este se equivoca, molesta a usuarios con mensajes inocentes. Por eso importa que el clasificador esté bien calibrado.

## 5. Relación con nuestro proyecto
Es la base del "empujón" de nuestro simulador: cuando un comentario cae en la zona roja, antes de publicarlo se le pregunta al autor si quiere revisarlo, y el panel del moderador cuenta cuántas personas lo corrigieron. Esto conecta el sistema con el ODS 5 desde la prevención y no solo desde la censura. La buena calibración de nuestro modelo es justamente lo que reduce los avisos injustos que el paper señala como riesgo.
