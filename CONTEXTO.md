# CONTEXTO — tesisNNexo

Documento de contexto completo del proyecto de tesis y de su antecedente,
NewWorlds. Todo dato numérico que aparece acá fue medido o consultado
directamente; los valores tomados de la literatura están atribuidos.

Última actualización: 10 de septiembre de 2026.

---

# PARTE I — LA TESIS

## 1. La propuesta inscrita

**Título**

> Convolución, atención o recurrencia: comparación de arquitecturas de redes
> neuronales para la clasificación de señales de tránsito de exoplanetas en
> curvas de luz plegadas

**Modalidad:** Proyecto Propio. **Entrega:** diciembre de 2026.

**Autor:** Matías Fernández (matias.fernandeza@usm.cl). **Profesor guía:** Franco
Jorquera. **Profesor correferente:** Dagoberto Cabrera.

**Calendario de evaluación** (confirmado el 16 de septiembre de 2026, con la pauta
de la asignatura): primer avance 23 al 25 de septiembre (10%); segundo avance 19 al
23 de octubre (15%); tercer avance 23 al 26 de noviembre (25%); examen de título por
coordinar con la comisión (50%). Cada avance contempla entrega escrita y presentación
oral, y la calificación es individual.

**Objetivo general**

Comparar, bajo condiciones experimentales controladas, tres mecanismos de
procesamiento de curvas de luz plegadas en fase (redes convolucionales, atención
multi-cabezal y redes recurrentes) aplicados a la clasificación de señales de
tránsito de exoplanetas, evaluando cada mecanismo sobre la curva completa.

**Objetivos específicos**

1. Construir el conjunto de datos a partir de los productos de validación de
   datos (DV) de la misión Kepler, con KOIs confirmados como positivos y KOIs
   identificados como falsos positivos como negativos, vinculando cada KOI con
   su señal mediante el identificador de TCE.
2. Implementar las tres variantes de modo que cada mecanismo se aplique de forma
   consistente a la totalidad de la curva, vista global y vista local.
3. Igualar entre las tres variantes la cantidad de parámetros entrenables y la
   profundidad de la etapa de extracción de características.
4. Construir la variante puramente convolucional con profundidad suficiente para
   que su campo receptivo cubra la totalidad de cada vista, verificado por
   medición directa.
5. Entrenar las tres variantes sobre datos y particiones idénticos con varias
   semillas aleatorias, evaluando con AUC-ROC, precisión, recall y F1, y
   reportando media y desviación estándar.
6. Determinar si las diferencias observadas superan la variación atribuible al
   azar del entrenamiento.
7. Analizar los errores de cada variante según período orbital, profundidad del
   tránsito, radio planetario y relación señal-ruido.
8. Documentar los resultados, positivos o negativos, y derivar recomendaciones
   de diseño.

## 2. La pregunta y por qué está abierta

Los sistemas de referencia adoptan mecanismos distintos para el mismo punto de
su arquitectura, y ninguna comparación publicada permite atribuir las
diferencias de rendimiento a un mecanismo en particular.

Hay además una tensión teórica específica con la recurrencia. Las capas
recurrentes se emplean para modelar dependencias temporales, pero **el plegado
en fase destruye deliberadamente el orden temporal**: cada punto de la curva
plegada promedia observaciones de órbitas distintas, potencialmente separadas por
años. La capa recurrente recorre entonces un eje de fase, no una secuencia
temporal, y la justificación habitual para emplearla deja de aplicar.

Existe una razón alternativa por la que recurrencia y atención podrían aportar:
una capa convolucional observa solo una vecindad acotada, de modo que alcanzar
contexto global exige apilar profundidad o incorporar un mecanismo que relacione
posiciones distantes. Esa capacidad es necesaria en el dominio —una binaria
eclipsante produce una caída principal y otra secundaria separadas por medio
ciclo—. La pregunta es cuál de las tres vías lo resuelve mejor.

## 3. Estado del arte

### 3.1 Sistemas por mecanismo

| Sistema | Año | Arquitectura | Entrada | Rendimiento |
|---|---|---|---|---|
| **AstroNet** | 2018 | CNN vista dual: 10 capas conv globales (5 bloques × 2, k=5, maxpool 5/2), 4 locales (2 bloques × 2, maxpool 7/2), luego 4 densas de 512 | Plegada 2001+201 | El fundacional. 8.793.313 parámetros. Repo archivado desde ago-2023 |
| **AstroNet-Triage** | 2019 | CNN adaptada a TESS | Plegada | Precisión 74%, recall 97%. En el pipeline QLP oficial de TESS |
| **AstroNet-Triage-v2** | 2023 | CNN, 5 clases | 7 representaciones, 1×5.248 | F1 0,85 |
| **ExoMiner** | 2022 | CNN multi-rama | 1×780 | Kepler: precisión 0,99, recall 0,93, F1 0,96. Validó 301 planetas |
| **ExoMiner++** | 2026 | CNN multi-rama ampliada | 19.560 dims + 38 escalares | TESS F1 0,94. Validó 370, catalogó 7.330 |
| **ExoMiner++ 2.0** | 2026 | + rama de imagen diferencia | Productos DV completos | 222.000 TCEs de imágenes FFI |
| **DART-Vetter** | 2025 | CNN simple, 5 bloques (16-256 filtros) + densa 512 | **Solo 201 bins + período + época** | 527.329 parámetros, recall ≥91% |
| **WATSON-Net** | 2025 | CNN multi-rama | Kepler DR25 | 10 modelos calibrados, validación cruzada 10-fold |
| **ExoNet** | 2026 | CNN + atención 8 cabezales sobre ~31 pasos comprimidos | Global 1001 + local 1001 + 8 escalares | TESS. ~4,9M parámetros. **Ojo:** no confundir con el «Exonet» de Ansdell et al. 2018, una CNN derivada de AstroNet con centroides y parámetros estelares, que es el que citan Hernàndez-Carnerero et al. Al citar a ambos hay que distinguirlos explícitamente |
| **Thomas et al.** | 2025 | CNN + BiLSTM + atención | Plegada, Kepler DR25 | F1 0,910 ± 0,008, AUC 0,984 ± 0,004. Confirmó 3 planetas. 80 ms por candidato |
| **Hernàndez-Carnerero et al.** | 2025 | CNN + LSTM + atención aditiva | Plegada, Kepler y TESS | Ver sección 4 |
| **Salinas et al.** | 2025 | Transformer, 4 capas de auto-atención, dim 512 | **Curva cruda** | ~37,8M parámetros. TESS FFI: AUC 0,88, F1 0,82. 214 candidatos nuevos |
| **ExoVeil** | 2026 | Transformer encoder 6 capas | **Curva cruda** | 3,2M parámetros. Kepler: AUC 0,938. Detecta tránsitos únicos |

No basados en redes neuronales: **RAVEN** (2025, árboles con gradient boosting +
procesos gaussianos, AUC >97%, precisión 97% con recall 66%) y **LEO-Vetter**
(2025, métricas de flujo y píxeles con umbrales pass/fail). Antes del aprendizaje
profundo: Autovetter (2015, random forest), Robovetter (2018), SIDRA.

### 3.2 Adopción real

| | Estrellas GitHub | Forks | Estado |
|---|---|---|---|
| AstroNet (`google-research/exoplanet-ml`) | 324 | 121 | **Archivado** (10-ago-2023) |
| ExoMiner (`nasa/ExoMiner`) | 88 | 25 | Activo, licencia NASA Open Source |

Son artefactos de investigación, no productos de uso masivo. Su impacto está en
las validaciones que produjeron, no en su base de usuarios.

### 3.3 De dónde sacan el período

**Ninguno lo calcula.** Todos lo heredan del pipeline oficial de la misión.
AstroNet usa el catálogo Autovetter Q1–Q17 DR24 (20.367 TCEs con `tce_period`,
`tce_time0bk`, `tce_duration`); ExoMiner usa los productos DV de SPOC.

El pipeline de Kepler emplea **TPS** (*Transiting Planet Search*): banco de
filtros de octava con wavelets Daubechies de 12 coeficientes, estimación de la
densidad espectral de potencia del ruido en función del tiempo, filtro de
blanqueado, y luego combinación de estadísticos de evento simple (SES) plegados a
períodos de prueba entre 0,5 días y la mitad del intervalo observado. Umbral:
**7,1σ** para declarar un TCE.

TPS es estructuralmente más eficiente que BLS o TLS porque calcula el filtro
adaptado **una sola vez** y después solo suma los SES precalculados en las
posiciones correspondientes a cada período de prueba. BLS y TLS reevalúan el
ajuste de plantilla en cada período.

El código de TPS es abierto (`nasa/kepler-pipeline`) pero el propio repositorio
advierte que no se espera que pueda compilarse ni ejecutarse fuera de NASA, por
dependencias de MATLAB y restricciones de licencia.

### 3.4 Los conjuntos de datos de AstroNet y HC2025

Verificado el 14 de septiembre de 2026 en los textos de ambos papers.

| | AstroNet (Shallue & Vanderburg 2018) | HC2025, Kepler | Esta tesis |
|---|---|---|---|
| Unidad | TCE | TCE | KOI |
| Etiquetas | Autovetter Planet Candidate Catalog DR24, columna `av_training_set`, producidas por inspección manual y otros diagnósticos | Las mismas | Tabla `cumulative` del NEA, disposición + banderas de falso positivo |
| Positivos | PC: 3.600 | PC: 3.600 | CONFIRMED: 2.733 |
| Negativos | AFP 9.596 + NTP 2.541 = 12.137 | Los mismos | FP con `nt` o `ss`: 3.086 |
| Descartados | UNK: 4.630 | UNK | CANDIDATE y FP solo por centroide o efeméride |
| Razón neg:pos | 3,37 | 3,37 | 1,13 |
| Curvas | PDCMAP desde MAST, aplanadas con B-spline propio | PDCSAP DR25, B-spline propio | `LC_DETREND` de los DVT |
| Partición | Aleatoria 80/10/10 | Aleatoria 80/10/10 | Agrupada por estrella 80/10/10 |
| Prueba | 1.523 TCEs | 1.209 neg + 366 pos | 583 |

**Un dato clave de AstroNet:** solo 661 de sus 1.523 TCEs de prueba están en la
tabla de KOIs DR25, porque el Robovetter solo promueve a KOI el subconjunto más
plausible de TCEs. Más de la mitad de su conjunto son señales que nunca llegaron a
ser KOI: artefactos, variabilidad y binarias evidentes. Nuestros negativos, en
cambio, son todos KOIs, es decir señales que ya parecieron planetas lo bastante
para ser promovidas.

Los autores de AstroNet reconocen errores de etiqueta: encontraron ejemplos mal
etiquetados al revisar a mano, como KOI 2950.01 y 5308.01, binarias eclipsantes
etiquetadas PC en el catálogo de Autovetter. Asumen que su efecto es menor.

**AUC en prueba de AstroNet** (Tabla 2 del paper), por arquitectura y vista:

| | Global | Local | Global + local |
|---|---:|---:|---:|
| Lineal | 0,922 | 0,933 | 0,963 |
| Totalmente conectada | 0,961 | 0,965 | 0,977 |
| Convolucional | 0,985 | 0,973 | 0,988 |

El conjunto de TESS de HC2025 es el de AstronetVetting (Yu et al. 2019): TCEs de
los sectores 1 a 5 etiquetados a mano por una sola persona (PC 493, EB 2.240, IS
816, V 976, O 3, J 11.642), 14.480 tras limpieza, con muy pocos positivos: 349 en
entrenamiento y 48 en prueba.

## 4. El antecedente crítico: Hernàndez-Carnerero et al. (2025)

> Àlvar Hernàndez-Carnerero, Miquel Sànchez-Marrè y Juan Carlos Morales (2025).
> *Additive Attention for Vetting Transiting Exoplanet Candidates*.
> The Astronomical Journal, 170:21 (25 pp). DOI 10.3847/1538-3881/add2f1
> Recibido 2024-08-13, aceptado 2025-04-07, publicado 2025-06-06.
> UPC Barcelona (IDEAI), ICE-CSIC, IEEC.

**Es el trabajo más próximo a esta tesis y debe citarse de forma central.**

### 4.1 Qué investiga

Dos preguntas simultáneas: si las arquitecturas basadas en LSTM son efectivas
frente a los métodos convolucionales, y si la atención aditiva aporta. Su
contribución declarada es el mecanismo de atención, no una comparación
sistemática de los tres mecanismos.

### 4.2 Protocolo

- Kepler (vistas global y local concatenadas, 2202 pasos) y TESS (global, local y
  secundaria más un escalar, 324 pasos).
- **Datos de Kepler, verificados en la sección 3.1 del paper.** No usan KOIs: usan
  **TCEs** del *Autovetter Planet Candidate Catalog* Q1–Q17 DR24, con la columna
  `av_training_set` como verdad (etiquetas asignadas mayormente por humanos): PC
  3.600, AFP 9.596, NTP 2.541, UNK 4.630. Positivo = PC; negativo = AFP + NTP;
  UNK se descarta. Las curvas son `PDCSAP_FLUX` por trimestre desde MAST (DR25),
  con su propio detrending: aplanado por trimestre, borrado de los puntos en
  tránsito de todos los TCE de la estrella y ajuste de B-spline con el
  espaciado de nodos elegido por BIC y recorte iterativo a 3σ. Es el pipeline de
  AstroNet.
- Partición 80/10/10. Kepler entrenamiento: 9.683 negativos, 2.906 positivos.
  Prueba: 1.209 negativos, 366 positivos.
- **Ensemble de 10 modelos** por configuración, promediando la salida.
- Entropía cruzada binaria, Adam. GPU NVIDIA GTX 1650 Ti Max-Q.

### 4.3 Las cinco configuraciones

| # | Modelo |
|---|---|
| 1 | Baseline: una capa LSTM de **1 unidad** + densa sigmoide |
| 2 | Baseline con atención: la LSTM devuelve secuencias + atención aditiva |
| 3 | Optimized: se agregan capas convolucionales y más unidades LSTM, sin atención |
| 4 | Optimized con atención: convolución + LSTM + atención aditiva |
| 5 | Astronet / AstronetVetting reimplementados |

### 4.4 Resultados (Tabla 1 del paper)

**Kepler**

| Modelo | Accuracy | Sensibilidad | AUC |
|---|---|---|---|
| Baseline | 0,7676 ± 0,000 | **0,0 ± 0,000** | **0,4988 ± 0,115** |
| Baseline con atención | 0,8584 ± 0,006 | 0,7350 ± 0,043 | 0,9009 ± 0,012 |
| Optimized | 0,9365 ± 0,003 | 0,9016 ± 0,032 | 0,9758 ± 0,008 |
| **Optimized con atención** | 0,9556 ± 0,003 | 0,9126 ± 0,027 | **0,9852 ± 0,007** |
| **Astronet** | 0,9486 ± 0,003 | 0,8989 ± 0,034 | **0,9841 ± 0,008** |

**TESS**

| Modelo | Accuracy | Sensibilidad | AUC |
|---|---|---|---|
| Optimized con atención | 0,9785 ± 0,004 | 0,5208 ± 0,104 | 0,9720 ± 0,045 |
| **AstronetVetting** | **0,9792 ± 0,004** | 0,4792 ± 0,129 | 0,9645 ± 0,050 |

### 4.5 Conteos de parámetros

| Modelo | Parámetros |
|---|---|
| Baseline con atención (Kepler / TESS) | 2.219 / 341 |
| **AstroNet (Kepler)** | **8.793.313** |
| **AstronetVetting (TESS)** | **2.216.593** |
| **Mejor modelo propio (Kepler)** | **2.754.173** |
| **Mejor modelo propio (TESS)** | **3.339.154** |
| Transformer de Salinas et al., estimado por los autores | ~37.828.608 |

Cita textual: *"AstronetVetting contains 2,216,593 trainable parameters, which is
less than the 3,339,154 parameters our best model for TESS data contains."*

### 4.6 Los cuatro hallazgos que sostienen esta tesis

**a) Su mejor modelo empata con AstroNet.** AUC 0,9852 contra 0,9841 en Kepler:
diferencia de 0,0011, siete veces menor que las desviaciones estándar reportadas.
En TESS, AstronetVetting obtiene mejor accuracy.

**b) El presupuesto de parámetros no está controlado y varía de forma dispar.**
En Kepler su modelo usa un tercio de los de AstroNet (2.754.173 vs 8.793.313); en
TESS usa un 50,64% más que AstronetVetting. Esa disparidad impide atribuir las
diferencias al mecanismo.

**c) Una LSTM aislada fracasa por completo.** El Baseline alcanza AUC 0,4988 con
sensibilidad 0,0: clasifica todo como negativo. Azar puro. Todo el rendimiento
aparece cuando se agregan las capas convolucionales.

**d) La recurrencia cuesta caro en tiempo.** AstroNet requiere 5 s por época y
AstronetVetting 2 s; los modelos con LSTM requieren 79 s (Kepler) y 42 s (TESS):
entre 16 y 21 veces más. Los autores lo atribuyen explícitamente a las capas
recurrentes.

### 4.7 Qué no resuelve

1. No controla el presupuesto de parámetros; declaran explícitamente que no
   buscaban máxima precisión.
2. No construye una variante puramente convolucional propia: su única referencia
   sin recurrencia es la reimplementación de AstroNet, que difiere en muchos
   aspectos además de la ausencia de recurrencia.
3. La atención se superpone a la recurrencia, nunca se contrastan como
   alternativas excluyentes.

**Esos tres puntos delimitan el aporte de esta tesis.**

### 4.8 La arquitectura real, reconstruida desde el Apéndice

El Apéndice A.2 del paper da el conteo de parámetros capa por capa. Reconstruido,
el modelo *Optimized con atención* para Kepler es:

```
Columna global (2001 bins)                          Columna local (201 bins)
  2 × Conv1d k=10, 128 filtros, SIN pooling           2 × Conv1d k=10, 128 filtros
  2001 → 1992 → 1983                                  201 → 192 → 183
  LSTM 500 → LSTM 200 → LSTM 100  (tanh)              LSTM 200 → 100 → 50
  atención aditiva → contexto de 100                  atención aditiva → contexto de 50
  2.106.661 parámetros                                579.411 parámetros

Fusión: concat[100 | 50] = 150 → 3 × densa 150 → densa 1 sigmoide   (68.101)
```

**a) La capa bajo examen se come el presupuesto.** Las seis capas LSTM son
2.353.000 parámetros, el **85,4%** del modelo. Convoluciones 12,0%, densas 2,5%.
En NewWorlds el BiLSTM es el 82,9%. El paralelo entre ambos sistemas es casi
exacto, y es un argumento a favor de igualar el presupuesto: en las dos
arquitecturas recurrentes, el mecanismo evaluado concentra más de cuatro quintos
de la capacidad.

**b) La atención es el 0,08% del modelo.** 2.085 + 235 = **2.320 parámetros** de
2.754.173. Su atención aditiva está deliberadamente reducida: fijan
`attention_units = 1`, colapsan la matriz `U_a` a un vector de m pesos y
reemplazan `W_a·s_{i−1}` por un escalar entrenable `Z_a`. Produce un puntaje
escalar por paso temporal — está mucho más cerca de un *pooling* ponderado
aprendido que de la atención multi-cabezal que evalúa la variante `attention` de
esta tesis. **No son el mismo mecanismo y no deben presentarse como tal.**

**c) El hallazgo enterrado: una densa por posición iguala a la atención.** Los
autores mencionan de paso que, durante la experimentación, *«se lograron
resultados similares entrenando un modelo con una sola unidad densa que asigna un
peso distinto por elemento de la secuencia»* — **2.203 parámetros, sin ningún
mecanismo de atención**, frente a los 2.219 del Baseline con atención.

Esto toca el centro de la pregunta de tesis. En una curva plegada y bineada el
tránsito está **siempre en el mismo bin**: la posición es fija por construcción.
En ese régimen un vector estático de pesos por posición hace el mismo trabajo que
un mecanismo que elige dónde mirar según el contenido, porque no hay nada que
elegir. Es un argumento en contra de la atención sobre este dominio, publicado
dentro del paper que propone la atención, y que ningún resumen recoge.

**d) Sus columnas no comprimen la secuencia.** Conv con padding válido y **sin
pooling en ninguna parte**: 2001 → 1983, una reducción de 1,009×. Las tres LSTM
apiladas recorren esos 1983 pasos. Todos los demás sistemas del estado del arte
comprimen entre 32 y 34 veces antes de aplicar su mecanismo:

| Sistema | Entrada global | Pasos al llegar al mecanismo | Compresión |
|---|---|---|---|
| AstroNet | 2001 | 59 (aplanado a densas) | 34× |
| ExoNet | 1001 | 31 (atención acá) | 32× |
| NewWorlds | 200 | 50 (BiLSTM acá) | 4× |
| **Hernàndez-Carnerero** | 2001 | **1983 (LSTM acá)** | **1,009×** |

Ahí está la explicación completa de los 79 s por época contra los 5 s de
AstroNet, y **es una decisión de diseño, no una propiedad de la recurrencia**.
Consecuencia directa para esta tesis: si las tres variantes comparten la misma
etapa convolucional, la desventaja de tiempo de la recurrencia se reduce
drásticamente. La penalización de 16× que el paper atribuye a las capas
recurrentes es, en buena medida, atribuible a no haber comprimido.

### 4.9 Objeciones metodológicas

Ninguna invalida el paper; todas son diferencias que el diseño de esta tesis ya
resuelve, y sirven para el capítulo de trabajo relacionado.

1. **Partición aleatoria por instancia, sin agrupar por estrella.** Dividen
   80/10/10 por instancia. Un sistema multi-planeta produce varios TCE de la
   misma estrella, plegados de la misma curva aplanada, y nada impide que uno
   caiga en entrenamiento y otro en prueba. En el catálogo de esta tesis, 854
   KOIs comparten estrella con otro.
2. **Etiquetas DR24 sobre curvas DR25.** Lo admiten: *«un emparejamiento 1:1 de
   los TCE es improbable, lo que puede introducir cierto grado de ruido de
   etiqueta»*.
3. **Falsos positivos no discriminables entre los negativos.** Sus negativos son
   AFP + NTP completos, lo que incluye tránsitos reales de estrellas vecinas.
   Pone un techo idéntico a todas sus configuraciones.
4. **El ensemble de diez multiplica el costo por diez.** Sus 79 s por época son
   por modelo; replicar el protocolo exactamente multiplicaría por diez cualquier
   presupuesto de cómputo.

### 4.10 Una salvedad sobre los conteos de parámetros

Los 8.793.313 de AstroNet son los que reporta Hernàndez-Carnerero para **su
reimplementación**, no una cifra del paper original. Recalculando sobre la
configuración publicada en `google-research/exoplanet-ml` no da exactamente ese
número, lo que sugiere diferencias de implementación. Es un detalle menor pero
relevante para una tesis cuyo argumento central es que los presupuestos de
parámetros no están estandarizados entre trabajos: ni siquiera las cifras de
referencia lo están.

## 5. Diseño experimental

### 5.1 Las tres variantes

Comparten una etapa convolucional inicial idéntica y difieren únicamente en el
mecanismo que integra el contexto de la curva:

| Variante | Mecanismo | Referencia |
|---|---|---|
| `conv` | Profundidad convolucional — pila dilatada residual (§5.6) | AstroNet, ExoMiner, DART-Vetter |
| `attention` | Atención multi-cabezal | ExoNet |
| `recurrence` | BiLSTM | Hernàndez-Carnerero, Thomas et al. |

Cada mecanismo se aplica a **ambas vistas**, global y local, no solo a una.

### 5.2 Controles

- **Parámetros entrenables igualados** entre las tres variantes, con tolerancia
  declarada (el ancho de capa es entero, no se cae exacto en el presupuesto).
- **Profundidad de la etapa de extracción igualada.**
- **Campo receptivo verificado por medición directa** en la variante
  convolucional: debe cubrir la totalidad de cada vista.
- **Varias semillas por variante**, reportando media y desviación estándar.
- **Contraste contra el ruido**: una diferencia solo cuenta si supera la
  variación entre corridas.

### 5.3 El presupuesto no se optimiza

La cantidad de parámetros es una **restricción del experimento**, no una variable
a ajustar. Queda fuera del espacio de búsqueda de Optuna: el optimizador propone
la forma (learning rate, dropout, kernels, número de capas) y `budget.py` despeja
el ancho de capa que hace caer el conteo dentro del presupuesto. Ninguna
configuración inválida llega a evaluarse.

### 5.4 Óptimo por variante, mismo presupuesto de búsqueda

Cada arquitectura recibe su propia búsqueda de hiperparámetros, con idéntico
número de pruebas e idénticos rangos. Cada variante compite en su mejor forma y
la equivalencia del esfuerzo de ajuste queda declarada y es verificable.

### 5.5 Punto de inserción del mecanismo — DECIDIDO

Decidido el 10 de septiembre de 2026. El esqueleto compartido es:

```
vistas de entrada → [etapa convolucional compartida] → [MECANISMO] → [fusión] → logit
```

El mecanismo recibe un tensor de forma `(L, C)`. La decisión es cuánto vale `L`,
es decir cuánto trabajo hace la etapa compartida antes de entregar la secuencia.

**Profundidad simétrica, 2 bloques por rama:**

| | Entrada | Al llegar al mecanismo | Compresión |
|---|---:|---:|---:|
| Vista global | 2001 | **500** | 4× |
| Vista local | 201 | **50** | 4× |

Las dos ramas llevan la misma profundidad de extracción. Es una afirmación más
limpia de defender en una tesis sobre control experimental que justificar
profundidades distintas por rama — aunque AstroNet mismo sea asimétrico (5
bloques en la global, 2 en la local).

**Costo estimado**, extrapolando linealmente entre los 50 y los 4000 pasos
medidos en §16, de modo que vale como orden de magnitud:

| | L = 500 | L = 62 (alternativa descartada) |
|---|---:|---:|
| s/batch (batch 16) | 0,122 | 0,015 |
| s/época (5.819 muestras) | 44 | 5,5 |
| 50 épocas, una corrida | 37 min | 4,6 min |
| 15 corridas finales | **9,2 h** | 1,1 h |

Unas 8× más caro, y la búsqueda de Optuna lo multiplica otra vez. **Ese costo
cae casi entero sobre la variante `recurrence`**, que escala con L; la atención,
pese a ser O(L²), a 500 pasos son 7,8 MB de memoria y unos 4 ms — trivial.

Alternativas descartadas: profundidad simétrica de 3 bloques (global 250, local
25), y profundidad asimétrica al estilo AstroNet (global 62, local 50), que era
la más barata y la que replica la compresión de ~32× que converge el campo.

### 5.6 El mecanismo de cada variante — DECIDIDO

Decidido el 10 de septiembre de 2026. Los tres son **operadores
secuencia-a-secuencia con campo receptivo global**, seguidos del mismo pooling y
la misma cabeza. Lo único que cambia es el operador:

| Variante | Mecanismo | Forma |
|---|---|---|
| `conv` | Pila de 8 bloques residuales dilatados, kernel 3, dilataciones 1·2·4·8·16·32·64·128 | `L×C → L×C` |
| `attention` | Atención multi-cabezal | `L×C → L×C` |
| `recurrence` | BiLSTM | `L×C → L×2H` |

**Por qué dilatadas en `conv`.** En AstroNet no hay mecanismo: la pila baja hasta
59 posiciones y el aplanado hacia la densa integra el contexto. Esa salida está
cerrada acá porque **la cabeza de fusión es compartida**: si el mecanismo de
`conv` fuera aplanar más una densa, tendría una capa densa que las otras dos no
tienen, y estarías comparando *atención+cabeza* contra *BiLSTM+cabeza* contra
*solo cabeza*.

La convolución es local, así que necesita profundidad para alcanzar contexto
global. Con kernel 3, el campo receptivo crece **linealmente** al apilar
(`RF = 1 + 2n`): harían falta **250 capas** para cubrir 500 pasos. Duplicando la
dilatación en cada capa crece **exponencialmente** (`RF = 2ⁿ⁺¹ − 1`):

```
capa       1    2    3    4    5     6     7     8
dilatación 1    2    4    8   16    32    64   128
RF         3    7   15   31   63   127   255   511
                              ↑                 ↑
                       cubre la local    cubre la global
                          (50)              (500) ✓
```

Dilatar **no cuesta parámetros**: un `Conv1d(C, C, k=3, dilation=128)` tiene los
mismos pesos que uno con `dilation=1`. Solo cambia de dónde lee.

**Residual** porque ocho capas apiladas se entrenan mal: el gradiente se atenúa
al atravesarlas. Con `y = x + F(x)` el bloque aprende la corrección, y si no
sirve puede volverse transparente. El atajo es la identidad, sin parámetros.

**Sin gridding.** Las pilas dilatadas pueden dejar el campo receptivo ancho pero
con agujeros si las dilataciones no incluyen el 1. Con la progresión 1·2·4·8… no
ocurre: verificado trazando las conexiones capa por capa — con 4 capas se
alcanzan **31 de 31** posiciones, ninguna afuera. **`receptive.py` debe medir
cobertura además de alcance**, para detectar ese modo de fallo.

Alternativa descartada: apilar bloques con pooling hasta `L = 1`
(`500→250→…→1`). Es más barata y también cubre todo, pero sería un operador de
*submuestreo* mientras las otras dos preservan el largo. Esa diferencia
estructural se sumaría a la del mecanismo y después no podría separarse en el
análisis.

### 5.7 Nivelación del presupuesto — DECIDIDO

Decidido el 10 de septiembre de 2026.

**El presupuesto es un techo duro de 700.000 parámetros** para el **mecanismo más
sus proyecciones** — la parte que se compara. La etapa de extracción y la cabeza
se suman por encima, llevando el modelo completo a unos 800.000. Es defendible
porque **la extracción y la cabeza son idénticas en las tres variantes**: son una
constante común que no afecta la comparación. Lo que hay que igualar es lo que
difiere.

**La tolerancia es el techo, y no hay piso** (decidido el 10 de septiembre de
2026). `budget.py` toma el **mayor `C_mec` que entre bajo los 700.000**. Como
`C_mec` es entero, el conteo nunca cae exacto.

**La cifra a declarar en la metodología es la cota sobre todo el espacio de
búsqueda: 5,27%.** No la de un corte particular. `C_mec` se despeja a partir de
lo que Optuna proponga, así que la configuración ganadora de cada variante no se
conoce hasta terminar la búsqueda; lo que sí se garantiza de antemano es que
**elija lo que elija Optuna, las tres quedan dentro de ese margen**:

```
mínimo   661.568   attention, 3 capas, 8 cabezales   (94,5% del techo)
máximo   698.384   recurrence, 3 capas               (99,8% del techo)
```

Para dimensionarlo: Hernàndez-Carnerero comparan modelos que difieren en un
factor de 3,2× en Kepler y 1,5× en TESS. Acá la diferencia máxima posible es del
5,27%.

**El peor caso lo produce la atención con muchos cabezales**, y es un sesgo
interno que conviene tener declarado. La divisibilidad obliga a redondear `C_mec`
al múltiplo inferior de `n_heads`:

| Cabezales | `C_mec` (1 capa) | Aprovechamiento |
|---:|---:|---:|
| 2 | 278 | 99,1% |
| 4 | 276 | 97,7% |
| 8 | 272 | **95,1%** |

Con 8 cabezales la atención compite con un 4% menos de parámetros que con 2, de
modo que **Optuna podría preferir 2 cabezales no porque funcione mejor sino
porque le rinde más presupuesto**. Se decidió no restringir el rango: acotarlo
sería acotar el espacio que §5.4 promete que cada variante puede recorrer. Queda
declarado y se revisará si el análisis lo justifica.

**Para `conv` el presupuesto es determinista: `C_mec = 130` siempre.** No tiene
profundidad libre —la ancla el campo receptivo— ni cabezales, de modo que en su
búsqueda la arquitectura es idéntica en todas las pruebas y solo varían el
learning rate, los dos dropouts, el weight decay y el batch size.

**El problema.** A un mismo ancho `C` los tres mecanismos pesan muy distinto, y a
un mismo presupuesto cada uno requiere un ancho distinto:

| `C` | conv dilatada | BiLSTM | atención |
|---:|---:|---:|---:|
| 64 | 99.840 | 66.048 | 16.640 |
| 128 | 396.288 | 263.168 | 66.048 |

Despejando para 100.000 parámetros: conv `C=64`, BiLSTM `C=78`, atención
`C=157`. **La atención recibe 2,5× los canales de la convolución**, y esa razón
se mantiene en todos los presupuestos porque los tres crecen como `C²` con
constantes distintas.

Pero si la etapa de extracción es compartida e idéntica, entrega **un solo
`C_comp`** a las tres. Las dos cosas no pueden ser ciertas a la vez.

**La solución: cada mecanismo tiene su propio ancho interno.**

```
(L, C_comp) → proyección de entrada → (L, C_mec) → MECANISMO → (L, C_mec)
            → proyección de salida  → (L, C_comp) → pooling → cabeza compartida
```

Una **proyección** es un `Conv1d(C_in, C_out, kernel_size=1)`: recombina los
canales en cada posición sin tocar el largo de la secuencia. La de entrada existe
porque la etapa compartida entrega un ancho único; la de salida, porque la cabeza
de fusión también es compartida y debe recibir la misma forma de las tres.

**Lo que cuestan**, con `C_comp = 64` y 460.000 para el mecanismo:

| Variante | `C_mec` | Mecanismo | Proyecciones | % en proyecciones |
|---|---:|---:|---:|---:|
| conv dilatada | 135 | 440.640 | 17.479 | 3,8% |
| BiLSTM | 165 | 436.920 | 21.349 | 4,7% |
| atención | 322 | 416.024 | 41.602 | **9,1%** |

No es parejo: la atención paga el doble que la convolución, porque las
proyecciones cuestan `C_comp × C_mec` y ella necesita ser más ancha.
**Consecuencia: `C_comp` conviene chico.** Con `C_comp = 96` la atención se va al
13,3% en pura conversión; con 48, baja al 6,9%.

**`budget.py` debe contar las proyecciones.** No puede despejar `C_mec` mirando
solo el mecanismo, porque las proyecciones dependen de `C_mec`:

```
f(C_mec) + 2·C_comp·C_mec + C_mec + C_comp  ≤  presupuesto
```

Si las olvidara, las tres se pasarían del presupuesto en distinta medida, y la
atención el doble que las otras.

**Objeción anticipada para la defensa.** Meter una convolución de kernel 1 en las
variantes `attention` y `recurrence` no las contamina: **un kernel 1 no tiene
campo receptivo**, mira una sola posición y no puede hacer nada del trabajo de
integrar contexto, que es lo que se compara. Es un cambio de base. Las
proyecciones Q, K, V de cualquier transformer son exactamente esto. Además están
en las tres variantes por igual.

### 5.8 La etapa de extracción compartida — DECIDIDO

Decidido el 10 de septiembre de 2026. **`C_comp = 64`**, con dos bloques por
rama al estilo AstroNet:

```
por rama:
  Conv1d(1  → 32, k=5) → act → Conv1d(32 → 32, k=5) → act → MaxPool(2)
  Conv1d(32 → 64, k=5) → act → Conv1d(64 → 64, k=5) → act → MaxPool(2)

  global  2001 → 1000 → 500 × 64        local  201 → 100 → 50 × 64
```

Costo: **36.192 parámetros por rama, 72.384 por las dos.** Se suman por encima
del presupuesto del mecanismo, y son idénticos en las tres variantes.

**Campo receptivo de la extracción: 28 bins de entrada.** Para KIC 757450, con
bins globales de 6,39 min, son **3,0 h contra un tránsito de 2,07 h**: la
extracción alcanza a ver el tránsito entero antes de entregárselo al mecanismo.
Es la escala correcta para un extractor de rasgos locales — ni tan corto que solo
vea ruido, ni tan largo que empiece a hacer el trabajo que se está comparando.

**Por qué 64 y no 256 como AstroNet.** La capacidad de información en el punto
del mecanismo es `L × C`, no `C` a secas. Como la decisión §5.5 dejó `L = 500` en
vez de comprimir a 62, cada canal vale mucho más acá que en las referencias:

| | Posiciones × canales | Capacidad |
|---|---|---:|
| AstroNet, rama global | 59 × 256 | 15.104 |
| ExoNet | 31 × 256 | 7.936 |
| NewWorlds | 50 × 64 | 3.200 |
| **Esta tesis** | **500 × 64** | **32.000** |

Con `C_comp = 64` la capacidad **duplica la de AstroNet**, y hasta `C_comp = 32`
la superaría. Copiar sus 256 canales sería copiarlos fuera de contexto: ellos los
usan sobre 59 posiciones. Además `C_comp = 256` costaría 1.149.696 parámetros de
extracción —el doble del presupuesto del mecanismo— y llevaría el peaje de las
proyecciones de la atención al **29%**.

**Por qué dos convoluciones por bloque (cuatro por rama) y no una.** El criterio
es que la extracción alcance a ver **un tránsito entero** antes de entregarle los
rasgos al mecanismo, para que emita descriptores de forma y no fragmentos.

En la **vista global el criterio no se puede aplicar**: el ancho del tránsito
varía más de cien veces (p5 = 3,3 bins, p50 = 37,7, p95 = 384,0), de modo que
ninguna extracción razonable los cubre a todos.

En la **vista local sí**, y de forma tajante, precisamente por la invariancia que
compra `k = 4`: la ventana mide 8 duraciones sobre 201 bins, así que **el tránsito
ocupa ~25 bins en todas las estrellas**.

| Convs por rama | RF | Params/rama | ¿Cubre los 25 bins? |
|---:|---:|---:|---|
| 2 | 16 | 10.496 | **No** |
| **4** | **28** | **36.192** | **Sí** |
| 6 | 40 | 61.888 | Sí, con margen |

Con una convolución por bloque, ninguna posición de la vista local llega a ver un
tránsito completo.

**RF 40 evaluado y descartado.** Cubriría 95,4% de las vistas locales contra
90,6%, y 51,8% de las globales contra 40,9%, por 51.392 parámetros más. Pero el
ancho del tránsito local está concentrado por diseño —hasta el p90 mide entre 25
y 27 bins, y RF 28 ya los cubre— así que los 4,8 puntos que gana son casi
enteramente las ventanas recortadas, que ya están marcadas como caso degradado
por otras razones. Y con RF 40 la extracción vería 1,6 duraciones: empezaría a
hacer contexto, que es el trabajo del mecanismo. **RF 28 se queda justo en el
borde: ve el tránsito y poco más.**

**Peaje resultante con `C_comp = 64`** y 560.000 para el mecanismo:

| Variante | `C_mec` | Proyecciones |
|---|---:|---:|
| `conv` | 149 | 3,5% |
| `recurrence` | 182 | 4,2% |
| `attention` | 357 | 8,3% |

### 5.9 Las dos ramas y la profundidad del mecanismo — DECIDIDO

**Invariante estructural: las dos ramas nunca se mezclan.** Cada una tiene su
extracción, su mecanismo y su proyección; se juntan únicamente en la cabeza. No
hay pesos compartidos entre ramas.

```
global 2001 → [extracción 2 bloques] → 500×64 → [mecanismo] → [proyección] → pooling ┐
                                                                                     ├→ cabeza
local   201 → [extracción 2 bloques] →  50×64 → [mecanismo] → [proyección] → pooling ┘
```

Consecuencia sobre el presupuesto: los 500.000–600.000 se reparten entre las dos
ramas, de modo que `C_mec` baja alrededor de un 30% respecto de un hipotético
mecanismo compartido (`conv` 104, `recurrence` 128, `attention` 248 con 560.000).
El efecto es parejo en las tres, así que no sesga la comparación.

**Profundidad del mecanismo, la regla:**

| Variante | Profundidad | Por qué |
|---|---|---|
| `conv` | **8 bloques en la global, 5 en la local** | Fijo. Lo exige el campo receptivo: `RF = 2ⁿ⁺¹ − 1` debe cubrir la vista (511 ≥ 500; 63 ≥ 50) |
| `attention` | Número de capas como **hiperparámetro de Optuna** | Una sola capa ya conecta todas las posiciones |
| `recurrence` | Número de capas como **hiperparámetro de Optuna**, mismo rango | Una sola capa de BiLSTM ya recorre la secuencia entera |

**Por qué `conv` sí escala con el largo y las otras no.** Para la convolución la
profundidad *es* el alcance: una capa ve 3 posiciones y el alcance global se
compra apilando. Para las otras dos, una capa ya cubre todo; apilar agrega
capacidad, no cobertura. Por eso la pila dilatada de 8 bloques sobre la vista
local desperdiciaría: con `L = 50`, los bloques 7 y 8 tienen dilataciones de 64 y
128, y **ninguno de sus taps laterales cae nunca dentro de los datos**. Son 4 de
24 pesos —el 17% de la pila local— con gradiente cero permanente, congelados en
su inicialización. En promedio el 27,2% del cómputo multiplicaría ceros.

**Por qué la profundidad de `attention` y `recurrence` no se fija por decreto.**
Apilar capas recurrentes no extiende el alcance, pero sí agrega **profundidad de
representación**: la capa 2 opera sobre los estados de la capa 1, o sea sobre
representaciones ya contextualizadas — un resumen de resúmenes, que no se
consigue ensanchando. Hernàndez-Carnerero usan 3 capas LSTM, y el paper aclara
cómo llegaron: *"ajustamos el número de capas y unidades y afinamos los
hiperparámetros en base al AUC"*. **Es resultado de una búsqueda empírica, no de
un principio.**

Fijar 1 capa por decreto tendría un problema: `conv` recibiría 8 capas de
composición no lineal y las otras dos una sola, al mismo presupuesto. La
profundidad no es solo el costo que `conv` paga por su alcance; es también una
ventaja representacional. Dejarla como hiperparámetro con rangos idénticos honra
lo que ya promete §5.4 —cada variante compite en su mejor forma— sin pretender
que la profundidad sea neutral.

**Nota de nomenclatura.** `k` se usó en este documento para dos cosas distintas:
el ancho de la ventana local en duraciones (`k = 4`, §6.6) y el tamaño del kernel
convolucional (5 en la extracción, 3 en la pila dilatada). En el código conviene
`K_DURACIONES` para el primero.

### 5.10 La cabeza de fusión — DECIDIDO

Decidido el 10 de septiembre de 2026.

```
rama → mecanismo → proyección (L × 64) → pooling promedio ┐
                                       → pooling máximo   ┴→ 128 por rama

concat de las dos ramas = 256
  → Linear(256 → 128) → activación → dropout
  → Linear(128 → 1) → sigmoide

33.025 parámetros
```

**Pooling: promedio y máximo concatenados.** Aplanar no es viable —500 × 64 =
32.000 valores por rama— y es lo que hace AstroNet, pero con 59 posiciones, no
con 500. El promedio dice cuánto responde cada canal en toda la vista; el máximo,
si existe *alguna* posición donde se dispara, que es el detector natural para
"hay una caída profunda en algún lado".

**Por qué el pooling no destruye la posición.** Normalmente preocuparía perder
*dónde* pasan las cosas, y en esta tarea la posición es decisiva: una caída en
fase 0 es el tránsito y una en 0,5 es un secundario. Pero **el mecanismo ya
integró la posición**: con campo receptivo total, el vector de cada posición
codifica "hay una caída en 0 y otra en 0,5". Esa información vive en los canales,
no en el índice. Es justamente lo que compra un mecanismo de alcance global.

**Por qué una capa oculta y no cero.** Como las dos ramas nunca se mezclan
(§5.9), **la cabeza es el único lugar del modelo donde la vista global y la local
pueden interactuar**. Una cabeza lineal solo suma evidencia; no puede representar
*"profundo en la local Y sin secundario en la global → planeta"*, que es la
conjunción que separa un planeta de una binaria eclipsante.

Con una capa oculta sí: cada unidad calcula `relu(Σ wᵢxᵢ + b)` sobre las 256
entradas de las dos vistas a la vez, y el umbral del ReLU convierte una suma en
un "y". Son 128 detectores de conjunción, combinados linealmente a la salida.

**Por qué 128 y no más.** Alternativas evaluadas, todas capaces de unir la
información:

| Cabeza | Parámetros | % del modelo |
|---|---:|---:|
| `Linear(256→1)`, sin oculta | 257 | 0,04% |
| **1 × 128** | **33.025** | **5,0%** |
| 1 × 256 | 66.049 | 9,6% |
| 3 × 128 | 66.049 | 9,6% |
| 3 × 150 (réplica de HC2025) | 84.001 | 11,7% |
| 4 × 512 sobre aplanado (AstroNet) | ~9,3 M | 93% |

Se eligió la más chica que permite interacción, por el principio de dejarle el
trabajo al mecanismo. La de AstroNet queda descartada de plano: sería el 93% del
modelo y la cabeza haría el trabajo que el experimento atribuye al mecanismo.

Replicar la cabeza de HC2025 se consideró por comparabilidad y se descartó: ya
difieren el preprocesamiento, las etiquetas, el criterio de negativos, la
extracción, el punto de inserción y el mecanismo, de modo que igualar la cabeza
no habilita una comparación directa. Y su ancho de 150 salió de la misma búsqueda
empírica que sus 3 capas LSTM, tuneado para un concat de 150, no de 256.

### 5.11 La arquitectura completa, y los anchos que despeja budget.py

```
global 2001×1 → [extracción 4 conv k=5, 2 maxpool] → 500×64 → [mecanismo] → [k=1 → 64] → pool ┐
                                                                                              ├→ cabeza → logit
local   201×1 → [extracción 4 conv k=5, 2 maxpool] →  50×64 → [mecanismo] → [k=1 → 64] → pool ┘
```

Anchos despejados con el techo de 700.000 para la parte comparada, **contando
por instanciación del módulo, no con fórmula** (ver más abajo):

| Variante | Capas | `C_mec` | Comparado | Total |
|---|---:|---:|---:|---:|
| `conv` | 8 / 5 | **130** | 697.838 | 804.015 |
| `recurrence` | 1 | 141 | 695.258 | 801.435 |
| `recurrence` | 2 | 90 | 688.628 | 794.805 |
| `recurrence` | 3 | 72 | 698.384 | 804.561 |
| `attention` | 1 | 276 | 684.056 | 790.233 |
| `attention` | 2 | 200 | 696.528 | 802.705 |
| `attention` | 3 | 164 | 693.848 | 800.025 |

**`budget.py` no puede despejar `C_mec` con una fórmula analítica: tiene que
instanciar el módulo y contar.** Las fórmulas a mano erraban sistemáticamente por
abajo, por tres motivos descubiertos al verificar `models/`:

- **El BiLSTM de PyTorch tiene dos vectores de sesgo, no uno.** `bias_ih` y
  `bias_hh` son separados, de modo que la fórmula correcta es
  `2·4·(C·H + H² + 2H)`. Un `BiLSTM(126,126)` tiene 256.032 parámetros, no los
  255.024 que daba la fórmula con un solo sesgo.
- **Las capas de normalización cuentan.** Los cuatro `BatchNorm1d` por rama de la
  extracción suman 768 entre las dos, y cada bloque de atención lleva un
  `LayerNorm` que aporta 992.
- Detalles de implementación de PyTorch en general.

Instanciar cuesta milisegundos por candidato y elimina una clase entera de error
silencioso — que sería el peor error posible en esta tesis, porque **el
presupuesto igualado *es* el control experimental**.

Se ve el intercambio que Optuna va a explorar en las dos variantes con
profundidad libre: **más capas se pagan con menos ancho**. `conv` no tiene esa
libertad, porque sus 8 y 5 bloques están anclados por el campo receptivo.

**Reparto del modelo completo** (variante `conv`, medido sobre el módulo real):

```
extracción (2 ramas)                73.152     9,1%
mecanismo + proyecciones           697.838    86,8%   <- lo que se iguala
cabeza                              33.025     4,1%
                                   -------
TOTAL                              804.015
```

**El 86,8% del modelo es la parte bajo comparación.** La extracción y la cabeza
son constantes comunes y marginales. Para contrastar: en HC2025 el mecanismo era
el 85,4% del modelo, casi idéntico — pero sin control de presupuesto entre
variantes, que es toda la diferencia.

### 5.12 El espacio de búsqueda de Optuna — DECIDIDO

Decidido el 10 de septiembre de 2026.

**Espacio común, rangos idénticos en las tres variantes:**

| Hiperparámetro | Rango | Referencias que cubre |
|---|---|---|
| Learning rate | log-uniforme `[1e-5, 1e-2]` | AstroNet 2e-4 · HC2025 1e-4→1e-5 · NewWorlds 1,53e-3 |
| Dropout de la cabeza | uniforme `[0,0 – 0,25]` | AstroNet y HC2025 usan 0 · NewWorlds 0,0715 |
| Dropout del mecanismo | uniforme `[0,0 – 0,35]` | NewWorlds 0,3002, interior al rango |
| Weight decay | log-uniforme `[1e-8, 1e-3]` | AstroNet 0 · NewWorlds 5,94e-7 |
| Batch size | categórico `{16, 32, 64}` | AstroNet 256 (base) · HC2025 64 · NewWorlds 16 |

**Revisado el 14 de septiembre de 2026 para el estudio nuevo (§5.15, punto 9):**
el learning rate pasa a [1e-4, 1e-1], se agrega el optimizador como
hiperparámetro y los ensayos pasan a 30 épocas.

**Los rangos de dropout se corrigieron contra las fuentes.** Una propuesta inicial
de `[0,0 – 0,5]` no tenía respaldo: **HC2025 no usa dropout en ninguna parte** —
buscado en las 25 páginas, el único resultado habla del "efecto de regularización
del espacio de parámetros reducido", sobre su simplificación de la atención— y el
`configurations.py` de AstroNet declara `pre_logits_dropout_rate: 0.0` y
`weight_decay: 0.0`. El único de los tres que usa dropout es NewWorlds.

**Específicos por variante, declarados como tales:**

```
conv         profundidad del mecanismo   FIJA en 8/5   (campo receptivo, §5.9)
recurrence   n.º de capas                {1, 2, 3}
attention    n.º de capas                {1, 2, 3}     mismo rango que recurrence
attention    n.º de cabezales            {2, 4, 8}
```

§5.4 promete "idénticos rangos", pero no puede ser literal: hay hiperparámetros
que no existen en las tres. **Los comunes llevan rangos idénticos; los
específicos de una variante se declaran.**

`C_mec` **no se busca: se despeja** (§5.3, §5.7). Detalle para `budget.py`:
`C_mec` debe ser divisible por `n_heads` en la variante `attention`, así que hay
que redondear al múltiplo inferior y contar eso al verificar el presupuesto.

**Métrica:** AUC-ROC sobre validación, con partición agrupada por `kepid` (§6.8).

**Flujo: una arquitectura a la vez, en tandas cortas.**

```bash
python scripts/04_search.py --variante conv --ensayos 5
```

Cada invocación abre el estudio, corre N pruebas y sale. La persistencia es
nativa de Optuna:

```python
study = optuna.create_study(study_name="conv",
                            storage="sqlite:///sweeps/study.db",
                            load_if_exists=True, direction="maximize")
```

Cada prueba se guarda apenas termina, y el muestreador TPE lee todo el historial
al reinvocar, así que no reexplora. Si el proceso se cae se pierde como mucho la
prueba en vuelo. **No hace falta un CSV**: el `study.db` es la fuente de verdad, y
para mirarlo en una planilla basta
`study.trials_dataframe().to_csv(...)` cuando se quiera.

**Pruning: sí, con un podador conservador.**

```python
pruner = optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=8)
```

Se había advertido que podar podría sesgar la comparación —una variante que
converge lento sería podada sistemáticamente— pero **esa objeción desaparece al
separar los estudios por arquitectura**: el podador compara cada prueba contra
las demás del mismo estudio, de modo que la mediana es la de esa misma variante.
Solo mueren las malas configuraciones respecto de las buenas de su propia
familia.

**Duración:** 20 épocas por prueba durante la búsqueda, 50 en el experimento
final. **El tiempo por época está pendiente de medir en limpio.** La primera
tanda de `conv` registró 85–177 s por época y 3 h 59 min en total, pero **esa
cifra no es válida como medición**: el computador se estaba usando para otras
tareas mientras entrenaba. La única medición sin carga es de una sola época
aislada, 64 s, insuficiente para proyectar. Se medirá en una corrida sin otro uso
del equipo.

**Implementado en `scripts/04_search.py`** (11 de septiembre de 2026). Dos
detalles que no son obvios:

- **La semilla del muestreador es el número de pruebas previas del estudio.** TPE
  arranca con pruebas aleatorias; con una semilla fija, cada tanda nueva
  repetiría los mismos puntos aleatorios que la anterior. Verificado: dos tandas
  de 3 y 2 pruebas dan 5 combinaciones distintas.
- **La semilla de entrenamiento es la misma en todas las pruebas**
  (`busqueda.semilla` = 0, confirmada el 11 de septiembre de 2026), para que las
  diferencias entre pruebas reflejen los hiperparámetros y no la inicialización.
  La varianza entre semillas se mide en el experimento final.

**Los primeros 10 ensayos de cada estudio son aleatorios.** `TPESampler` usa por
defecto `n_startup_trials = 10` (verificado en Optuna 4.8.0): recién desde el
ensayo 11 propone puntos a partir del historial. No se fijó explícitamente en
`base.yaml`; es el valor por defecto de Optuna. Con tandas de 5, las dos primeras
tandas de cada estudio son exploración al azar.

Dos protecciones del estudio real: falla si el espacio de búsqueda del YAML
cambió respecto del registrado al crear el estudio —mezclar rangos rompería la
promesa de §5.4—, y se niega a correr pruebas recortadas (`--epocas`, `--limite`)
contra `study.db`. Verificado también que la poda corta de punta a punta: con un
umbral inalcanzable, cada prueba se detiene en la primera época.

**Primera tanda de `conv`** (11 de septiembre de 2026, 5 pruebas completas,
ninguna fallida). `C_mec` = 130 en todas, 804.015 parámetros:

| # | lr | lote | dropout cabeza | dropout mec. | weight decay | AUC val | época mejor | épocas |
|---|---|---|---|---|---|---|---|---|
| 0 | 4,43e-4 | 32 | 0,179 | 0,211 | 5,30e-6 | 0,9915 | 9 | 19 (early stopping) |
| 1 | 4,73e-3 | 64 | 0,241 | 0,134 | 9,09e-5 | 0,9900 | 20 | 20 |
| 2 | 1,63e-5 | 64 | 0,022 | 0,007 | 1,46e-4 | 0,9830 | 20 | 20 |
| **3** | **2,50e-3** | **64** | **0,115** | **0,273** | **3,90e-8** | **0,9922** | **17** | **20** |
| 4 | 3,68e-4 | 32 | 0,104 | 0,093 | 7,43e-5 | 0,9898 | 9 | 19 (early stopping) |

Lo que se observa, sin sacar conclusiones todavía:

- Las cinco quedan entre 0,983 y 0,992. Las cuatro mejores, entre 0,9898 y
  0,9922.
- Las pruebas #1 y #2 tuvieron su mejor época en la última: seguían mejorando
  cuando las cortó el límite de 20. La #2, con el lr más bajo del rango, es la
  que más claramente no alcanzó a converger.
- Las pruebas #0 y #4, con lote 32 y lr cercano a 4e-4, llegaron a su mejor
  punto en la época 9 y después sobreajustaron: la pérdida de entrenamiento
  siguió bajando y la de validación subió. El early stopping restauró la época 9.
- La #3 no muestra sobreajuste en la época que se conserva (17): pérdida de
  entrenamiento 0,107 contra 0,125 de validación. Su pérdida de validación
  oscila fuerte durante toda la corrida (0,11–0,24 desde la época 6), lo que
  apunta al lr alto, que el scheduler nunca redujo porque el AUC siguió marcando
  máximos. En las épocas 19–20 la validación sube a 0,196 y 0,237 con el
  entrenamiento en 0,092: puede ser el inicio de un sobreajuste o una oscilación
  más, como las de las épocas 9 y 13. Con el corte en 20 no se puede distinguir.
- Las diferencias entre las cuatro mejores son del orden del error estándar
  aproximado del AUC con 583 muestras de validación: ~0,004 por la fórmula de
  Hanley–McNeil. Es una estimación por fórmula, no una medición.

### 5.13 Campo receptivo medido — objetivo 4 verificado

Medido el 10 de septiembre de 2026 con `receptive.py`: gradiente sobre el modelo
real, en las características **antes del pooling**, unión sobre 64 entradas
aleatorias, modo `eval`.

**Variante `conv` — el objetivo 4 se cumple:**

```
rama global   posición central alcanza 2001 de 2001 bins   huecos 0   RF analítico 2068
rama local    posición central alcanza  201 de  201 bins   huecos 0   RF analítico  276
mecanismo aislado   global: RF medido 511 = analítico 511   local: 63 = 63   huecos 0
```

El mecanismo aislado se mide sobre una secuencia tres veces más larga que su RF,
para que el borde no recorte el alcance. Perfil por posición en la rama global:
los bordes alcanzan ~1036 bins, los cuartos ~1535 y el centro 2001, sin huecos
en ninguna. Que los bordes alcancen menos es inherente a toda convolución de
campo finito —su campo cae en parte sobre el relleno—; lo que el objetivo exige
es que exista una salida que abarque la vista entera, de modo que el mecanismo
pueda relacionar cualquier par de posiciones.

**La métrica detecta gridding.** Prueba negativa: una pila con dilataciones
2·4·8, sin la 1, da **14 huecos** —solo alcanza desplazamientos pares—; la pila
1·2·4·8 da 0 huecos y alcance 31.

**Semillas.** Se había supuesto que `MaxPool1d(2)` dejaría a cada muestra con ~1/4
de los bins con gradiente. Es falso: **una sola semilla ya alcanza los 2001**,
porque las dos convoluciones previas a cada pool reparten cada bin sobre ~9
posiciones y alguna siempre gana el máximo. Las 64 semillas quedan como margen.

**`attention` cubre la vista** en todas las configuraciones medidas: 1 a 3 capas,
4 y 8 cabezales.

**`recurrence` no cubre en float32, y la causa es numérica.** La rama global
alcanza 1829 de 2001 bins en float32 y **2001 de 2001 en float64**. Con pesos
iniciales, el gradiente del BiLSTM decae ×0,65 por paso: a 25 pasos vale 1,7·10⁻⁷
del máximo, a 200 pasos 1,6·10⁻³⁸, y a ~230 pasos se hace cero exacto en float32.
El campo receptivo estructural es total; el que falla es la aritmética. Con 2 y 3
capas alcanza 1835 y 1932. Por eso **el objetivo 4 se exige solo a `conv`**, que
es de la que habla, y las otras dos se reportan sin exigir.

**Campo receptivo efectivo de las tres**, rama global, pesos iniciales, float64,
|gradiente| relativo al de la posición central:

| Variante | a 50 bins | a 200 | a 800 | Bins ≥ 1% | Bins ≥ 10⁻³ |
|---|---:|---:|---:|---:|---:|
| `conv` | 7,9·10⁻² | 3,7·10⁻² | 1,5·10⁻² | **1409** | 1916 |
| `attention` | 2,7·10⁻³ | 1,8·10⁻³ | 2,1·10⁻³ | 28 | **1940** |
| `recurrence` | 1,3·10⁻³ | 8,1·10⁻¹¹ | 1,7·10⁻³⁹ | 64 | **103** |

Tres perfiles distintos: `conv` decae suave —a 800 bins todavía pesa un 1,5% del
centro—; `attention` es **plana**, cada posición fuera del campo de la extracción
pesa ~0,17%, que es lo esperable con una softmax uniforme al inicio; y
`recurrence` decae exponencialmente, con solo 103 bins por encima de 10⁻³.

**Salvedad importante: esto describe el punto de partida, no el comportamiento
entrenado.** Es el sesgo inductivo de cada mecanismo al inicializarse. El
entrenamiento puede enfocar la atención y enseñarle al LSTM a conservar memoria
larga: Hernàndez-Carnerero entrenaron LSTM sobre 1983 pasos y llegaron a AUC
0,985. No es un resultado sobre el rendimiento final.

**Relación con §5.5.** La distancia entre un eclipse primario y el secundario es
de ~1000 bins, o 250 pasos del LSTM con `L = 500`. Al inicio, el gradiente de la
variante `recurrence` entre ambos es del orden de 10⁻⁴⁹. Con la alternativa
descartada de `L = 62` serían 31 pasos, ≈0,65³¹ ≈ 1,6·10⁻⁶: débil pero no
despreciable. Queda documentado como consecuencia medida del punto de inserción
elegido, no como reapertura de esa decisión.

**Pendiente de decidir: la inicialización del sesgo de la puerta de olvido.**
PyTorch inicializa todos los sesgos del LSTM al azar; una práctica conocida es
fijar el de la puerta de olvido en 1 (Jozefowicz et al. 2015), para que el
estado arranque conservando memoria. Reduciría el decaimiento inicial, pero a 250
pasos no lo eliminaría: incluso con un factor de 0,8 por paso quedaría en ~10⁻²⁴.
La alternativa es no tocarlo y dejar que el entrenamiento lo resuelva, como hizo
HC2025.

### 5.14 El protocolo de entrenamiento — implementado

`src/tesisnnexo/train.py`: **una corrida = una configuración + una semilla**. Es
el único camino de entrenamiento; las tres variantes, la búsqueda y el
experimento final pasan por `entrenar()`. La configuración es `base.yaml`
fusionado con `<variante>.yaml`, y verificado: **las tres difieren únicamente en
el bloque `mecanismo` y en su espacio de búsqueda propio**.

**Implementado según lo decidido:**

- `C_mec` se despeja con `budget.py` sobre exactamente el modelo que se entrena:
  la traducción de configuración a modelo vive en un solo lugar,
  `build.argumentos()`, que usan tanto el presupuesto como la construcción.
- La semilla se vuelve a fijar justo antes de construir el modelo, porque
  `budget.py` instancia modelos al despejar y consume el generador global. Sin
  eso, la inicialización dependería de cuántos candidatos probó la búsqueda.
- `pos_weight` se calcula sobre el fold de entrenamiento real y va solo en la
  pérdida de entrenamiento (§6.8). En el fold real vale 1,130.
- El conjunto de prueba no se toca durante la búsqueda; solo lo evalúa una
  corrida final.
- **Reproducibilidad bit a bit verificada**: misma semilla, historias de pérdida
  y AUC idénticas; otra semilla, distintas.

**Valores de protocolo — CONFIRMADOS el 11 de septiembre de 2026.** El código no
fija ninguno: todos se leen de `base.yaml`. Están tomados de NewWorlds, que es la
configuración que ya funcionó:

| Valor | Propuesto | De dónde sale |
|---|---|---|
| Optimizador | Adam | AstroNet, HC2025 y NewWorlds |
| Partición | `StratifiedGroupKFold` de 10: fold 0 prueba, fold 1 validación | 80/10/10 de HC2025, con el que se hizo §6.8 |
| Selección del modelo | la época de mayor AUC en validación | NewWorlds |
| Scheduler | `ReduceLROnPlateau`, paciencia 5, factor 0,5 | NewWorlds |
| Clipping de gradiente | norma 1,0 | NewWorlds |
| Early stopping | paciencia 10 sobre AUC de validación | NewWorlds |
| Semillas | 5 por variante, 15 corridas finales | estructura del repositorio |

**Revisado el 14 de septiembre de 2026 (§5.15).** El optimizador pasa a elegirlo
Optuna entre Adam, AdamW y SGD; la partición pasa a 10 rondas de 70/20/10; la
época conservada, el early stopping y el scheduler se rigen por F1 de
validación; las semillas son 5 por ronda, 150 corridas finales. Scheduler,
clipping y paciencias no cambian.

**Verificación a escala completa.** Una prueba de humo sobre 400 muestras dio
precisión, recall y F1 en cero, con la pérdida de validación subiendo. Para
descartar un bug se entrenó `conv` dos épocas sobre las 4.653 muestras de
entrenamiento:

```
época 1   pérdida 0,315   val 0,212   AUC val 0,9776   precisión 0,944   recall 0,861   F1 0,901
época 2   pérdida 0,235   val 0,312   AUC val 0,9545
```

Los ceros eran un artefacto de entrenar con 400 muestras: el pipeline aprende.
**No es un resultado**: es validación, una semilla, una época y el learning rate
sin tunear. La caída en la segunda época, con la pérdida de validación subiendo,
sugiere que 1e-3 es alto, que es justo lo que va a ajustar Optuna.

Detalles medidos: una época aislada de `conv` a escala completa tardó **64 s**.
Los tiempos de la primera tanda de búsqueda no valen como medición porque el
equipo se estaba usando en paralelo (§5.12); queda pendiente medirlo en limpio.
Leer las 5.819 curvas tarda ~42 s con la caché del disco fría y unos segundos con la
caché caliente, una vez por proceso.

### 5.15 Métrica principal y validación cruzada — DECIDIDO E IMPLEMENTADO

Decidido por el usuario el 14 de septiembre de 2026.

**La métrica principal pasa a ser F1.** Lo que interesa medir es que el modelo
descubra todos los planetas (recall) y que todo lo que señala como planeta lo sea
(precisión); F1 es la media armónica de las dos. Las otras métricas del objetivo 5
(AUC-ROC, precisión, recall) se siguen reportando.

Hasta el 14 de septiembre el AUC de validación gobernaba cuatro cosas en
`train.py` y `04_search.py`: el objetivo de Optuna, la época que se conserva, el
early stopping y el scheduler (`ReduceLROnPlateau` en modo `max`). Ahora las
gobierna F1.

**El experimento final usa validación cruzada sobre los 10 folds** (opción d de
§6.9). En cada ronda un fold es prueba, dos son validación y los siete restantes
entrenamiento; cada muestra es prueba exactamente una vez, las tres variantes
rinden el mismo examen en cada ronda y la comparación puede hacerse ronda por
ronda. Estimación del efecto: el error estándar del AUC baja de ~0,004 a ~0,0013.

**Detalles decididos el 14 de septiembre de 2026:**

1. **F1 gobierna las cuatro funciones**: objetivo de Optuna, época conservada,
   early stopping y scheduler. Se había aconsejado dejar el AUC o la pérdida en las
   tres últimas, porque F1 con umbral 0,5 se mueve a saltos (~0,0017 por error con
   583 muestras); el usuario prefirió F1 en todas.
2. **Estudio de Optuna nuevo.** El estudio `conv`, que optimizó AUC, se conserva
   como registro.
3. **5 semillas por ronda.** La regla de no recortar semillas se mantiene.
4. **El cruce entre la búsqueda y la validación cruzada se declara** como sesgo
   menor, sin anidar: afecta a las tres variantes por igual.
5. **Partición 70/20/10** (entrenamiento, validación, prueba), en lugar de
   80/10/10. Primero se planteó 70/10/20; el usuario la cambió a 70/20/10 para que
   Optuna mida sobre una validación más grande (~1.160 muestras en lugar de ~580),
   ya que la búsqueda solo usa entrenamiento y validación.

6. **Rotación de 10 rondas**, confirmada: en la ronda r (de 1 a 10), prueba
   F(r−1), validación los dos folds siguientes y entrenamiento los siete
   restantes, contando los folds en círculo. 10 rondas × 5 semillas × 3
   variantes = 150 corridas finales. Verificado: ninguna ronda comparte estrellas
   entre papeles, y `pos_weight` queda entre 1,128 y 1,130.
7. **La búsqueda de Optuna usa el reparto de la ronda 1**: entrenamiento F3–F9
   (4.072), validación F1 + F2 (1.164), prueba F0 sin tocar.
8. **60 ensayos de Optuna por variante**, idéntico en las tres (§5.4): 30 al azar
   y 30 guiados. Primero se había decidido 50; el usuario confirmó 60.
9. **Espacio de búsqueda revisado** para el estudio nuevo:
   - learning rate log-uniforme **[1e-4, 1e-1]** (antes [1e-5, 1e-2]). El
     mínimo sube porque en la tanda 1 un lr de 1,6e-5 no alcanzó a converger;
     el máximo sube a 0,1 por decisión del usuario;
   - **el optimizador pasa a ser un hiperparámetro**: **Adam, AdamW y SGD**
     (SGD con momentum 0,9 y Nesterov, fijos). Cada mecanismo tiene disponible el
     optimizador estándar de su familia: Adam para la recurrencia y las
     referencias, AdamW para la atención, SGD para las convoluciones;
   - **weight decay con rango propio para AdamW: log-uniforme [1e-5, 1e-1]**,
     que incluye el 0,01 por defecto de PyTorch. Con el rango común [1e-8, 1e-3]
     el decay desacoplado de AdamW casi no actúa y lo volvería equivalente a
     Adam. Adam y SGD conservan [1e-8, 1e-3], donde el decay actúa como L2;
   - **muestreador TPE multivariado** (`multivariate=True`), para que aprenda las
     combinaciones: el learning rate útil depende del optimizador (Adam y AdamW
     rinden entre 1e-4 y 1e-2, SGD entre 1e-2 y 1e-1);
   - **30 épocas por ensayo** (antes 20): dos de los cinco ensayos de la tanda 1
     seguían mejorando en la época 20. El experimento final sigue en 50.

   - **30 ensayos al azar antes de que el muestreador se guíe** (Optuna trae 10
     por defecto; hyperopt, la implementación original de TPE, 20). En Optuna
     4.8.0 el grupo «bueno» del que aprende TPE es el 10% mejor: con 10 ensayos
     sería uno solo.

**Terminología, fijada el 14 de septiembre de 2026.** Cada intento de Optuna se
llama **ensayo** (el *trial* de Optuna); «prueba» queda reservado para el conjunto
de prueba. Una **tanda** es un grupo de ensayos lanzados juntos; un **estudio**, todos
los ensayos de una variante; una **corrida**, un entrenamiento completo; una
**ronda**, un reparto de los folds en la validación cruzada. Las secciones escritas
antes de esta fecha dicen «prueba» donde hoy se diría «ensayo».

**Implementado y verificado el 14 de septiembre de 2026.**

- `configs/base.yaml`: partición en 10 rondas de 70/20/10, métrica F1,
  optimizadores con los parámetros de SGD fijos, 30 épocas por ensayo, estudio
  `{variante}_f1`, 60 ensayos con 30 al azar, TPE multivariado y el espacio con el
  weight decay condicional.
- `train.py`: `folds()` materializa el fold de cada muestra en
  `data/raw/particion.csv` (columna `fold`); `reparto()` y `particion()` arman
  cada ronda; `entrenar()` recibe la ronda, construye Adam, AdamW o SGD, y usa F1
  de validación para la época conservada, el early stopping, el scheduler y lo
  que reporta al ensayo. Guarda F1 y AUC por época en la historia.
- `04_search.py`: estudio nuevo por variante, objetivo F1, espacio condicional,
  TPE multivariado con `group=True`, tope de ensayos por variante y verificación
  del protocolo registrado (espacio, métrica, ronda, épocas, fase aleatoria,
  muestreador, podador, semilla). La opción `--trials` pasó a `--ensayos`.
- `runs/index.csv`: columna `ronda`, y F1 primero entre las métricas. Las corridas
  finales se guardan en `runs/<variante>/<fecha>_<etiqueta>/rondaNN/seed<n>/`.

Verificado con un script de prueba, sin tocar el estudio real: la migración de
`particion.csv` reproduce exactamente la partición anterior (fold 0 = prueba,
fold 1 = validación); las 10 rondas no comparten estrellas y cada muestra es
prueba exactamente una vez; el espacio condicional propone el weight decay
correcto para cada optimizador; los tres optimizadores entrenan; la época
conservada es la de mejor F1 y el modelo restaurado reproduce ese F1; el
entrenamiento con AdamW es reproducible bit a bit; el muestreador multivariado
maneja el espacio condicional; el script se niega a correr ensayos recortados
contra el estudio real, registra el protocolo y detecta si cambia; y el estudio
`conv` de `sweeps/study.db` quedó intacto con sus 5 ensayos.

**Historia por época y registros** (15 de septiembre de 2026). Hasta la tanda 10
del estudio `conv_f1`, el estudio solo guardaba el F1 de validación por época; las
pérdidas, el AUC y el learning rate por época vivían únicamente en los registros de
texto de cada tanda, en una carpeta temporal de la sesión. Esos registros se copiaron
a `sweeps/registros/`, que se versiona (decidido el 15-sep-2026), y desde la tanda 11
`train.py` guarda la historia completa de cada época en el propio ensayo
(`user_attrs["historia"]`), también en los podados y los interrumpidos. El cambio no
toca el entrenamiento ni lo que se mide.

**Observación de la prueba.** Con 300 muestras, las primeras épocas dan F1 = 0
mientras el AUC ya está en 0,67: el modelo aún no cruza el umbral 0,5 con ninguna
muestra. A escala completa no ocurre (la primera época de §5.14 dio F1 0,901), pero
ilustra el riesgo de regir el early stopping, el scheduler y la poda por F1: una
configuración que arranca lento puede quedar varias épocas en F1 plano aunque
esté aprendiendo.

**Primera tanda del estudio `conv_f1`** (14 de septiembre de 2026, 194,8 min, 5
ensayos completos, ninguno fallido, sin poda porque el podador necesita 5 ensayos
completos). Ronda 1: validación de 1.164 muestras (547 positivos, 617 negativos).
Métricas de la época conservada, con umbral 0,5:

| # | Optimizador | lr | Lote | F1 | Precisión | Recall | AUC | VP | FN | FP | VN | Época |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **0** | **Adam** | **4,43e-3** | **64** | **0,9657** | 0,9537 | **0,9781** | **0,9911** | 535 | 12 | 26 | 591 | 27 de 30 |
| 1 | SGD | 2,4e-2 | 32 | 0,9594 | 0,9466 | 0,9726 | 0,9890 | 532 | 15 | 30 | 587 | 20 de 30 |
| 2 | Adam | 8,6e-2 | 32 | 0,6394 | 0,4699 | 1,0000 | 0,5000 | 547 | 0 | 617 | 0 | 3 de 13 |
| 3 | Adam | 6,22e-4 | 64 | 0,9586 | **0,9648** | 0,9525 | 0,9878 | 521 | 26 | 19 | 598 | 18 de 28 |
| 4 | AdamW | 1,20e-3 | 64 | 0,9617 | 0,9599 | 0,9634 | 0,9909 | 527 | 20 | 22 | 595 | 27 de 30 |

Resto de hiperparámetros: #0 dropouts 0,106 / 0,226, weight decay 8,26e-7; #1
0,018 / 0,030, 2,24e-4; #2 0,030 / 0,224, 1,18e-6; #3 0,005 / 0,216, 2,57e-5; #4
0,167 / 0,235, weight decay de AdamW 2,85e-4.

Lo que se observa, sin sacar conclusiones todavía:

- **El ensayo #2 divergió**: Adam con lr 0,086 colapsó a clasificar todo como
  planeta (AUC exactamente 0,5). Su F1, 0,639, es **el piso de este conjunto**: el
  F1 de decir «planeta» a todo, con precisión igual a la proporción de positivos
  (0,47) y recall 1. El early stopping lo cortó en la época 13.
- Los cuatro que aprendieron quedan entre 0,959 y 0,966, muy juntos. Con 1.164
  muestras de validación, cada error mueve el F1 en ~0,0009: la diferencia entre
  el #0 y el #4 son unos 4 errores.
- Los tres optimizadores funcionan. SGD rindió con lr 0,024, en la zona alta del
  rango, como se esperaba.
- El #0 y el #4 tuvieron su mejor época en la 27 de 30: el tope de 30 épocas
  todavía puede estar cortando mejoras.
- El F1 de validación salta fuerte entre épocas (en el #4, de 0,957 a 0,917 de una
  época a la siguiente, con el AUC estable en ~0,988).
- Tiempos por época: 78 a 95 s. Pendiente saber si el equipo se usó en paralelo
  antes de tomarlos como la medición en limpio de §5.12.

**Estudio `conv_f1` completo: 60 ensayos** (del 14 de septiembre a las 20:41 al 15
a las 18:13; 20,6 h de cómputo en 13 tandas). 19 completos y 41 podados. Un reinicio
del equipo a las 08:31 del 15 cortó el ensayo #34 en la época 4: quedó en el estudio
como «en curso», no cuenta para el total y no afecta al muestreador. Registros de
todas las tandas en `sweeps/registros/`.

Los 10 mejores, métricas de validación en la época conservada (umbral 0,5):

| # | Opt. | lr | Lote | Dropout cab. / mec. | F1 | Precisión | Recall | AUC | Época |
|---|---|---|---|---|---:|---:|---:|---:|---|
| **0** | Adam | 4,43e-3 | 64 | 0,106 / 0,226 | **0,9657** | 0,954 | **0,978** | 0,9911 | 27 de 30 |
| 16 | SGD | 5,66e-2 | 16 | 0,202 / 0,074 | 0,9655 | 0,959 | 0,973 | 0,9888 | 24 de 30 |
| 38 | SGD | 1,98e-2 | 16 | 0,171 / 0,008 | 0,9655 | 0,960 | 0,971 | 0,9894 | 19 de 29 |
| 36 | SGD | 5,31e-2 | 16 | 0,172 / 0,030 | 0,9647 | **0,981** | 0,949 | 0,9908 | 10 de 20 |
| 47 | Adam | 1,95e-3 | 16 | 0,150 / 0,121 | 0,9644 | 0,964 | 0,965 | 0,9908 | 18 de 28 |
| 43 | SGD | 1,83e-2 | 16 | 0,168 / 0,046 | 0,9630 | 0,950 | 0,976 | 0,9896 | 25 de 30 |
| 37 | SGD | 4,15e-2 | 16 | 0,173 / 0,018 | 0,9629 | 0,953 | 0,973 | **0,9927** | 10 de 20 |
| 46 | SGD | 2,73e-2 | 16 | 0,196 / 0,130 | 0,9626 | 0,960 | 0,965 | 0,9922 | 14 de 24 |
| 54 | Adam | 1,49e-3 | 16 | 0,135 / 0,154 | 0,9619 | 0,979 | 0,945 | 0,9920 | 14 de 24 |
| 4 | AdamW | 1,20e-3 | 64 | 0,167 / 0,235 | 0,9617 | 0,960 | 0,963 | 0,9909 | 27 de 30 |

Por optimizador (ensayos completos o podados):

| Optimizador | Ensayos | Completos | Divergieron | Mejor F1 | Mediana de los completos |
|---|---:|---:|---:|---:|---:|
| SGD | 28 | 11 | 0 | 0,9655 | 0,9626 |
| Adam | 22 | 6 | 4 | 0,9657 | 0,9615 |
| AdamW | 10 | 1 | 5 | 0,9617 | 0,9617 |

Lo que se observa, sin sacar conclusiones todavía:

- **Meseta.** Los mejores cuatro quedan entre 0,9644 y 0,9657, y los diez mejores
  entre 0,9617 y 0,9657. Con 1.164 muestras de validación cada error mueve el F1 en
  ~0,0009: entre el #0 y el #38 hay menos de un error de diferencia. El ganador no
  se distingue de sus seguidores más allá del ruido.
- **El mejor salió de la fase al azar** (#0, tanda 1). La fase guiada (#30 a #60)
  concentró los ensayos en SGD con lr entre 0,02 y 0,06 y lote 16, y en Adam con lr
  bajo; su mejor fue 0,9655 (#38), sin superar al #0.
- **Divergencia.** Los 9 ensayos que divergieron (4 Adam, 5 AdamW) tenían lr de 0,024
  o más; SGD no divergió nunca. Todos marcaron el piso de F1, 0,639.
- **Dos perfiles con el mismo F1**: el #0 encuentra más planetas (recall 0,978) y el
  #36 y el #54 son más precisos (0,981 y 0,979) a costa del recall.
- **Podador.** Cortó 41 de 60, casi siempre en las épocas 9 o 10. Compara contra la
  mediana de los ensayos completos en la misma época, y los completos son los
  mejores, así que la referencia es exigente. **Cómo poda exactamente**, verificado
  en el código de Optuna 4.8.0: compara el **mejor F1 que lleva el ensayo** contra la
  **mediana del F1 que los ensayos completos tuvieron en esa misma época**. El ensayo
  no se corta por una caída suya de una época; lo que sí es ruidoso es la referencia,
  que es el valor de una sola época de cada completo. Simulado sobre los 60 ensayos,
  la regla reproduce los 41 cortes reales.
- **Tiempo por época** registrado en la historia de las tandas 11 a 13: mediana 78 s.

### 5.16 Optimizador fijo por variante y rangos por optimizador — DECIDIDO

Decidido el 16 de septiembre de 2026, a partir de lo medido en el estudio
`conv_f1` (§5.15). El disparador fue el sobreajuste visible en casi todos los
ensayos y la sospecha de que la búsqueda gastaba ensayos en combinaciones malas.

**Lo medido sobre los 60 ensayos de `conv_f1`:**

- **La L2 ya estaba en la búsqueda y Optuna la rechazó.** El `weight_decay`
  elegido por los 19 completos tiene mediana 9,6·10⁻⁸ y correlaciona **−0,25** con
  el F1; los 3 completos con más de 10⁻⁵ tienen F1 mediano 0,9594 contra 0,9626 de
  los 15 con menos. En ese rango, más L2 no ayuda.
- **El sobreajuste es real pero tardío.** En los completos la pérdida de
  validación termina 1,84 veces sobre su mínimo (mediana) y en la época conservada
  ya vale 2,13 veces la de entrenamiento. No contamina la métrica: el early
  stopping conserva la época de mejor F1.
- **El dropout de la cabeza sí tiene señal:** correlaciona **+0,50** con el F1
  entre los completos, y los mejores lo eligieron entre 0,11 y 0,20, pegados al
  tope del rango (0,25).
- **Los ensayos perdidos fueron 9, 2,0 h de 20,6 (10%).** Todos eran Adam o AdamW
  con lr ≥ 0,02, y **los 9 ensayos de Adam o AdamW con lr ≥ 0,02 divergieron**. SGD
  no divergió nunca.
- **Seleccionar la época por pérdida en vez de por F1 sería peor:** −0,0040 de F1
  en promedio (peor caso −0,0121) y +0,0002 de AUC, es decir nada. Entre ensayos,
  Spearman F1 contra pérdida es +0,22. Cada criterio elige otro ganador: F1 → #0,
  AUC → #37, pérdida mínima → #36, brecha más chica → #15 (F1 0,9529). **La métrica
  de selección sigue siendo F1** (§5.15).

**Lo decidido:**

1. **Optimizador fijo por variante:** `conv` con SGD, `recurrence` con Adam,
   `attention` con AdamW. Cada variante usa el optimizador estándar de su familia,
   y en `conv` es además el más estable de lo medido.
2. **Rango de learning rate según el optimizador:** SGD [10⁻³, 10⁻¹]; Adam y AdamW
   [10⁻⁴, 10⁻²]. Elimina la zona donde Adam y AdamW divergen.
3. **Weight decay:** L2 en [10⁻⁸, 10⁻³] para `conv` y `recurrence`; desacoplado en
   [10⁻⁵, 10⁻¹] para `attention`, que usa AdamW.
4. **Dropout de la cabeza [0; 0,4]**, antes [0; 0,25], idéntico en las tres. El
   dropout del mecanismo y el tamaño de lote no cambian.
5. **Estudios nuevos `{variante}_f1_v2`.** Los estudios `conv` (AUC) y `conv_f1` se
   conservan como registro, con sus registros de texto en `sweeps/registros/`.

**Consecuencia sobre §5.4.** Los rangos comunes —los dos dropouts y el tamaño de
lote— siguen siendo idénticos en las tres variantes, y el esfuerzo de ajuste
también: 60 ensayos cada una. El learning rate y el weight decay ya no comparten
rango, porque su escala depende del optimizador de cada variante; queda declarado
como parte del diseño. La alternativa —un único rango de lr para las tres— obliga a
Adam y AdamW a competir en la zona donde divergen, que es justo lo que se midió.

**Consecuencia práctica:** la búsqueda de `conv` se rehace con este protocolo, 60
ensayos y unas 20 h, antes de comparar variantes. El estudio `conv_f1` queda como
referencia del protocolo anterior.

**No se cambió** el podador ni se agregó aumento de datos; ambos siguen abiertos en
§8.

### 5.17 El podador: mediana con paciencia — DECIDIDO

Decidido el 16 de septiembre de 2026, después de medir cómo podó el estudio
`conv_f1`: cortó 41 de 60 ensayos.

**Cómo poda `MedianPruner`, verificado en el código de Optuna 4.8.0.** En cada
época compara **el mejor F1 que lleva el ensayo** contra **la mediana del F1 que
los ensayos completos tuvieron en esa misma época**, y corta si el ensayo queda
por debajo. No corta por una caída propia de una época; lo ruidoso es la
referencia, que es el valor de una sola época de cada completo. Además, la
referencia sube con el tiempo, porque los completos son los sobrevivientes.

**Simulación sobre los 41 ensayos podados.** La regla reproduce los 41 cortes
reales, así que la simulación es fiable. Las horas extra son un tope: suponen que
todos los sobrevivientes corren las 30 épocas.

| Política | Seguiría podando | Sobrevivirían | Costo extra |
|---|---:|---:|---:|
| Mediana, warmup 8 (la usada) | 41 | 0 | — |
| **Mediana + paciencia 3** | **16** | **25** | **hasta +12,7 h** |
| Percentil 25, warmup 8 | 16 | 25 | hasta +12,5 h |
| Mediana + paciencia 5 | 5 | 36 | hasta +17,9 h |
| Mediana, warmup 15 | 4 | 37 | hasta +18,8 h |

**Qué se perdió con la política anterior.** De los 41 podados, 12 llevaban 0,945 o
más al ser cortados, y tres de ellos todavía mejoraban: el #18 (AdamW, 0,9570 en
la época 17), el #51 (Adam, 0,9525) y el #35 (SGD, 0,9484). El mejor del estudio
fue 0,9657, así que el podado más alto quedó unos 10 errores por debajo; no hay
evidencia de que se haya perdido un ganador, pero tampoco puede descartarse.

**Lo decidido: mediana envuelta en `PatientPruner` con paciencia 3, y 10 ensayos
completos de arranque.** El podador de mediana solo actúa si, además, el ensayo lleva
3 épocas sin mejorar su propio F1. Y no actúa hasta tener **10 ensayos completos** de
referencia, en vez de los 5 de antes: la mediana se calcula sobre el doble de curvas
y deja de depender de que los primeros ensayos sean representativos. En `conv_f1`,
entre los 5 primeros completos estaba el #2, que había divergido con F1 0,639, y
hundía la referencia. Cuesta unas +1,8 h por variante, porque unos 5 ensayos más
corren completos antes de que el podador entre.
Verificado con ensayos sintéticos:

| Ensayo sintético | Mediana sola | Mediana + paciencia 3 |
|---|---:|---:|
| Bajo la mediana pero mejorando | cortado en la época 9 | corre las 20 |
| Bajo la mediana y estancado | cortado en la época 9 | cortado en la 13 |
| Sobre la mediana | corre las 20 | corre las 20 |

**Por qué ahora.** Con el optimizador fijo por variante (§5.16) desaparecen los
ensayos que divergían, de modo que la mediana de referencia sube y el podador se
vuelve más estricto, no menos. El ajuste entra antes de la primera búsqueda con el
protocolo nuevo, así que las tres variantes corren con el mismo podador.

**Alternativa descartada:** bajar el umbral al percentil 25. Ahorra lo mismo, pero
sigue cortando ensayos que están mejorando, que es justo lo que se quería evitar.

### 5.18 Resultado de las tres búsquedas — COMPLETO

Las tres búsquedas con el protocolo de 5.16 y 5.17 corrieron encadenadas entre el
16 y el 21 de septiembre de 2026, 60 ensayos cada una, sin intervención. Los
estudios son `conv_f1_v2`, `attention_f1_v2` y `recurrence_f1_v2` en
`sweeps/study.db`; los registros de texto están en `sweeps/registros/`.

**Configuración ganadora de cada variante.** Es la que entra al experimento final.

| | conv | attention | recurrence |
|---|---:|---:|---:|
| Ensayo | #31 | #54 | #53 |
| Optimizador (fijo, 5.16) | SGD | AdamW | Adam |
| learning rate | 0,033074 | 0,000330 | 0,001345 |
| weight decay | 2,94e-7 | 1,15e-4 | 1,00e-6 |
| Tamaño de lote | 16 | 16 | 64 |
| Dropout de la cabeza | 0,0033 | 0,0456 | 0,0555 |
| Dropout del mecanismo | 0,0573 | 0,2329 | 0,0025 |
| Capas del mecanismo | — (8 bloques fijos) | 2 | 1 |
| Cabezales | — | 2 | — |
| C_mec | 130 | 200 | 141 |
| Parámetros totales | 804.015 | 802.705 | 801.435 |

**Métricas del ensayo ganador**, sobre la validación de la ronda 1 (1.164 muestras),
en la época conservada:

| | conv | attention | recurrence |
|---|---:|---:|---:|
| **F1** | **0,9688** | **0,9586** | **0,9687** |
| Precisión | 0,9741 | 0,9434 | 0,9759 |
| Recall | 0,9634 | 0,9744 | 0,9616 |
| AUC-ROC | 0,9916 | 0,9887 | 0,9905 |
| Exactitud | 0,9708 | 0,9605 | 0,9708 |
| Época conservada | 25 | 20 | 20 |

**Costo de cada búsqueda.**

| | conv | attention | recurrence |
|---|---:|---:|---:|
| Completos / podados | 45 / 15 | 44 / 16 | 42 / 18 |
| Segundos por época | 92 | 188 | 40 |
| Minutos por ensayo | 37 | 61 | 16 |
| Horas del estudio | 37,0 | 61,3 | 16,1 |
| Ventana | 16-09 05:50 a 17-09 18:53 | 17-09 18:53 a 20-09 08:14 | 20-09 08:14 a 21-09 00:24 |

Total: **114,4 h** de cómputo. El podador dejó pasar entre el 70% y el 75% de los
ensayos en las tres, frente al 32% que dejaba pasar `conv_f1` con la política
anterior: el ajuste de 5.17 hizo lo que se esperaba.

**Aporte de la fase guiada.** En las tres variantes el mejor ensayo apareció entre
los 30 guiados, no entre los 30 al azar:

| | mejor al azar | mejor guiado | diferencia |
|---|---:|---:|---:|
| conv | 0,9641 | 0,9688 | +0,0047 |
| attention | 0,9577 | 0,9586 | +0,0009 |
| recurrence | 0,9653 | 0,9687 | +0,0034 |

**Dispersión del top 5.** El rango entre el primero y el quinto mejor ensayo es de
0,0044 en conv, 0,0035 en attention y 0,0046 en recurrence. Sobre 1.164 muestras
de validación, esas diferencias equivalen a unos pocos aciertos, de modo que dentro
de cada variante la elección del ganador no está firmemente separada de sus
seguidores. Esto no afecta la comparación entre variantes, que se decide en el
experimento final con 10 rondas y 5 semillas.

**Estado.** Los tres estudios quedan cerrados así. Queda pendiente revisar más
adelante si se puede mejorar el rendimiento de las tres, por decisión del 22 de
septiembre de 2026.

## 6. Los datos

### 6.1 Qué son DV y DVT

**DV** (*Data Validation*) es el módulo del pipeline de Kepler que analiza en
detalle cada TCE detectado por TPS: le ajusta un modelo de tránsito, corre los
diagnósticos y busca planetas adicionales en la misma estrella. Produce varios
productos: informes PDF, XML con los parámetros, y **DVT** (*DV Time Series*), el
único con los datos numéricos.

**Estructura de un archivo DVT** (uno por estrella):

```
kplr001293031_dvt.fits
├── PRIMARY          metadatos de la estrella (Teff, logg, radio, magnitud)
├── TCE_1            una extensión por cada señal detectada
├── TCE_2
├── TCE_3
└── Statistics
```

Cada extensión TCE tiene **71.427 filas**, una por medición de Kepler durante los
cuatro años, a cadencia de 29,4 minutos. Su cabecera trae `TPERIOD`, `TEPOCH`,
`TDUR`, `TDEPTH`, `TSNR`, `PRADIUS`.

**Columnas:**

| Columna | Contenido |
|---|---|
| `TIME` | Momento de cada medición, en días |
| **`PHASE`** | **Fase respecto del centro del tránsito, en días** |
| `LC_INIT` | Flujo unido por trimestres, sin blanquear |
| `LC_WHITE` | Flujo blanqueado por el filtro de TPS |
| **`LC_DETREND`** | **Flujo con detrending por mediana** — el que se usa |
| `MODEL_INIT` | El modelo de tránsito ajustado por NASA |
| `CADENCENO`, `TIMECORR`, `LC_INIT_ERR` | Índices y correcciones |

De las 71.427 filas, unas 64.453 tienen flujo válido (~10% son huecos: modos
seguros, ventanas de transmisión, impactos de rayos cósmicos).

### 6.2 Por qué NO se usa MODEL_INIT

Medido sobre KIC 1293031, TCE_1:

| | `LC_DETREND` | `MODEL_INIT` |
|---|---|---|
| Valores distintos | 64.423 | 2.506 |
| Dispersión fuera del tránsito | 198 ppm | **0 ppm** |

`MODEL_INIT` es una función matemática, no una medición: dispersión exactamente
cero. Y DV le ajusta un modelo a **todo** TCE, sea planeta o no, de modo que se ve
igual de limpio en ambas clases. Entrenar con esa columna sería darle a la red la
conclusión de NASA en lugar del dato.

### 6.3 Por qué el plegado es indispensable

Medido en la misma estrella:

```
ruido por punto : 198 ppm
tránsito        :   8 ppm
```

**Un tránsito individual está 25 veces por debajo del ruido.** Hay 1.393 puntos
dentro de tránsito repartidos entre las órbitas; al plegarlos, el ruido baja por
√1393 ≈ 37 y la señal emerge.

### 6.4 Criterios de selección del catálogo

**Positivos:** KOIs con disposición CONFIRMED.

**Negativos:** KOIs FALSE POSITIVE cuya causa sea **discriminable desde la curva**
— bandera `koi_fpflag_nt` (no parece tránsito) o `koi_fpflag_ss` (eclipse
estelar).

Se excluyen los que solo tienen `koi_fpflag_co` (centroide) o `koi_fpflag_ec`
(efeméride): son **tránsitos reales de estrellas vecinas**, indistinguibles de un
planeta en el flujo plegado. Discriminarlos exige centroides o imágenes
diferencia, que este trabajo no utiliza. Incluirlos pondría un techo al
rendimiento de las tres variantes por igual, comprimiendo las diferencias que el
experimento busca medir.

**Vínculo KOI ↔ señal:** `koi_tce_plnt_num` indica la extensión `TCE_<n>` del
archivo DVT. Los KOIs sin ese valor no son cruzables y quedan fuera.

### 6.5 Números del catálogo (consultados al NEA)

```
KOIs totales en cumulative        9.564
  CONFIRMED                       2.748   (1.975 estrellas)
  FALSE POSITIVE                  4.839   (4.713 estrellas)
  CANDIDATE                       1.977   (no se usan)

Falsos positivos por causa (banderas no excluyentes):
  eclipse estelar (ss)            2.210   45,7%
  desplazamiento de centroide (co) 1.889   39,0%
  no parece tránsito (nt)         1.526   31,5%
  contaminación por efeméride (ec) 1.148   23,7%

  DISCRIMINABLES desde la curva   3.720   76,9%
  NO discriminables               1.119   23,1%
```

**Catálogo tras exigir `koi_tce_plnt_num`** — `data/raw/catalogo.csv`:

```
positivos   2.737   (se pierden 11)
negativos   3.543   (se pierden 177)
TOTAL       6.280 KOIs sobre 5.426 estrellas   |  razón neg:pos = 1,29
```

Composición de los negativos: binaria 1.447; ruido 968; binaria+centroide 349;
binaria+centroide+efeméride 326; ruido+centroide+efeméride 160; ruido+centroide
134; ruido+efeméride 85; binaria+efeméride 64; el resto marginal.

> **Estos son los números del catálogo, no los del conjunto de trabajo.** Tras la
> descarga, 421 estrellas resultaron no tener DVT en MAST y el conjunto real
> quedó en **5.856 KOIs con razón neg:pos = 1,14**. Ver §6.7.

### 6.6 Configuración de plegado

| | |
|---|---|
| Vista global | **2001 bins** (como AstroNet y Hernàndez-Carnerero) |
| Vista local | **201 bins** |
| Columna de flujo | **`LC_DETREND`** |
| Entrada total | 2.202 valores por muestra |
| Volumen estimado | ~55 MB para las 6.280 muestras |

**Ancho de la ventana local: k = 4. DECIDIDO** (10 de septiembre de 2026). Se
adopta el criterio del linaje AstroNet: **4 duraciones de tránsito a cada lado**
del centro, es decir una ventana de 8 duraciones de ancho. Verificado en dos
fuentes independientes: la sección 3.1 de Hernàndez-Carnerero et al. (2025), que
implementa la metodología de Shallue & Vanderburg (2018), y el archivo
`astro_cnn_model/configurations.py` del repositorio `google-research/exoplanet-ml`.

**Las dos escalas del bineado.** `Δ` es el **paso** entre centros de bins
consecutivos; `δ` es el **ancho** que abarca cada bin. No son lo mismo:

| Vista | Bins | Paso Δ | Ancho δ | Relación |
|---|---|---|---|---|
| Global | 2001 | período / 2001 | igual a Δ | contiguos, sin solape |
| Local | 201 | 2k · duración / 201 = 8d/201 ≈ 0,0398·d | 0,16 · duración | **δ/Δ ≈ 4: se solapan** |

En la vista local **los bins se solapan unas cuatro veces**: no es un histograma
sino una mediana móvil de ventana `δ` y paso `Δ`. La razón es estadística — la
vista local usa un 8% de la curva plegada pero igual quiere 201 bins, y sin
solape muchos quedarían con dos o tres puntos. **Consecuencia a tener presente:
la vista local viene suavizada por construcción, con bins adyacentes
correlacionados y una resolución efectiva de ~4 bins, no 1.** Importa para la
medición del campo receptivo del objetivo 4.

Por qué la ventana se mide en duraciones y no en días: `k` es adimensional, de
modo que **el tránsito ocupa siempre la misma fracción de la vista local** en
todas las estrellas. Con k=4 es el octavo central, 12,5%, unos 25 de los 201
bins, sea cual sea el período. Sin esa normalización la red tendría que aprender
la forma del tránsito a todas las escalas.

| k | Ancho total | Fracción de tránsito | Bins de 201 | Quién |
|---|---|---|---|---|
| 2,5 | 5d | 20,0% | 40,2 | ExoNet |
| 3 | 6d | 16,7% | 33,5 | NewWorlds |
| **4** | **8d** | **12,5%** | **25,1** | **AstroNet, HC2025, esta tesis** |

El valor de cada bin es la **mediana** de los puntos que caen dentro (robusta a
rayos cósmicos). **Los bins vacíos se rellenan con la mediana global de la
curva**, como hace AstroNet (`generate_view`: *"Empty bins fall back to the
global median"*). No se interpola: la interpolación lineal que decía este
documento venía de Hernàndez-Carnerero, pero ellos la introducen como una de las
tres modificaciones **para TESS**, no para Kepler.

Medido sobre 400 KOIs al azar, los bins vacíos son bimodales: el 94,5% de las
muestras no tiene ninguno, y un ~2% tiene muchísimos, hasta 1.368 de 2001. Dos
mecanismos distintos los producen:

- **Período corto.** Con P = 0,651 d el bin global mide `P/2001` = 0,47 min
  contra una cadencia de 29,4 min. Hay aliasing entre período y cadencia: las
  fases caen sobre una red discreta y quedan huecos.
- **Período largo.** Con 4 a 10 órbitas en toda la misión, la cobertura de fase
  es genuinamente escasa (150–400 d: 95,3 bins vacíos en promedio).

Interpolar sobre un hueco de cientos de bins inventaría una tendencia que nadie
observó; la mediana dice "acá no hay medición, asumimos línea de base". Ese ~2%
de muestras queda degradado con cualquiera de los dos métodos: es candidato
natural para el análisis de errores del objetivo 7.

**Ventana envolvente.** Cuando `8·d ≥ P` la ventana local pedida es más ancha que
la órbita disponible, porque la curva plegada solo tiene una órbita de fase.
AstroNet la recorta, y esta tesis replica ese criterio:

```python
t_min = max(-period / 2, -duration * num_durations)
t_max = min( period / 2,  duration * num_durations)
```

Afecta a **455 muestras, el 7,8%**. Consecuencia a tener presente: para esas
muestras la vista local cubre toda la órbita, pierde su carácter de zoom y se
vuelve redundante con la global; además el tránsito deja de ocupar el octavo
central, rompiendo justo para ellas la invariancia que `k = 4` provee. Si en el
objetivo 7 aparece que las variantes fallan distinto en período corto, este es el
primer sospechoso.

### 6.6.1 Dos convenciones del formato DVT, verificadas contra archivos reales

Ninguna de las dos está en la documentación que teníamos, y ambas rompen el
plegado en silencio si se ignoran.

**`PHASE` está en días, pero su rango es `[−P/4, +3P/4)`, no `[−P/2, +P/2)`.**
Verificado en tres estrellas con períodos de 8,5 a 331,6 días — es sistemático.
El tránsito sí está en `PHASE = 0` (el mínimo de `MODEL_INIT` cae en −0,00007,
+0,00007 y +0,0035 respectivamente). Hay que **envolver la fase** antes de
binear:

```python
fase = (fase + periodo / 2) % periodo - periodo / 2
```

Sin eso, los primeros 500 bins de la vista global quedan vacíos y el último
cuarto de los datos se descarta. Sin error y sin aviso: 2001 números plausibles
y mal.

**`TDUR` en la cabecera está en HORAS**, mientras que `PHASE` está en días. La
cabecera lo declara (`transit duration [hr]`) y coincide con `koi_duration`.

**`TDUR` y `koi_duration` discrepan.** Son dos ajustes de la misma cantidad
física, de entregas distintas. Sobre 593 muestras: mediana de la razón 1,0045,
pero p5 = 0,559 y p95 = 1,333. Discrepan sobre si la ventana es envolvente en 41
de 593 casos. **`fold.py` usa `TDUR`**, que es el parámetro del mismo producto DV
cuya columna `PHASE` se está usando; mezclar fuentes sería peor.

### 6.6.2 Estado del plegado — COMPLETO

Ejecutado el 10 de septiembre de 2026, 12,6 min sobre los 5.005 DVT.

```
CONCILIACIÓN            con archivo            5.819
                        sin DVT en MAST          424
                        sin la extensión TCE      37
                        suma                   6.280  = catálogo ✓
                        archivos huérfanos         0

CONJUNTO FINAL          positivos              2.733
                        negativos              3.086
                        TOTAL                  5.819   razón neg:pos = 1,129
                        estrellas anfitrionas  4.985
                        volumen                  186 MB
                        ventana recortada        455  (7,8%)
```

**Los 37 sin extensión TCE** piden un `TCE_<n>` que no existe en el DVT de su
estrella: `koi_tce_plnt_num` viene de la tabla `cumulative` y el producto en MAST
no siempre tiene esa extensión. No es un fallo del código, es desfase de
entregas del pipeline. Son irrecuperables.

**El nombre de archivo incluye `kepoi_name`** porque `(kepid, tce_ext)` **no es
clave única**: dos KOIs distintos pueden compartir `koi_tce_plnt_num` en la misma
estrella. Ocurre con K01236.03 y K01236.04 en KIC 6677841, con períodos de 54,4 y
98,4 d. Sin `kepoi_name`, el segundo sobrescribe al primero en silencio — la
misma clase de fallo que el `drop_duplicates` de NewWorlds (§13). Verificado que
`kepoi_name` es única en las 6.280 filas.

```
data/folded/KIC_000757450_TCE_1_K00889.01_label1.csv
```

**Normalización, verificada sobre 60 muestras al azar:** mediana exactamente 0,
mínimo exactamente −1, sin NaN, 2001 + 201 valores. Cero con problemas.

Verificación numérica sobre KIC 757450 (K00889.01, Kepler-75 b — primera fila del
catálogo, y la misma TCE de la Figura 2 del paper). P = 8,884923 d,
d = 2,07004 h:

```
global   Δ = δ = 6,394 min      contiguos      tránsito = 19,4 de 2001 bins
local    Δ = 4,943 min          δ = 19,872 min  δ/Δ = 4,02
         ventana = ±8,280 h = ±0,345 d          tránsito = 25,1 de 201 bins
```

El bin global (6,4 min) es **más angosto que la cadencia de Kepler** (29,4 min):
funciona solo porque las 164 órbitas de los cuatro años se superponen al plegar.

**Normalización de la vista: criterio AstroNet. DECIDIDO** (10 de septiembre de
2026).

```
v'  = v − mediana(v)
v'' = v' / |mín(v')|
```

La mediana va a 0 y el punto más profundo va a **−1 exactamente, siempre**.
**Cada vista se normaliza por separado**, con su propia mediana y su propio
mínimo, como hacen AstroNet y Hernàndez-Carnerero. **No se agrega un escalar de
profundidad**: las tres variantes reciben vista global y vista local, nada más,
como declara la propuesta inscrita.

La alternativa descartada era la normalización robusta por percentiles de
NewWorlds, `(flux − mediana) / (0,5 · (p84 − p16))`, que mide en sigmas de ruido.

**Los dos criterios centran igual; difieren en la unidad de escala:** AstroNet usa
la profundidad del propio tránsito, NewWorlds el nivel de ruido. Consecuencia:
AstroNet **destruye la profundidad por completo** y deja solo la forma; NewWorlds
conserva la detectabilidad (SNR por bin).

Tres razones para adoptarlo:

1. **Está acotado por construcción y elimina el clipping.** El rango de salida
   queda en torno a `[−1, +0,3]` para cualquier estrella. El criterio de NewWorlds
   no está acotado: con ruido por bin de unos 35 ppm, una binaria de 921.671 ppm
   sale en −26.000 σ. Ese rango exige clipping, y el clipping ya causó un problema
   documentado (§13: el clipping simétrico a 5σ descartaba los puntos más
   profundos del tránsito, es decir la señal). Acá no hay nada que recortar.
2. **Hace la comparación limpia.** La tesis compara mecanismos que procesan la
   *curva*. Si la profundidad viaja dentro de la curva, parte del rendimiento de
   cada variante viene de leer un escalar y no de procesar una secuencia.
3. **Enfoca el experimento sobre lo que se quiere medir.** Al borrar la escala,
   una binaria eclipsante se discrimina por su forma —V en vez de U— y sobre todo
   por su **eclipse secundario a media fase**, que es el caso canónico de
   dependencia de largo alcance (§2). Es exactamente la capacidad que las tres
   variantes están compitiendo por resolver.

**El costo, medido sobre el catálogo.** La profundidad es el discriminador
individual más fuerte de los negativos y se pierde. Pero el solape es grande:

| Grupo | n | mediana | Solape con los positivos |
|---|---:|---:|---|
| Positivos | 2.736 | 449 ppm | — |
| Negativos `ss` (binarias) | 2.179 | 18.091 ppm | 37,0% por debajo del p95 positivo |
| Negativos `nt` (no-tránsito) | 1.185 | 307 ppm | **88,9%** por debajo del p95 positivo |

Los negativos son **dos poblaciones distintas**: las binarias, mayoritariamente
profundas pero con un tercio dentro del rango planetario (rasantes y diluidas), y
las de no-tránsito, indistinguibles por profundidad. La profundidad decide limpio
en ~39% de los negativos y no aporta en el resto. Material directo para el
análisis de errores del objetivo 7.

**Cuándo se normaliza — regla estructural.** El bug del 20 de mayo en NewWorlds no
fue de fórmula sino de momento: la misma normalización aplicada en puntos
distintos del pipeline en entrenamiento e inferencia dio escalas 16 veces
diferentes. Se elimina por diseño, no por cuidado:

> La normalización ocurre **una sola vez, dentro de `fold.py`**, al escribir
> `data/folded/`. Los CSV en disco ya salen normalizados. `train.py` y cualquier
> inferencia leen de ahí y no vuelven a tocarlos. Si hace falta normalizar una
> estrella nueva, se importa la misma función de `fold.py` — nunca se
> reimplementa.

**Efecto secundario aceptado.** Normalizar cada vista por separado implica que, en
períodos largos, el tránsito de la vista global ocupa uno o dos bins y la mediana
del bin lo diluye, de modo que el `|mín|` global sale menor que el local: la misma
estrella queda con dos escalas distintas en sus dos vistas. Es el comportamiento
de las implementaciones de referencia y se replica por comparabilidad.

**Con esto, `fold.py` queda completamente desbloqueado.**

### 6.7 Estado de la descarga — COMPLETA

Terminada el 10 de septiembre de 2026, en dos tandas de ~4 h cada una. Sin un
solo error en el log.

```
ESTRELLAS               5.426 totales
  con DVT descargado    5.005   (92,2%)
  sin DVT en MAST         421   ( 7,8%)

EN DISCO                5.005 archivos .fits · 95,2 GB
TIEMPO                  4,08 h (primera tanda) + 4,18 h (segunda)
```

**KOIs recuperables — el conjunto real de trabajo:**

```
positivos   2.735 de 2.737   (99,9%)   se pierden 2
negativos   3.121 de 3.543   (88,1%)   se pierden 422
TOTAL       5.856 de 6.280   (93,2%)   sobre 5.005 estrellas
razón neg:pos = 1,14
```

Las pérdidas cayeron casi enteras del lado de los negativos, de modo que **la
razón neg:pos bajó de 1,29 a 1,14**: el conjunto quedó más balanceado de lo
previsto. Composición de los negativos recuperables: binaria 1.428; ruido 601;
binaria+centroide 345; binaria+centroide+efeméride 324; ruido+centroide+efeméride
159; ruido+centroide 117; ruido+efeméride 78; binaria+efeméride 59.

**Estructura de multiplicidad, medida.** 575 estrellas aportan más de un KOI:

```
1 KOI    4.430 estrellas  →  4.430 KOIs
2 KOIs     386            →    772
3 KOIs     125            →    375
4 KOIs      44            →    176
5 KOIs      18            →     90
6 KOIs       1            →      6
7 KOIs       1            →      7      (KIC 11442793 = KOI-351 = Kepler-90)

KOIs en estrellas compartidas: 1.426 de 5.856 (24,4%)
```

25 estrellas aportan positivos **y** negativos a la vez, 64 KOIs entre todas. Son
los casos peores para la fuga entre particiones; ver §6.8.

Destino: `D:\tesisNNexo\dv\`, disco externo de 1 TB (300,8 GB libres al
terminar). Los DVT se guardan en subcarpetas por millar. El estado de cada
estrella queda en `_indice.json`, que hace el proceso idempotente: reejecutar
retoma donde quedó. Log de la segunda tanda:
`D:\tesisNNexo\descarga_2026-09-10.log`.

### 6.8 Partición y balance de clases — DECIDIDO

**Partición agrupada por `kepid`, con `StratifiedGroupKFold`** (10 de septiembre
de 2026). Todos los KOIs de una estrella caen siempre en la misma partición.

**Por qué la partición aleatoria por instancia no sirve.** Los KOIs de una misma
estrella no son observaciones independientes: son pliegues distintos de la misma
serie de 71.427 mediciones. Comparten la realización del ruido —granulación,
modulación rotacional, sistemáticas del CCD, huecos, residuos de detrending— y
además **los tránsitos unos de otros**: al plegar en el período de un TCE, los
tránsitos de los demás siguen en la curva, no se eliminan.

Magnitud medida sobre el catálogo real, con partición aleatoria 80/10/10 por
instancia:

```
tamaño del test                     586 KOIs
contaminados (esperanza)            125 KOIs   →  21,4% del test
P(que ninguna estrella se parta)    1,5 × 10⁻¹³³
```

Uno de cada cinco KOIs del test estaría contaminado. Importa especialmente en
esta tesis porque **la fuga premia la capacidad de memorizar, y las tres
variantes memorizan distinto aun con el mismo número de parámetros**: parte de la
diferencia medida entre mecanismos sería diferencia en memorización, no en
capacidad de procesar la curva. Con una vara de ±0,004 de AUC, corrompería
justamente la medición para la que existe la tesis. Es la objeción 1 de §4.9,
ahora cuantificada.

**`pos_weight` calculado sobre el fold de entrenamiento real**, no fijado desde
el catálogo completo:

```python
pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
```

Va en la pérdida de entrenamiento y **no** en evaluación: dejarlo en validación
distorsiona la métrica y el early stopping elige mal.

La razón principal no es la varianza entre folds —medida y chica— sino la
robustez frente al crecimiento del catálogo. El NEA tiene 4.839 falsos positivos
contra 2.748 confirmados, así que cualquier ampliación futura empuja la razón
hacia arriba; un valor global escrito en `base.yaml` quedaría obsoleto sin que
nadie lo note.

**Cuánto varía el balance entre folds, medido.** 4.000 simulaciones sobre el
catálogo real:

| Partición | media | sd | IC 95% |
|---|---:|---:|---|
| Agrupada por `kepid` | 1,1419 | 0,0179 | [1,1083 – 1,1786] |
| Estratificada por KOI | 1,1411 | 0,0146 | [1,1118 – 1,1680] |

Agrupar sube la dispersión solo **1,2×**, y usar el valor global se equivocaría a
lo sumo un 5,9%. El efecto existe porque los bloques difieren por clase —las
estrellas solo-positivas aportan 1,387 KOIs en promedio contra 1,020 las
solo-negativas, ya que los sistemas multi-planeta son positivos— pero es suave.
`StratifiedGroupKFold` lo reduce más, al balancear clases entre folds sin romper
los grupos.

**`pos_weight` es protocolo, no arquitectura:** va en `base.yaml`, idéntico para
las tres variantes. Calculándolo desde el fold queda garantizado, porque los
folds son los mismos.

**Los folds están materializados en `data/raw/particion.csv`**, versionado, con
el fold de cada muestra, para que no dependan de la versión de scikit-learn ni
del orden de lectura. Si el conjunto de curvas plegadas cambia, `train.py` falla
en vez de regenerarlos en silencio. Desde el 14 de septiembre de 2026 cada ronda
de la validación cruzada arma su 70/20/10 a partir de esos folds (§5.15); en la
ronda 1, la de la búsqueda, son 4.072 / 1.164 / 583.

La tabla que sigue es la partición única 80/10/10 que se usó hasta esa fecha,
incluida la primera tanda de `conv`:

| Partición | Muestras | Positivos | Estrellas | `pos_weight` |
|---|---:|---:|---:|---:|
| Entrenamiento | 4.653 (80,0%) | 47,0% | 3.987 | 1,130 |
| Validación | 583 (10,0%) | 47,0% | 500 | 1,128 |
| Prueba | 583 (10,0%) | 47,0% | 498 | 1,128 |

Cero estrellas compartidas entre particiones, verificado en el código en cada
carga.

### 6.9 ¿Es la tarea demasiado fácil? — medido

Medido el 14 de septiembre de 2026, a raíz del AUC de validación de 0,9922 en la
primera tanda de `conv`, sobre el conjunto de validación (583 muestras). El
conjunto de prueba no se tocó.

**Líneas base simples, entrenadas en el fold de entrenamiento:**

| Modelo | AUC val |
|---|---:|
| Regresión logística sobre los 2.202 bins, C = 0,001 | 0,943 |
| La misma, solo vista global / solo vista local | 0,818 / 0,908 |
| Boosting sobre solo el ruido fuera de tránsito (2 rasgos) | 0,822 |
| Boosting sobre 6 rasgos visibles hechos a mano | 0,943 |
| `conv`, prueba #3 de la tanda 1 | **0,992** |

Los 6 rasgos son el ruido fuera de tránsito de cada vista, la profundidad del
mínimo lejos del centro (el secundario), el ancho del tránsito en cada vista y
la cantidad de bins con valor repetido (relleno de vacíos). La tarea no es
trivialmente separable: la red supera con holgura a los modelos simples. Pero
una parte grande del camino se recorre con rasgos simples.

**Corrección de la regresión logística.** La primera medición, 0,872, usaba
C = 0,1 sin barrer la regularización. Barriendo C de 10⁻⁴ a 10, el mejor es
C = 0,001 con 0,943. Como C se eligió mirando validación, la cifra es algo
optimista.

**Comparación con AstroNet usando la línea base lineal como vara.** El modelo
lineal de AstroNet sobre global + local da 0,963 en su prueba; el nuestro, 0,943
en validación. Por vista: global 0,922 contra 0,818, local 0,933 contra 0,908. Con
esa vara **nuestro conjunto no es más fácil que el de AstroNet: es algo más
difícil para un modelo lineal**, sobre todo en la vista global. La distancia entre
lo lineal y la red es mayor en el nuestro (0,943 → 0,992) que en el de AstroNet
(0,963 → 0,988). Es una comparación indicativa: validación contra prueba,
preprocesamientos distintos y modelos lineales entrenados distinto.

**Un atajo: la normalización borra la profundidad pero no la relación
señal-ruido.** Al dividir por `|mín|`, el ruido fuera de tránsito queda medido en
unidades de la profundidad, es decir ≈ 1/SNR. Spearman entre el ruido global
normalizado y `koi_model_snr`: **−0,836**. Los negativos tienen SNR mediana 118 y
ruido normalizado 0,033; los positivos, SNR 28,6 y ruido 0,101. El ruido solo
separa con AUC 0,822. Es información física legítima y afecta a las tres
variantes por igual, porque reciben las mismas entradas, pero contradice en parte
la razón 2 de la normalización (§6.6): la profundidad sigue viajando en la curva,
como nivel de ruido.

**Por qué este conjunto es más fácil que el de HC2025:**

- Positivos CONFIRMED, no candidatos: `koi_score` mediano 1,0 (media 0,960).
- Negativos solo con causa visible en la curva (§6.4): `koi_score` mediano 0,0
  (media 0,038). Se excluyen los 1.977 CANDIDATE y los falsos positivos solo por
  centroide o efeméride, que son los más difíciles. El conjunto queda formado por
  casos en que el Robovetter estuvo seguro, y las banderas `nt` y `ss` que definen
  los negativos se calcularon sobre el propio flujo.
- HC2025 usa PC contra AFP + NTP de DR24, incluidas las binarias de fondo, y reconoce
  ruido de etiqueta por el cruce DR24–DR25 (§4.2, §4.9).

**Por tipo de negativo** (regresión logística sobre bins, C = 0,1): positivos contra
binarias 0,902; contra no-tránsito 0,802. El no-tránsito es el grupo más difícil
para un modelo simple.

**El riesgo para la tesis no es un resultado falso sino un techo.** Si las tres
variantes quedan cerca de 0,99, las diferencias pueden perderse en el ruido: el
error estándar aproximado del AUC con 583 muestras es ~0,004. Respuesta decidida:
un segundo conjunto de datos más difícil (§6.10).

**Corrección: ninguna normalización quita el atajo del SNR.** Se había propuesto
cambiar a la normalización robusta de NewWorlds para eliminarlo. No sirve: el SNR
es un cociente entre profundidad y ruido, y dividir la curva por cualquier número
lo deja igual. Con la normalización por `|mín|` el SNR aparece como nivel de
ruido; con la robusta, que mide en sigmas, aparece como profundidad del tránsito.
Solo cambia de lugar. Neutralizarlo exigiría tocar los datos (igualar la
distribución de SNR entre clases, o agregar ruido a las muestras de SNR alto), o
aceptarlo y reportar el rendimiento por tramos de SNR, que ya está previsto en el
objetivo 7.

**Vínculo KOI ↔ TCE en entregas anteriores.** 5.731 de las 5.819 muestras vienen
de KOIs con TCE de la entrega DR25; 88 vienen de entregas anteriores (47 de
`q1_q16_tce`, 41 de `q1_q17_dr24_tce`), 86 de ellas negativas. Para esas 88, el
número de TCE podría no apuntar a la misma señal en el DVT. Pendiente de verificar
comparando `TPERIOD` del DVT con `koi_period` (script listo; requiere el disco D:).

### 6.10 Dos conjuntos de datos — POSTERGADO COMO MEJORA FUTURA

Planteado el 14 de septiembre de 2026 en respuesta al posible techo de §6.9. Tras
revisar los conjuntos de AstroNet y HC2025 (§3.4), **el usuario decidió no
cambiarlo por ahora**: el techo se ataca midiendo con más precisión, con
validación cruzada (§5.15). El conjunto ampliado queda como posible agregado si
se completan todos los pasos de la hoja de ruta. La opción c de §6.9 (neutralizar
el SNR) quedó descartada. Lo que sigue es lo planteado, para retomarlo.

- **Se construye un segundo conjunto, más difícil, sin tocar el actual.** Los dos
  quedan disponibles para investigar cómo reacciona cada variante ante cada uno,
  y para probar modelos entrenados en uno sobre el otro. El conjunto actual no se
  borra: es un recurso de investigación.
- **Positivos: solo planetas CONFIRMED, en los dos.** Los candidatos no entran,
  porque pueden resultar ser falsos positivos.
- **Negativos del conjunto nuevo: se agregan los falsos positivos que el actual
  excluía** por centroide o efeméride (§6.4), los más difíciles. Del NEA: 1.119
  de los 4.839 falsos positivos solo tienen esas causas.
- **Descarga propia para el conjunto nuevo**, aunque repita estrellas del actual.
  El almacenamiento no es una restricción.
- **Los objetivos específicos inscritos pueden ajustarse** mientras sean coherentes
  con la investigación, al menos hasta la presentación de avance. El objetivo 1
  dice «KOIs identificados como falsos positivos como negativos», sin restringir la
  causa: el conjunto nuevo es la lectura literal, y el actual un refinamiento.

Pendiente de decidir: los nombres de los dos conjuntos, si los falsos positivos
nuevos entran todos o con algún filtro, cómo se particiona el conjunto nuevo
respecto del actual, cómo se separan los estudios de Optuna y qué experimentos se
corren sobre cada uno (§8).

## 7. Estructura del repositorio

Ver `docs/estructura_repositorio.docx` para el detalle completo. Resumen:

```
tesisNNexo/
├── src/tesisnnexo/
│   ├── data/{dv_download,koi_tce,fold}.py
│   ├── models/{backbone,blocks,build}.py
│   ├── budget.py          nivelación de parámetros
│   ├── receptive.py       medición del campo receptivo
│   ├── train.py           una corrida = config + semilla
│   └── analysis/{aggregate,significance,errors}.py
├── configs/{base,conv,attention,recurrence}.yaml
├── data/{raw,dv,folded}/
├── sweeps/study.db        exploración con Optuna
├── sweeps/registros/      registro de texto de cada tanda (versionado)
├── runs/
│   ├── index.csv          registro acumulado de todas las corridas
│   ├── final/             modelos definitivos (SÍ versionados)
│   └── <variante>/<fecha>_<etiqueta>/rondaNN/seed<n>/
├── scripts/{01_build_dataset,02_match_budget,03_run_all}.py
├── docs/
└── tests/
```

**Criterio de organización:** un solo camino de código, de modo que las variantes
no puedan diferir en nada que no declare su configuración. Los tres YAML puestos
lado a lado son la evidencia de que el control experimental existió.

**Exploración vs experimento final.** La búsqueda de hiperparámetros vive en
`sweeps/` como un único archivo SQLite de Optuna; `runs/` contiene solo el
experimento final. Mezclarlos generaría decenas de carpetas por variante.

**Etiquetas.** `runs/<variante>/<fecha>_<etiqueta>/rondaNN/seed<n>/`. La etiqueta
nombra una tanda (`base`, `lr-ajustado`, `budget-400k`); la ronda, el reparto de
los folds; la semilla, la repetición dentro de la ronda. Nada se sobrescribe al
reentrenar. `runs/index.csv` lleva una fila por corrida con fecha, variante,
etiqueta, ronda, semilla, parámetros, F1, precisión, recall, AUC, épocas, minutos
y notas.

**Versionado.** Se versiona el código, las configuraciones, `runs/index.csv`, los
`metrics.json` y `config.yaml` de cada corrida, `sweeps/study.db` y todo
`runs/final/`. Quedan fuera los DVT, las curvas plegadas, los pesos de desarrollo
y las figuras. La regla `!runs/final/**` va **al final** del `.gitignore` para
prevalecer sobre `*.pth`.

Límites de GitHub: 100 MiB por archivo (bloqueo), repositorio ideal bajo 1 GB,
recomendado bajo 5 GB. Con ~1,5 MB por modelo y ~22 MB por tanda de 15 corridas,
el margen es amplio.

**Ramas.** Repositorio remoto: `https://github.com/sessoto/tesisNNexo` (privado).
Dos ramas, sin `master`:

| Rama | Contenido |
|---|---|
| **`produccion`** | Rama por defecto. Lo que se da por bueno: código que corre, documentación vigente y los resultados que respaldan la tesis. Se clona esto. |
| **`experimental`** | Todo el trabajo en curso: diseño de las redes, código a medio escribir, pruebas que pueden no prosperar. |

El trabajo se hace en `experimental` y se promueve a `produccion` cuando queda
verificado. La dirección es siempre `experimental → produccion`; `produccion` no
recibe commits directos salvo correcciones de documentación.

Los nombres van **sin tilde**: `producción` se percent-codifica en las URLs de
GitHub y, sobre Windows con OneDrive de por medio, la normalización Unicode puede
hacer que la misma rama se vea como dos.

Las corridas de `runs/final/`, que son las que respaldan los resultados, viven en
`produccion`. Las tandas exploratorias y `sweeps/study.db` se acumulan en
`experimental` mientras la búsqueda esté abierta.

## 8. Estado actual y pendientes

Actualizado al 11 de septiembre de 2026.

**Hecho**

- Esqueleto del repositorio completo, con `.gitignore` verificado archivo por
  archivo.
- Repositorio remoto `github.com/sessoto/tesisNNexo`, privado. Ramas
  `produccion` (por defecto) y `experimental`. Ver §7.
- `docs/estructura_repositorio.docx`, `docs/hoja_de_ruta.docx` y sus generadores.
- `src/tesisnnexo/data/koi_tce.py` — catálogo construido: `data/raw/catalogo.csv`,
  6.280 KOIs.
- `src/tesisnnexo/data/dv_download.py` — descarga por lotes, idempotente.
- `scripts/01_build_dataset.py` — orquestador con inhibición de suspensión.
- **Descarga completa: 5.005 estrellas con DVT, 95,2 GB, 8,26 h en dos tandas.**
  Ver §6.7.
- **`src/tesisnnexo/data/fold.py` — FASE 1 CERRADA.** 5.819 muestras plegadas y
  conciliadas contra el catálogo, sin huérfanos ni colisiones. Razón
  neg:pos = 1,129. Ver §6.6.2.
- **`src/tesisnnexo/budget.py`** — despeja `C_mec` por búsqueda binaria sobre
  instanciaciones reales. Verificado: monotonía estricta en las tres variantes
  (lo que justifica la binaria), coincidencia exacta con el barrido lineal,
  techo duro, divisibilidad por cabezales, y error claro si el techo es
  inalcanzable. 0,08 s por variante.
- **`src/tesisnnexo/receptive.py` — objetivo 4 verificado.** En `conv` la
  posición central alcanza 2001 de 2001 bins y 201 de 201 sin huecos, y el
  mecanismo aislado mide RF 511 y 63, iguales a los analíticos. Mide alcance y
  cobertura; la prueba negativa confirma que detecta gridding. Ver §5.13.
- **`configs/*.yaml` y `src/tesisnnexo/train.py`.** Las tres configuraciones
  difieren solo en el mecanismo; la partición quedó en `data/raw/particion.csv`;
  el entrenamiento es reproducible bit a bit, y a escala completa `conv` aprende
  (AUC de validación 0,978 tras una época, sin tunear). Ver §5.14.
- **`scripts/04_search.py`** — una tanda de Optuna por invocación, reanudable.
  Verificado contra una base de prueba: continúa entre tandas sin repetir
  puntos, protege el estudio real y la poda funciona de punta a punta. Ver §5.12.
- **Primera tanda de la búsqueda sobre `conv`**: 5 ensayos completos, sin
  fallos. Mejor AUC de validación 0,9922 (ensayo #3). Guardada en
  `sweeps/study.db` como estudio `conv`, que queda de registro. Ver §5.12.
- **Protocolo de §5.15 implementado y verificado** (14-sep-2026): F1 en las
  cuatro funciones, 10 rondas de 70/20/10 con los folds en `particion.csv`,
  optimizador en la búsqueda (Adam, AdamW, SGD), weight decay condicional, TPE
  multivariado con 30 ensayos al azar, estudios nuevos `{variante}_f1`.
- **Primera tanda del estudio `conv_f1`** (14-sep-2026): 5 ensayos completos en
  194,8 min, sin fallos. Mejor F1 de validación 0,9657 (ensayo #0, Adam, lr
  4,43e-3). Uno divergió y marcó el piso de F1 del conjunto, 0,639. Ver §5.15.
- **Estudio `conv_f1` completo** (15-sep-2026): 60 ensayos, 19 completos y 41
  podados, 20,6 h de cómputo. Mejor F1 de validación 0,9657 (#0, Adam); los cuatro
  mejores empatan dentro del ruido. Ver §5.15.
- **Protocolo de búsqueda revisado** (16-sep-2026): optimizador fijo por variante,
  rangos de learning rate y weight decay según el optimizador, y dropout de la
  cabeza hasta 0,4. Configuraciones verificadas. Ver §5.16.
- **Podador ajustado** (16-sep-2026): mediana envuelta en paciencia 3, verificado
  con ensayos sintéticos. Ver §5.17.
- **Las tres búsquedas completas** (21-sep-2026): `conv_f1_v2`, `attention_f1_v2` y
  `recurrence_f1_v2`, 60 ensayos cada una, encadenadas y sin intervención, 114,4 h
  de cómputo. Mejor F1 de validación: conv 0,9688 (#31), recurrence 0,9687 (#53),
  attention 0,9586 (#54). En las tres el ganador salió de la fase guiada. Los
  estudios quedan cerrados así; más adelante se revisará si se puede mejorar el
  rendimiento de las tres. Ver §5.18.
- **`src/tesisnnexo/models/` — las tres variantes se instancian y corren.**
  `blocks.py` (los tres mecanismos y el bloque dilatado residual),
  `backbone.py` (la extracción compartida) y `build.py` (el ensamblado desde la
  configuración). Verificado: formas correctas, extracción 2001→500 y 201→50 con
  RF 28, dilataciones 1–128 en la rama global y 1–16 en la local, y **gradiente
  no nulo en todos los parámetros** — cero pesos muertos.

**Decidido**

- Ventana local `k = 4` duraciones a cada lado, con las fórmulas de paso y ancho
  de bin (§6.6).
- Normalización de la vista: criterio AstroNet, cada vista por separado, sin
  escalar de profundidad (§6.6).
- Bins vacíos: mediana global de la curva, no interpolación (§6.6).
- Ventana envolvente: recortada a ±P/2, como AstroNet (§6.6).
- Partición agrupada por `kepid` con `StratifiedGroupKFold`, y `pos_weight`
  calculado sobre el fold de entrenamiento real (§6.8).
- Punto de inserción del mecanismo: profundidad simétrica de 2 bloques por rama,
  global 500 y local 50 al llegar al mecanismo (§5.5).
- Mecanismo de cada variante: pila de 8 bloques residuales dilatados para `conv`,
  atención multi-cabezal para `attention`, BiLSTM para `recurrence` (§5.6).
- Nivelación del presupuesto: techo de 700.000 para el mecanismo más sus
  proyecciones, con ancho interno propio por variante y dos proyecciones de
  kernel 1 para entrar y salir del ancho compartido (§5.7).
- Etapa de extracción compartida: `C_comp = 64`, dos bloques por rama de dos
  convoluciones k=5 más maxpool, campo receptivo 28 bins (§5.8).
- Las dos ramas nunca se mezclan, y la profundidad del mecanismo es fija en
  `conv` (8 global, 5 local) e hiperparámetro de Optuna en las otras dos (§5.9).
- Cabeza de fusión: pooling promedio+máximo, concat 256, una capa oculta de 128
  con dropout, salida lineal. 33.025 parámetros, el 4,1% del modelo (§5.10).
- Espacio de búsqueda de Optuna, con los rangos de dropout corregidos contra las
  fuentes; una arquitectura a la vez, en tandas cortas, con podador conservador
  y persistencia nativa en `sweeps/study.db` (§5.12).
- Tolerancia del presupuesto: techo duro de 700.000 para la parte comparada, sin
  piso; `budget.py` toma el mayor `C_mec` que entre (§5.7).
- Protocolo de entrenamiento, confirmado el 11 de septiembre de 2026: Adam,
  partición 80/10/10, selección por mejor AUC de validación, `ReduceLROnPlateau`
  con paciencia 5 y factor 0,5, clipping 1,0, early stopping con paciencia 10, y
  cinco semillas por variante (§5.14).
- Semilla de entrenamiento de la búsqueda: 0, la misma en todas las pruebas
  (§5.12).

**Con esto el paso 2.1 queda cerrado: las ocho decisiones están tomadas.**

**Pendiente inmediato**

- **`scripts/02_match_budget.py`** — verificar las tres variantes contra el techo
  y contra el campo receptivo, en un solo reporte. `budget.py` y `receptive.py`
  ya están.
- **Decidir la inicialización del sesgo de la puerta de olvido del LSTM** (§5.13).
- **Confirmar la configuración de cada variante para el experimento final.** Las
  tres búsquedas terminaron y sus ganadores están en §5.18; falta declararlos como
  la configuración con la que se corren las 150 corridas.
- **`scripts/03_run_all.py`** — el experimento final: 3 variantes x 10 rondas x 5
  semillas, 50 épocas, con la configuración ganadora de cada una.

- **Decidir si se agrega aumento de datos** (ruido gaussiano y desplazamiento
  circular, como NewWorlds) como regularización. Cambiaría el preprocesamiento de
  las tres variantes.
- **Medir en limpio el tiempo por época**, sin otro uso del equipo (§5.12).
- **Verificar el vínculo TCE de los 88 KOIs de entregas anteriores a DR25**,
  comparando períodos contra el DVT; requiere el disco D: (§6.9).

**Posible agregado futuro**, si se completan todos los pasos:

- Segundo conjunto de datos, con todos los falsos positivos como negativos
  (§6.10).

**Pendiente posterior**

- Entrenamiento con múltiples semillas y análisis.
- **Revisar si se puede mejorar el rendimiento de las tres variantes**, decidido el
  22 de septiembre de 2026: los estudios quedan como están por ahora.

---

# PARTE II — NEWWORLDS (ANTECEDENTE)

## 9. Qué es

Sistema propio de detección y clasificación de tránsitos exoplanetarios,
desarrollado desde mayo de 2026. Es el que motiva la tesis: usa **recurrencia sin
atención**, una combinación que ningún trabajo de referencia emplea.

Repositorio: `NewWorlds/`, 28 commits, ramas `master` y `experimental`
sincronizadas con `origin`.

## 10. Los dos pipelines

**Pipeline A — curvas crudas.** BiLSTM sobre 4.000 puntos remuestreados.
Abandonado: el remuestreo de 64.706 a 4.000 puntos (factor 16,2×) reduce un
tránsito de 7,1 puntos a **0,44 puntos**, borrando la señal. AUC 0,536, azar puro.
No es una línea base válida.

**Pipeline B — curvas plegadas.** El que está en producción.

```
download.py        catálogo desde NEA + Berger+2020 (Vizier) + Slawson+2011 (EBs)
preprocess.py      descarga FITS vía lightkurve, flatten(401), normaliza, clip 5σ
preprocess_fold.py plegado: positivos con efeméride del catálogo, negativos con BLS/TLS
train_fold.py      entrena FoldedTransitClassifier
predict.py         inferencia, soporta --kic y --tic
```

## 11. Arquitectura en producción

`FoldedTransitClassifier`, configuración Trial #85 de la búsqueda Optuna:

```
Entradas:  vista global (200 bins) · rasgo de forma (1 escalar) · vista local (61 bins)

Rama global:  Conv1d(1→8, k=7) + ReLU + MaxPool   → 100
              Conv1d(8→64, k=3) + ReLU + MaxPool  →  50
              BiLSTM(64, 2 capas, bidireccional)  → 128

Rama local:   Conv1d(1→8, k=7) + ReLU + MaxPool   →  30
              Conv1d(8→64, k=3) + ReLU + MaxPool  →  15
              Flatten(960) + Linear(→32) + ReLU   →  32

Fusión:       concat[128 | 1 | 32] = 161
              Dropout(0,0715) + Linear(161→1)  →  logit
```

**Hiperparámetros:** hidden_size 64, 2 capas LSTM, conv 8→64, kernels 7 y 3,
dropout de cabeza 0,0715, dropout interno del LSTM 0,3002, lr 0,0015288,
weight_decay 5,943e-07, batch_size 16.

**Distribución de los 200.130 parámetros:**

| Bloque | Parámetros | % |
|---|---|---|
| **BiLSTM** | 165.888 | **82,9%** |
| `fc_local` | 30.752 | 15,4% |
| Conv global | 1.664 | 0,8% |
| Conv local | 1.664 | 0,8% |
| Clasificador | 162 | 0,1% |

**Campo receptivo medido:** cada posición de la salida convolucional abarca
**16 de los 200 bins (8%)**. Medido por impulso: un delta en el bin 100 afecta 4
de las 50 posiciones de salida.

## 12. Resultados

Conjunto de prueba: 730 muestras (423 positivos, 307 negativos), umbral 0,5.

| Métrica | Valor |
|---|---|
| AUC-ROC | **0,9458** |
| Precisión | 0,8876 (387 de 436) |
| Recall | 0,9149 (387 de 423) |
| F1 | 0,9010 |
| Exactitud | 0,8836 |

**Dataset:** 4.758 muestras plegadas sobre 1.973 estrellas anfitrionas
confirmadas de Kepler, todos los tipos espectrales (Teff 2703–9565 K).
`data/processed/` tiene 4.293 curvas crudas. **Cero datos de TESS**: el
entrenamiento es 100% Kepler; TESS solo aparece en `predict.py` vía `--tic`, y
esa transferencia nunca se midió sistemáticamente.

## 13. Hallazgos y lecciones

**El bug de normalización (20-may).** La normalización robusta se aplicaba en
momentos distintos en entrenamiento e inferencia, produciendo escalas ~16 veces
distintas. El modelo entrenaba con la señal comprimida y predecía con la
expandida. Tras el fix, ambos caminos producen valores bit-idénticos.

**Multi-planeta.** Un `drop_duplicates` colapsaba los sistemas multi-planeta,
asignando parámetros del KOI equivocado. Afectaba al 27,9% del dataset. Al
corregirlo, los positivos pasaron de 678 a 983.

**Binarias eclipsantes entre los negativos.** 1.186 binarias entraban como
negativos por la vía de los FP KOIs, sin pasar por el filtro de Slawson+2011.

**GroupKFold por `kepid`**, indispensable para evitar fuga entre particiones en
sistemas con varios KOIs.

**Clipping asimétrico.** El clipping simétrico a 5σ descartaba los puntos más
profundos del tránsito, es decir la señal.

**Generalización por tipo estelar.** Sobre 391 planetas confirmados: gigantes
94,8%, F 92%, G 88%, M 87,5%, K 86%. El rango es estrecho y ningún tipo colapsa.
Los no detectados son sistemáticamente más pequeños y menos profundos en todos
los tipos: **la limitación es la detectabilidad, no el tipo de estrella**.

**Más parámetros no es mejor.** Analizando 20 trials completos de Optuna
(23.330 a 637.890 parámetros): correlación tamaño-AUC de **−0,292**. El ganador
(200.130) es el 15º de 20 por tamaño. Un trial de 582.210 parámetros obtuvo AUC
0,5753, apenas mejor que azar.

**Variación entre corridas: ±0,004 de AUC.** Cualquier diferencia menor a eso no
es distinguible del ruido.

## 14. Ideas descartadas

| Idea | Motivo |
|---|---|
| Features ricos (profundidad, SNR, asimetría) | Medido A/B: ROC-AUC 0,9750 → 0,9727. Son estadísticas globales que la Conv1D+BiLSTM ya extrae |
| Ajuste del umbral de decisión | Parche que no ataca la causa raíz ni generaliza. Criterio del proyecto: priorizar soluciones de fondo |
| Adoptar el modelo por-KOI como producción | La verificación con TLS lo desmintió: producción detectó 4 de 5 planetas, el experimental 2 de 5 |
| Re-centrado del tránsito posterior al plegado | La inferencia no lo hace; en un negativo el mínimo es ruido; descartaría la información de fase necesaria para eclipses secundarios |
| TLS en modo de un solo hilo | 1 h 48 min sin completar una búsqueda |
| Trabajar sobre curvas crudas | Los TCE de NASA son superiores a cualquier detección propia |
| Migrar a Debian Linux | Evaluada el 17-jul por la inestabilidad de Python 3.14 sobre Windows. No ejecutada |

**El experimento de plegado realista (jul).** Hipótesis: plegar los positivos con
el período exacto del catálogo infla las métricas. El experimento con BLS sugirió
que el modelo estaba roto (recall 8%), pero **la verificación con TLS revirtió la
conclusión**: el modelo experimental estaba sobreajustado a folds de BLS, que la
inferencia no usa. El hallazgo del 8% no es un resultado válido.

---

# PARTE III — MEDICIONES DE REFERENCIA

## 15. Hardware

| | |
|---|---|
| CPU | Intel i5-11400H, 6 núcleos / 12 hilos |
| RAM | 15,6 GB |
| GPU | **Ninguna** — `torch 2.11.0+cpu`, CUDA no disponible |
| Disco C: | 237 GB, ~41 GB libres |
| Disco D: | Externo 1 TB, 380 GB libres, NTFS, escritura a 85 MB/s |
| WSL2 | Ubuntu 26.04 LTS, kernel 6.6.87. 12 CPUs (100% del host), 7,58 GB RAM (~49%) |

**Determinismo:** en CPU, con la semilla fijada, el entrenamiento es **bit a bit
reproducible** (verificado: misma semilla dos veces → pesos idénticos). Requiere
sembrar `random`, `numpy` y `torch`, y los workers del DataLoader si se usan.

## 16. Costos computacionales medidos

**BiLSTM (hidden 64, 2 capas, bidireccional), forward:**

| Pasos | Tiempo |
|---|---|
| 50 | 0,001 s |
| 4.000 | 0,057 s |
| 65.000 | 1,008 s |

Escala lineal, O(L).

**Entrenamiento, forward+backward, batch 16, 3.324 muestras:**

| Pasos | s/batch | s/época | 30 épocas |
|---|---|---|---|
| 50 | 0,012 | ~0 | ~0 h |
| 4.000 | 0,976 | 3,4 min | 1,7 h |
| 16.000 | 2,748 | 9,5 min | 4,8 h |
| 65.000 (extrapolado) | ~11 | ~38 min | **~19 h** |

**Frontend convolucional (65.000 → 1.015 pasos) + BiLSTM:** 204.801 parámetros,
1,27 s por batch, 4,4 min por época, **2,2 h para 30 épocas**. Nueve veces más
rápido que la curva cruda directa, y preserva el tránsito (a diferencia del
remuestreo por interpolación).

**Inferencia sobre una curva cruda de 65.000 puntos: 21 ms.**

**Atención frente a BiLSTM** (complejidad O(L²) contra O(L)):

| Pasos | BiLSTM | Atención | Memoria de atención |
|---|---|---|---|
| 1.000 | 0,017 s | 0,010 s | — |
| 4.000 | 0,060 s | 0,234 s | 0,5 GB |
| 16.000 | 0,256 s | no alcanza | 8,2 GB |
| 65.000 | 0,922 s | no alcanza | **135,2 GB** |

El cruce está cerca de los 1.000 pasos. Por eso ExoNet aplica su atención sobre
~31 pasos comprimidos, no sobre los 1.001 bins originales.

**Búsqueda de período (NewWorlds):**

| Método | Tiempo por estrella |
|---|---|
| BLS | ~0,7 s |
| TLS rango estrecho | ~6,6 min |
| TLS rango completo multi-pico | **>100 min, sin completar** |

**Descarga de DVT desde MAST:**

| | Una por una | En lotes de 12 |
|---|---|---|
| Consulta | 11,9 s/estrella | **1,7 s/estrella** |
| Descarga | 4,3 s (17,8 MB a 4,2 MB/s) | igual |

Mejora de 7,2×. En producción con lotes de 50: 5,0 s/estrella al inicio, 5,7 s al
final de 4 horas.

**Entrenamiento de `conv` (804.015 parámetros), 4.653 muestras:** 64 s por época
aislada. Pendiente medirlo en limpio sobre una corrida completa: los tiempos de la
primera tanda de búsqueda (3 h 59 min) no valen, el equipo se usó en paralelo
(§5.12).

## 17. Problemas técnicos del entorno

| Problema | Diagnóstico | Estado |
|---|---|---|
| tqdm + colorama en Python 3.14 | Falla al renderizar la barra de progreso | Resuelto con `src/progress.py` |
| Corrupción tras ~1620 iteraciones | Fallos espurios en corridas largas; los casos fallidos funcionan al reprocesarlos aislados | Mitigado con lotes en procesos frescos |
| torch + multiprocessing de TLS | Cargar PyTorch antes de TLS rompe el spawn en Windows (`PermissionError` WinError 5) | Resuelto separando en dos fases |
| Workers zombie de TLS | Al interrumpir TLS, sus hijos quedan huérfanos e inmatables | Requiere reinicio del equipo. **En Linux no ocurre** (verificado en WSL) |
| Python 3.14 usa `spawn` también en Linux | Requiere el guard `if __name__ == "__main__"` en ambos sistemas | Conocido |
| Productos HLSP/IRIS en MAST | `lightkurve` no los lee; al fallar uno se pierde la estrella. Afecta a 9 | Identificado, sin corregir |
| OneDrive renombra archivos en conflicto | Añade el nombre del equipo (`labels_positive-matiah.csv`), Git los ve como borrados | Detectado y restaurado |

---

# PARTE IV — CONVENCIONES

## 18. Cómo trabajar en este proyecto

**Las decisiones son del usuario.** Ante cualquier punto de decisión —elegir
entre enfoques, cambiar el alcance, lanzar un proceso largo, fijar parámetros no
triviales— se pregunta primero y se espera respuesta. Leer archivos, revisar
estado y diagnosticar no requiere preguntar.

**Soluciones de fondo, no parches.** Se rechazan los band-aids que no generalizan;
se prefieren correcciones que ataquen la causa raíz.

**Verificar empíricamente antes de afirmar.** Las auditorías deben comprobar los
ítems existentes con mediciones, no solo enumerar mejoras nuevas.

**Procesos largos supervisados.** Se lanzan como tareas de la sesión, no
desacoplados, para poder detectar fallos. Permiso permanente para desactivar la
suspensión de Windows en corridas de 3 h o más, restaurándola al terminar.

**Documentar lo descartado.** La bitácora registra las ideas abandonadas con su
justificación, para no repetir experimentos fallidos.

## 19. Documentos del proyecto

| Documento | Contenido |
|---|---|
| `tesisNNexo/CONTEXTO.md` | Este archivo |
| `tesisNNexo/docs/estructura_repositorio.docx` | Estructura del repositorio, regenerable |
| `tesisNNexo/docs/hoja_de_ruta.docx` | Orden de acción, dependencias y decisiones pendientes |
| `tesisNNexo/docs/anatomia_vetters.html` | Análisis a fondo de Hernàndez-Carnerero et al. (2025) y atlas comparado de las cinco arquitecturas. **No versionado** (regla explícita en `.gitignore`); publicado además como artefacto en claude.ai |
| `NewWorlds/docs/tesis_newworlds.docx` | Documento tipo tesis de NewWorlds, 9 capítulos |
| `NewWorlds/docs/bitacora_newworlds.docx` | Bitácora cronológica, 8 entradas |
| `NewWorlds/docs/analisis_hernandez_carnerero_2025.md` | Análisis detallado del antecedente crítico |
| `NewWorlds/docs/propuesta_tesis.txt` | La propuesta inscrita, texto plano |

Todos los `.docx` tienen su generador en Python o JavaScript junto a ellos: se
regeneran, no se editan a mano.

## 20. Referencias bibliográficas

- Shallue & Vanderburg (2018), *Identifying Exoplanets with Deep Learning*, AJ 155, 94.
- Yu et al. (2019), AstroNet-Triage para TESS.
- Tey et al. (2023), AstroNet-Triage-v2.
- Valizadegan et al. (2022), *ExoMiner*, ApJ 926, 120.
- Valizadegan et al. (2026), *ExoMiner++*, AJ.
- ExoMiner++ 2.0 (2026), arXiv:2601.14877.
- **Hernàndez-Carnerero, Sànchez-Marrè & Morales (2025)**, *Additive Attention for
  Vetting Transiting Exoplanet Candidates*, AJ 170, 21. DOI 10.3847/1538-3881/add2f1.
- Thomas et al. (2025), arXiv:2509.04793.
- DART-Vetter (2025), arXiv:2506.05556.
- WATSON-Net (2025), arXiv:2511.08768.
- ExoNet (2026), arXiv:2604.15560.
- ExoVeil (2026), arXiv:2606.02778.
- Salinas et al. (2025), MNRAS 538, 2031.
- RAVEN (2025), arXiv:2509.17645.
- Twicken et al. (2016), *DR25 Transiting Planet Search*, AJ 152, 158.
- Jenkins et al. (2010), *Overview of the Kepler Science Processing Pipeline*.
- Kovács et al. (2002), BLS. Hippke & Heller (2019), TLS. Kreidberg (2015), batman.
- Berger et al. (2020), catálogo Gaia-Kepler, AJ 159, 280.
- Slawson et al. (2011), catálogo de binarias eclipsantes, AJ 142, 160.
