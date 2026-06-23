# Índice de Sensibilidad Temporal (TSI) — implementación

Este repositorio es la **implementación ejecutable de la propuesta descrita en
`proposal.tex`** (Sec. *Índice de Sensibilidad Temporal*). Los dos notebooks
realizan, paso a paso, la metodología del documento LaTeX; el paquete `src/`
contiene la biblioteca importable que esos notebooks orquestan.

El TSI implementado es la versión **payoff** (ganancia de información adicional),
**no** una métrica de dispersión. Si una fórmula del código y `proposal.tex` no
coinciden, el documento es la fuente de verdad.

Este README explica **cómo** el código materializa cada parte de la propuesta y
**por qué** se tomaron las decisiones de implementación que no son evidentes a
partir de las ecuaciones. Para la derivación y la justificación teórica de la
metodología, leer `proposal.tex`.

## Contenido del repositorio

```
.
├── proposal.tex                 # La propuesta (fuente de verdad del método)
├── 01_feature_extraction.ipynb  # Extracción de features multi-scale (Colab)
├── 02_tsi_and_fusion.ipynb      # TSI + fusión + validación estadística (Colab)
├── project_overview.html        # Resumen visual del proyecto
└── src/                          # Biblioteca importada por los notebooks
    ├── features.py        # extracción multi-scale + slicing del vector de 192-d
    ├── data_loader.py     # loaders GTZAN / FMA-small / MTAT / IRMAS
    ├── evaluation.py      # G = 1 − L/L_chance, log-loss, base rate, ECE
    ├── tsi.py             # k* anidado, payoff, compuerta τ, IC bootstrap, TSI_rel
    ├── fusion.py          # las 5 estrategias de fusión (pesos LF aprendidos)
    ├── classifiers.py     # XGBoost, RF, SVM, MLP (calibrados) + wrapper multilabel
    ├── stats.py           # Friedman/Nemenyi, Wilcoxon+Bonferroni, Cliff, Spearman
    ├── importance.py      # PI / MDI (análisis corroborativo, no gobierna la fusión)
    ├── checkpoint.py      # reanudación a prueba de caídas (resume por unidad)
    ├── progress.py        # barras de progreso (tqdm)
    └── extract_worker.py  # worker opcional de extracción en paralelo
```

Los notebooks están escritos para **Google Colab + Drive**: montan Drive, clonan
el repositorio y hacen `from src.X import …`. Los resultados (`tsi_results.json`,
`experiment_results.json`) y las features extraídas (`.npy`) se escriben en Drive
en tiempo de ejecución; **no forman parte del repositorio**.

## Cómo ejecutar

Ambos notebooks (1) montan Drive, (2) clonan el repo, (3) insertan su ruta en
`sys.path` e importan desde `src`. Las rutas de Drive
(`DRIVE_ROOT = /content/drive/MyDrive/tsi_experiments`, con subcarpetas
`data/`, `features/`, `results/`) son literales del entorno Colab.

1. **`01_feature_extraction.ipynb`** — extrae los 7 descriptores a 3 escalas y
   guarda los `.npy` por dataset. Es **idempotente**: salta cualquier dataset cuyas
   features ya existan en Drive, de modo que re-ejecutarlo no recalcula lo ya hecho.
2. **`02_tsi_and_fusion.ipynb`** — carga las features cacheadas y corre el análisis
   completo: TSI por descriptor (k\* anidado, compuerta τ, IC bootstrap del payoff,
   matriz de ganancia 7×3), las 5 estrategias de fusión, la validación estadística
   y el análisis de importancia. **El orden de las celdas importa**: cada sección
   consume los resultados en memoria de la anterior (`tsi_results`, `fold_gains`,
   `experiment_results`).

> Las etapas pesadas hacen *checkpoint* después de cada unidad de trabajo y se
> reanudan desde Drive, así que una sesión de Colab interrumpida se retoma
> volviendo a ejecutar la misma celda (ver §«Reanudación»).

### Desarrollo local

Los módulos de análisis (`tsi`, `fusion`, `evaluation`, `stats`, `importance`)
**no requieren `librosa` ni `torch`**: ambas dependencias se importan de forma
diferida y solo se necesitan para la extracción de audio (notebook 01) y el MLP.
Esto permite importar y probar las funciones puras de estadística sobre datos
sintéticos sin Drive ni GPU. No hay `requirements.txt`; las celdas de *setup* de
los notebooks instalan las dependencias del entorno Colab.

## De la propuesta al código

### 1. Features multi-scale y el vector de 192 dimensiones (`features.py`)

Cada pista se procesa a tres escalas temporales —corta (200 ms), media (2 s) y
larga (5 s)— ancladas en principios psicoacústicos (ver `proposal.tex`). En cada
escala se hace una **doble agregación media+desviación**:

1. Dentro de cada ventana de análisis se agregan los 48 features por *frame* →
   `2 × 48 = 96` dimensiones por ventana.
2. Entre ventanas se vuelve a agregar media+desviación → `2 × 96 = 192`
   dimensiones por pista y escala.

El resultado es un vector de **192-d por escala** con esta disposición exacta:

```
[ mean(window_means)·48 | mean(window_stds)·48 | std(window_means)·48 | std(window_stds)·48 ]
```

Dentro de cada bloque de 48, los 7 descriptores siguen el orden de `FEATURE_DIMS`
(`mfcc 20, chroma 12, spectral_centroid 1, spectral_contrast 7, spectral_rolloff 1,
zcr 1, tonnetz 6`). **Consecuencia clave de implementación**: un descriptor ocupa
*la misma posición relativa en los 4 bloques*, por lo que sus columnas son
`4 × dim` (MFCC = 80, ZCR = 4). Por eso el código nunca codifica desplazamientos a
mano: usa `features.extract_descriptor(matrix_192, name)` y
`features.descriptor_slices()`, las **únicas** funciones que conocen este layout.
Centralizar el *slicing* evita que el TSI, la fusión y el análisis de importancia
desarrollen nociones divergentes de qué columnas son de cada descriptor.

**Las features se guardan sin estandarizar (raw).** La estandarización z-score se
hace *por fold*, ajustada solo sobre el conjunto de entrenamiento, dentro de los
wrappers de clasificador. Hornear el z-score en los `.npy` filtraría estadísticas
del test entre folds y rompería la validación cruzada.

### 2. Ganancia de información normalizada G (`evaluation.py`)

```
G(f, k) = 1 − L(f, k) / L_chance
```

`L(f,k)` es la *log-loss* de un clasificador **calibrado** entrenado solo con el
descriptor `f` a la escala `k`; `L_chance` es la log-loss del predictor *base rate*
(frecuencias de clase del entrenamiento). Detalles de implementación que reflejan
decisiones de la propuesta:

- `L_chance` se evalúa **sobre el mismo fold de evaluación** que `L(f,k)`, no con
  la forma cerrada `−Σ p_c log p_c`. Así G queda correctamente acotado aunque la
  distribución del fold de evaluación difiera levemente de la de entrenamiento.
- **Multilabel (MTAT)**: el base rate es la prevalencia por *tag* `π_t`, recortada
  fuera de 0/1 (`PREVALENCE_EPS`) para que un tag ausente o saturado en un fold no
  haga divergir la entropía binaria.
- G vive en `(−∞, 1]`. Una calibración imperfecta puede dar `G < 0`. El piso en 0
  es **solo convención de reporte** (`truncate_gain`): la selección de k\*, los IC
  y la compuerta operan sobre el **G crudo**; el truncado se aplica únicamente para
  mostrar matrices/celdas.

### 3. La definición única de k\* (`tsi.select_k_star`)

`k*(f) = argmax_k G(f,k)`, con desempate determinista según `SCALE_ORDER`. Esta es
**la única función en todo el código que elige la escala óptima**, y el punto del
TSI, su IC bootstrap, la compuerta τ y las 5 estrategias de fusión la reutilizan
sin excepción. Es el contrato central de la propuesta: una segunda noción de k\*
introduciría fuga de información entre el diagnóstico y la fusión.

**Selección anidada (nested).** k\* se elige sobre *folds internos* del
entrenamiento y se evalúa sobre el *fold externo* retenido. Por eso el driver
produce, por descriptor y fold externo, un registro
`{'inner': {escala: G}, 'outer': {escala: G}}`: `inner` solo selecciona k\*,
`outer` lo puntúa. Seleccionar sobre las ganancias `outer` sería el camino
*in-sample* optimista (*winner's curse*), que el código calcula aparte como
`payoff_insample` y reporta su diferencia con el anidado como `residual_optimism`,
un diagnóstico de honestidad del estimador.

### 4. TSI, compuerta τ y explotabilidad (`tsi.py`)

```
TSI(f) = [ G(f,k*) − G(f,k̄) ] · 1[ G(f,k*) > τ ]      con k̄ = media (2 s)
```

- El **baseline canónico es la escala media** (`BASELINE = "medium"`), porque la
  convención de 2 s es justamente la práctica que el TSI cuestiona. Como única
  robustez se reporta el TSI contra la media *leave-one-out* (excluyendo k\* para
  no correlacionar baseline y numerador) y se verifica que el *ranking* de
  descriptores se mantenga.
- La **compuerta τ se calibra por tarea** y debe incorporar el sesgo de
  maximización. `permutation_null_kstar_gains` genera la nula permutando etiquetas
  y **re-seleccionando el argmax dentro de cada réplica**; τ es el borde superior
  del IC 95 % de esa nula (`gate_threshold`). Recomputar el argmax por réplica
  sobre las ganancias por fold hace a τ, si acaso, ligeramente conservador —sesgo
  en la dirección segura.
- Un descriptor es **temporalmente explotable** (`apply_gate`) si y solo si el
  límite inferior del IC bootstrap del payoff `> 0` **y** `G(f,k*) > τ`. Esta
  etiqueta —no la mera significancia de Friedman— es el resultado central.
- `TSI_rel` (métrica *secundaria*) se calcula sobre G truncado a 0 en numerador y
  denominador y se recorta a [0,1], porque es numéricamente inestable cuando
  `G(f,k*)` es pequeño; solo se reporta para descriptores que pasan la compuerta y
  siempre con su IC bootstrap.

### 5. Las 5 estrategias de fusión (`fusion.py`)

`single-scale`, `early` (concat de 3 escalas → 576-d), `late_uniform` (promedio
1/3), `tsi_guided` (cada descriptor en su k\* → 192-d) y `tsi_weighted_lf`.

Decisión de implementación importante: **los pesos de la late fusion se
APRENDEN**, no se derivan del TSI. `learn_late_fusion_weights` resuelve
`min_w L(Σ w_k p_k)` con `w_k ≥ 0, Σ w_k = 1` (SLSQP sobre el símplex), porque el
TSI mide *payoff univariado* mientras que `p_k` resume todos los descriptores
conjuntamente; usar el TSI como peso de decisión confundiría discriminabilidad
univariada con calidad multivariada. El TSI interviene a lo sumo como **prior de
inicialización** (`tsi_prior_weights`). Como referencias se reportan la LF con
pesos aprendidos *sin* prior (cota superior) y la LF uniforme (cota inferior). La
*multiplicación* de pesos por TSI del método antiguo está deliberadamente ausente.

`tsi_guided` opera por **selección** de escala con peso unitario, no por
ponderación: así la estandarización z-score no cancela factores constantes y los
clasificadores de árboles (invariantes al escalado monótono) no ignoran el peso.

### 6. Clasificadores y por qué se calibran (`classifiers.py`)

La calibración es **indispensable** para que G sea interpretable como información.
Por eso cada wrapper calibra por defecto: XGBoost y RF con `CalibratedClassifierCV`
(sigmoide, 3 folds), SVM con escalado de Platt (`probability=True`), MLP con
*temperature scaling* ajustado en validación.

Particularidades de implementación que materializan el protocolo de la propuesta
(centralizadas en `make_clf_factory`, donde se inyectan los *knobs* por dataset):

- **SVM + MTAT**: submuestreo del 50 % del entrenamiento aplicado **solo** a la
  representación *early fusion* de 576-d (`_should_subsample` lo condiciona a
  `X.shape[1] == EARLY_FUSION_DIM`); los ajustes de menor dimensión —TSI por
  descriptor (`4×dim`) y escala única (192-d)— usan todo el entrenamiento.
- **MLP + MTAT**: *weighted binary cross-entropy* con `pos_weight` por tag inverso
  a su frecuencia (`auto_class_weights=True`), calculado por fold solo con las
  etiquetas de entrenamiento.
- **MLP sin validación explícita**: cuando el driver llama `fit(X, y)` sin set de
  validación, el MLP se reserva internamente un 15 % para *early stopping* y
  *temperature scaling*; de lo contrario la temperatura quedaría en 1.0 y las
  probabilidades sin calibrar.
- **Espacio de clases global**: si un subconjunto de entrenamiento no cubre todas
  las clases (p. ej. la partición oficial de IRMAS), los wrappers reexpanden
  `predict_proba` al ancho global `n_classes` (`_dense_relabel`/`_expand_proba`).
  XGBoost además exige etiquetas contiguas `0..k-1`, que se reetiquetan al vuelo.
- **Backend de RF**: usa cuML (GPU) si está disponible, con un wrapper que convierte
  las salidas a numpy; si no, sklearn. Mismos 500 árboles / profundidad 30 en ambos.
  RF/XGB/MLP exponen `.hyperparams` (y RF `.backend`) para reproducibilidad.
- **Multilabel con árboles/SVM**: `MultiLabelWrapper` entrena un clasificador
  binario calibrado por tag; el MLP maneja multilabel de forma nativa.

### 7. Validación estadística (`stats.py`)

Dos niveles, como en la propuesta:

- **Por descriptor**: Friedman omnibus sobre `G(f,s), G(f,m), G(f,l)` fold a fold
  (+ Nemenyi) responde «¿difieren las escalas?». Responde una pregunta **distinta**
  de la explotabilidad, que la gobierna el payoff+compuerta de `tsi.py`.
- **Entre estrategias**: Wilcoxon pareado por fold sobre las 5 estrategias con
  corrección de Bonferroni para `C(5,2)=10` comparaciones (`α_corr = 0.005`),
  tamaño de efecto con delta de Cliff.
- **Consistencia**: Spearman ρ (con IC bootstrap) entre *rankings* de descriptores
  —no entre valores crudos de G, que no son conmensurables entre tareas con techos
  efectivos de G distintos.

La comparación antigua «Wilcoxon mejor-vs-peor» (`G(f,k*)` contra `G(f,k_min)`)
está deliberadamente ausente: es el test con sesgo de selección que la propuesta
rechaza a favor de Friedman sobre las tres escalas.

### 8. Análisis de importancia (`importance.py`)

Produce una matriz de importancia 7×3 (PI como método principal, MDI secundario,
agregación por escala con IC bootstrap). Es **corroborativo**: complementa la
matriz de *ganancia* univariada pero **no gobierna** las estrategias guiadas por
TSI, que se rigen por k\* y el payoff de la matriz de ganancia.

## El caso IRMAS (K = 2)

Los fragmentos de IRMAS duran 3 s, así que la escala larga (5 s) colapsa a la
duración del clip y deja de ser independiente. El análisis es efectivamente de
**dos escalas**. El mismo código lo soporta pasando un `scales` de longitud 2: la
prueba de Friedman degenera a Wilcoxon de rangos con signo (`scale_difference_test`
se ramifica según la longitud), el baseline sigue siendo la media y el TSI mide
sensibilidad **direccional** hacia la escala corta (`TSI > 0` solo si `k* = corta`).
La columna larga de la matriz de ganancia se omite para este dataset.

## Reanudación a prueba de caídas (`checkpoint.py`)

El barrido entrena decenas de miles de clasificadores calibrados por dataset (p.
ej. GTZAN: ~42 k ajustes en el cómputo de ganancias y ~52 k en la nula de
permutación), y una sesión de Colab puede morir en cualquier momento. Por eso los
drivers persisten su progreso *a medida que avanzan* y se reanudan desde disco.
Reglas de implementación:

- Un checkpoint es JSON `{"meta": {...}, "data": {...}}` con escritura **atómica**
  (`*.tmp` + `os.replace`), de modo que una caída a mitad de escritura no corrompe
  el archivo previo.
- `meta` es una **firma de configuración** (seed, escalas, nº de folds, …): el
  driver solo reutiliza `data` cuando `meta` coincide exactamente. **Cambiar
  cualquier knob de `meta` invalida la caché y fuerza un recálculo completo** —por
  eso agregar un campo a `meta` es un cambio que rompe los checkpoints existentes.
- El *seeding* es por unidad (`seed + fold_i`, `RandomState(seed + r)`), así una
  unidad reanudada es **idéntica bit a bit** a una corrida desde cero,
  independientemente de cuántas se hayan completado antes de la caída.
- Todos los helpers son **no-op cuando `path is None`**, dejando el comportamiento
  byte-idéntico al de antes del checkpoint (el camino de las pruebas sintéticas).

## Notas de reproducibilidad

- El TSI usa **validación cruzada en todos los datasets** por necesidad: la
  compuerta τ (nula de permutación), Friedman y el IC bootstrap del payoff
  requieren múltiples folds. GTZAN usa CV estratificada repetida 5×10; los datasets
  con partición oficial usan K-fold estratificado para ese propósito y,
  adicionalmente, honran la partición oficial para el punto de fusión final.
- La **calibración se reporta**: el ECE se promedia sobre los folds externos y la
  curva de confiabilidad agrupada se persiste por (dataset, clasificador).
- El notebook escribe `run_config.json` con los knobs de la corrida, el esquema de
  folds por dataset, el backend de RF efectivamente usado y los hiperparámetros de
  XGBoost (`n_estimators=500, max_depth=6, learning_rate=0.1`), que la propuesta
  deja sin fijar.
