# Pipeline reproducible

Usa una copia de trabajo autorizada con Python 3.12 y las versiones de `requirements.txt`. Instala las dependencias en un entorno virtual desde la raíz. En Biowulf usa el Python disponible que pueda reproducir las versiones verificadas, y registra cualquier diferencia antes de publicar. Para una ejecución sin pantalla se puede exportar `MPLBACKEND=Agg`.

## Fuentes congeladas

| Ruta relativa a la copia | Contenido |
| --- | --- |
| `data_raw/CTDB Data Download 11D.xlsx`, `data_raw/CTDB Data Download 15D.xlsx` | Exportaciones CTDB con dos filas de encabezado. 01 admite las variantes históricas de nombre registradas en su código. |
| `data_raw/BTRIS/11D/`, `data_raw/BTRIS/15D/` | Extractos CSV autorizados, incluidos `Lab*.csv` y los originales de `Medication288444-1.csv` y `Medication288476-1.csv`. |
| `data_raw/unique_OrderSets.csv` | Encabezado `Order Name`. El paso 19 admite alternativa XLSX o CLI. |
| `btris_lab_rule_families.xlsx` | Hoja `Lab rule map` con `Order Name`, `Cluster Name` y `Suggested Rule Family`. |
| `data_intermediate/BTRIS/20_lab_order_cluster_reference.csv` | Referencia autorizada de 256 pares exactos, con anotaciones de analito, familia y rol cuando proceda. |

Conserva una copia inmutable y hashes de estas fuentes. Trabaja con directorios de salida nuevos o aislados. El paso 20c escribe sobre **los intermedios filtrados** y no debe apuntar al directorio raw. Usa la misma estructura de rutas en la copia para que las CLI de los productores resuelvan los mismos defaults.

## Nomenclatura de laboratorios (fase 1)

El paso 19 interpreta las alternativas explícitas separadas por `|` en la
columna `Order Name`; deduplica las entradas para comparar sin modificar el
catálogo fuente. Los pasos 20c y 20 comparten los aliases explícitos revisados
de orden y cluster. El paso 20c conserva prioridad de la regla de la orden
original y usa la regla de su alias únicamente si no existe coincidencia
original. Las colisiones de claves de reglas tras corregir el nombre de
cluster se rechazan. No se infieren equivalencias por similitud ni se cambian
las familias de reglas o los valores originales.

La referencia sigue exigiendo 256 pares; las dos alternativas de vitamina D
pueden llegar al paso 20 aun si no tienen regla en 20c. Un registro sin regla
permanece identificado como `NO_RULE`. No se añade una regla clínica ni se
amplía la referencia en esta fase. Los catálogos congelados no requieren ser
reescritos para aplicar estas correcciones.

## Recuperación de componentes existentes (fase 2)

La lista `RECOVERY_PAIRS` de `src/btris_lab_harmonization.py` permite
admitir pares alternativos explícitos de orden/componente y unidades
observadas compatibles con el par de destino. El destino debe pertenecer al
catálogo de órdenes vigente para que el paso 19 recupere una fila. No se
admiten paneles completos por similitud de nombre. El paso 20c mantiene la
precedencia de reglas originales y solo permite el respaldo CONTINUOUS_RANGE
para estos pares; interpreta el intervalo de la propia observación. El paso
20 conserva nombres y unidades originales y asigna el analito del par
canónico existente con `explicit_alias`.

La referencia de 256 pares, los roles analíticos y las ventanas temporales no
cambian. Se posponen ensayos especiales, serología histórica, unidades no
revisadas y componentes sin uso analítico. Antes de regenerar 20b, comparar
los conteos por protocolo, los aliases, la cobertura y la validez de los
resultados con la publicación anterior. El mismo mecanismo se aplica a la
población de comparadores mediante su ejecución independiente de 19/20c/20.

## Orden canónico

`python src/00_super_main.py --list-steps` imprime el plan. `python src/00_super_main.py` lo ejecuta con el mismo intérprete y se detiene al primer error.

| Paso | Razón y salida usada |
| --- | --- |
| 01 | Normaliza CTDB, asigna linaje, aplica correcciones manuales locales y luego deriva fechas y etiquetas de intervalo. |
| 04 | Deduplica dentro de protocolo. Lee los dos productos de 01. |
| 05 | Publica `visits_long` desde `deduped_visits`. |
| 09 → 09b | Genera el colapso por intervalo y armoniza ESSDAI por la ruta anterior de 00. Preserva el archivo requerido por el importador y auditorías históricas de obj1. |
| 08c | Asigna filas, construye el mapa y el manifiesto y conserva procedencia. |
| 09c | Colapsa por episodio con el mapa y manifiesto. Escribe la tabla y los conflictos que requiere 09d. El colapso por intervalo solo alimenta un resumen comparativo. |
| 09d | Finaliza los episodios con las reglas vigentes de precedencia, conflictos, ESSDAI y serología. |
| 10 | Deriva baseline y elegibilidad a partir del resultado de 09d. El CSV de comparación alimenta al paso 11. |
| 11 | Valida el merge, las claves, la cardinalidad y el baseline. Publica las espinas. |
| 19 → 20c | Filtra BTRIS por la cohorte del spine y armoniza archivos de laboratorio filtrados según sus reglas. Los CSV de medicamentos se conservan como fuente documental para obj1. |
| 20 → 20b | Asocia mediciones con contexto clínico y deriva perfiles de laboratorio basales. Step 20 exige 256 pares únicos. Step 20b genera QC y devuelve un fallo si hay violaciones bloqueantes. |

Para ejecutar un productor con sus rutas habituales, usa `python src/<script>.py` desde la raíz de la copia autorizada. Sus resultados están en `outputs/<categoría>/<script>/` y el log del intento actual en `outputs/logs/<script>/execution.log`. 01, 04, 05 y 09 publican cada uno su `eda_summary.xlsx`. 05 conserva `patient_master` y el boxplot. Consulta [el mapa por productor](output_reorganization.md#mapa-de-rutas).

09d lee `outputs/qc/09c_clinical_episode_collapse/09c_episode_variable_conflicts.csv` y 11 lee `outputs/qc/10_clinical_baseline_qc/10_clinical_baseline_comparison.csv`. Si falta una entrada, ejecuta su productor o indica explícitamente un archivo de prueba mediante la CLI.

11 Codebook conserva su CLI independiente. Requiere el snapshot histórico y el codebook correspondiente. Sus candidatos CSV y Parquet están bajo `outputs/qc/11_codebook_value_audit/` y la CLI rechaza destinos que apunten a los dos archivos públicos de 09b.

## Correcciones manuales de datos fuente

El paso 01 lee opcionalmente `data_raw/manual_corrections.local.json` después de
estandarizar los encabezados y asignar el linaje, antes de derivar fechas,
renombrar intervalos 15D, deduplicar y construir episodios. Los Excel originales
no se escriben. Copia `docs/manual_corrections.example.json` a la ruta local y
reemplaza los ejemplos por los valores originales revisados; el archivo local
está excluido de Git y debe mantenerse en el entorno autorizado.

La combinación de `ids__patient_record_number`, `ids__interval_name` e
`ids__visit_date` debe identificar exactamente una fila por fecha en el
conjunto de ambos protocolos, salvo autorización explícita con
`apply_to_all_matches: true` (booleano JSON). Este último campo admite una fecha YYYY-MM-DD
como string o una lista no vacía de fechas distintas en ese mismo formato.
Cada fila autorizada recibe el mismo `correct_value` y se audita por separado.
Una fecha sin coincidencias, múltiples coincidencias sin autorización o un
destino repetido entre entradas rechazan todo el lote. Por defecto,
`apply_to_all_matches` es false; usar true solo tras revisar que el mismo
valor es correcto para todas las filas coincidentes. El resumen distingue entradas JSON de celdas solicitadas. Usa el identificador textual tal como queda en
ingest, preservando ceros iniciales, y el intervalo anterior al renombrado de
15D. Los selectores de todas las correcciones se resuelven contra los datos
sin editar. `variable_to_fix` debe ser un campo fuente existente, no un
nombre derivado de obj1. El identificador de paciente no se puede modificar.
`correct_value` acepta un escalar JSON o null; `reason` es opcional.
No se inventan componentes clínicos ni se fuerzan valores derivados.

Un JSON ausente o vacío conserva el comportamiento habitual. Una coincidencia
ausente o ambigua sin autorización, un campo inválido o un destino duplicado abortan el paso
antes de publicar los dos conjuntos enriquecidos. El QC privado
`outputs/qc/01_ingest/manual_corrections_audit.csv` registra linaje, valores
anterior/nuevo y motivo. Se sustituye por el lote actual (vacío si se retiran
todas las correcciones); no se imprime información individual en el log.
Mantén este archivo y el JSON fuera de Git y de cualquier exportación
compartida. Ejecuta `src/00_super_main.py` para propagar los cambios y
regenera posteriormente los productos dependientes de obj1.

## Entrega y control

Verifica todo el pipeline y sus informes antes de ofrecer las salidas a obj1. 20b evalúa su QC bloqueante antes de publicar los Parquet. Ante un fallo escribe `failed_qc.csv` y el log registra `FAILED`. 19 y 20c preparan y verifican sus salidas relacionadas antes de reemplazarlas. Cuando falla el orquestador, sus etapas anteriores pueden haber publicado archivos del nuevo intento. Consulta las etapas completadas y omitidas en `outputs/logs/00_super_main/execution.log` antes de interpretar las salidas. Compara esquemas, hashes, cardinalidad, claves, fechas, nulos y valores en la copia aislada antes de sincronizar. El Step 00 de obj1 copia la espina y registra su procedencia. Sus pasos 01 y 08 leen los productos complementarios directamente. Para el legado, revisa el contrato y el origen del snapshot antes de sincronizar o reconstruirlo.

Ejecuta los tests sintéticos con `python -m pytest`. Consulta la [validación de reorganización](output_reorganization.md#validación-sintética) y la [evidencia histórica de limpieza](cleanup_validation.md).

### Reproducir sin escribir sobre una publicación

Desde una copia aislada que contenga las fuentes autorizadas en las rutas anteriores y un entorno virtual activado, usa `PYTHONHASHSEED=0 MPLBACKEND=Agg python src/00_super_main.py`. Aplica la misma semilla a la referencia. Este ajuste permite una comparación controlada del orden de columnas de 09c. Antes de una publicación, confirma el orden contractual contra el snapshot autorizado y revisa el resultado de la comparación por contenido. El paso 11 lee los IDs de comparación basal como texto y asigna `False` a la bandera de baseline si el episodio basal está ausente.

## Recuperación inmunológica revisada (fase 2B.1)

Se mantienen los 256 pares de referencia y las ventanas clínicas. La selección
adicional exige orden, observación, cluster y unidad explícitos, más un tipo
de resultado compatible. Los componentes cuantitativos son C3/C4 y las
fracciones activas de electroforesis/inmunofijación, inmunoglobulinas y
proteínas totales con su cluster específico. No se recupera la albúmina
electroforética porque su par aún figura como no utilizado; tampoco M-spike
ni interpretaciones textuales, ANA histórico, títulos de RF o crioglobulinas
IFE. Los valores sin rango no adquieren una clasificación por referencia.

En fase 2B.1, en SSA, SSB, Sm y RNP se recuperaron únicamente tokens explícitos de positivo,
negativo o indeterminado; no se interpretan valores numéricos históricos en
EU ni se infiere el anticuerpo a partir del ENA Screen. Se excluyen las
observaciones de RNP del panel histórico que no identifican inequívocamente
el anticuerpo individual. La asignación de serología histórica es por
identidad del anticuerpo y estado cualitativo, no una demostración de
equivalencia de métodos/isotipos o escalas. En 20c la regla es
CATEGORICAL_BINARY para esos resultados, nunca el umbral del ensayo destino.
El producto de 20 conserva los campos existentes; para los registros de
fase 2B agrega procedencia en phase2b_recovery_rule,
observation_name_original, result_raw_original y unit_original. La unidad
analítica de un resultado cualitativo recuperado queda nula para no inducir
conflictos multiescala en consumidores cuantitativos; la unidad original
permanece documentada. Las unidades cuantitativas MG/DL y G/DL recuperadas se
normalizan en 20 sin transformar el valor. Los registros anteriores no
cambian de interpretación ni unidad por esta regla.

Validar primero 19 -> 20c -> 20 sobre salidas aisladas; comparar filas,
semántica, valores, cobertura, cohortes y cambios de vínculo temporal.
No regenerar 20b ni consumidores hasta revisar el QC del nuevo producto.
La ausencia de rango, método e isotipo explícito limita la interpretación
de resultados históricos y debe mantenerse documentada.

### Fase 2B.2: recuperación histórica y trazabilidad

La regla compartida de 19, 20c y 20 incorpora exclusivamente las combinaciones
revisadas de orden, observación, cluster, unidad y, cuando aplica, referencia:

- `SCRN NEG` se interpreta como negativo solo para las cuatro órdenes
  individuales ANTI-RNP, ANTI-SM, ANTI-SSA y ANTI-SSB con unidad vacía y
  observación homónima; no se agrega como un token global.
- ANA Screen histórico con EU y rango 0–0.9: se conserva el resultado numérico
  exacto o censurado sin inferir positividad a partir del intervalo bilateral.
  Un negativo explícito se conserva como categoría.
- Anti-JO-1 Antibody, Jo 1 Ab, IgG, U y referencia <1 con etiqueta negativa:
  se conserva la evidencia numérica/censurada y se reutiliza el marco de
  interpretación del ensayo destino, sin imputar el límite.
- Para SSA, SSB y Sm del panel histórico Anti-RNP,SM,SSA,SSB, únicamente
  con los nombres y clusters exactos revisados, EU y referencia 0–19,
  se deriva el estado <20 negativo, 20–25 indeterminado, >25 positivo.
  Un intervalo censurado debe estar completamente dentro de una categoría
  para recibir un estado definitivo; de lo contrario es indeterminado.
  No se aplica este umbral al ANA, RNP, otros paneles o unidades.

La regla EU es una adjudicación analítica **inferida de la literatura**, no
una confirmación del kit histórico ni una equivalencia de isotipos/métodos.
Burbelo et al. (2009), [doi:10.1080/08916930902911738](https://doi.org/10.1080/08916930902911738),
documenta 0–19 EU para SSA/SSB; la tabla de interpretación
[Bio-Rad Q-754 ENA Plus Screen](https://www.bio-rad.com/webroot/web/pdf/cdg/literature/Q-754_ENA_Screen.pdf)
documenta la zona limítrofe 20–25 EU, pero corresponde a un ensayo de screening,
no a una identificación del kit de cada registro histórico. La aplicación a
SSA/SSB/Sm es una decisión de investigación conservadora revisable. No usar
como diagnóstico clínico. El campo `phase2b_recovery_rule=HISTORICAL_ENA_EU`
identifica estos estados y permite excluirlos en una sensibilidad. No se
fusionan valores EU con U: se conserva el valor y operador original en
`result_raw_original`, y la unidad original en `unit_original` (la unidad y
el valor numérico analíticos de la categoría quedan nulos).

El QC agregado `20_lab_recovery_evidence_qc.csv` permite auditar cada fuente,
analito, regla y perfil sin exportar resultados individuales. Verificar en
una copia aislada los 249251 registros previos sin cambios, la admisión
estimada de hasta 1171 registros adicionales (471 revisados y 700 candidatos
EU), los estados inferidos, el número de pacientes y el enlace temporal.
No publicar ni regenerar 20b antes de revisar esta comparación.
Continúan fuera las interpretaciones IFE, M-spike, títulos/patrones no
documentados, ENA Screen separado, RNP ambiguo y textos no adjudicados.

### Cross-protocol laboratory reconciliation (Step 20)

The filtered and harmonized CSVs remain unmodified. Step 20 reconciles
11D/15D observations before semantic annotation and episode matching. Matching
requires original patient, order ID, order and observation names, cluster,
collection/specimen datetime (not date alone), original observation value and
the current observation value. All available clinical source columns (including
units, reference ranges, comments, notes, status, assay, observation ID when
available and other clinical metadata) must agree exactly, as must the
clinical column schema and every normalized clinical field. No fuzzy matching
or within-protocol deduplication is performed. Missing required evidence and
discordant pairs remain separate.

Pair multiplicities are reconciled one-to-one. For each confirmed pair, the
11D record is the deterministic representative (not a preference for a more
valid assay). Existing scalar `source_protocol` and `source_file` retain their
meaning for the representative. `source_protocols` records both memberships
(`11D|15D`), `duplicate_source_file` records the second source, and
`source_record_count` is 2 for a pair and 1 otherwise. Unpaired rows retain
their original source. Sum of source record counts equals the input row count.
The patient set is unchanged. Source-schema QC still describes the original
inputs; analytic counts describe the reconciled observations.

The aggregate `20_cross_protocol_deduplication_qc.csv` reports input and
eligible counts, exact source pairs, normalized disagreements, confirmed pairs,
patients and output counts. Identity keys, original results and patient
identifiers are not exported by this reconciliation QC. The observed overlap
is not a predetermined removal target. Validate on isolated outputs by
re-expanding each confirmed pair using its second source and comparing the
complete historical row multiset before replacing the canonical dataset.
Review Step 20b again after acceptance; no baseline selection logic changes
are included here.
