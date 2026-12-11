# Registro local de cohortes comparadoras

Ejecuta `python src/12_build_comparator_cohort_registry.py` desde EDA con Python 3.12. El productor usa los episodios congelados y el padrón de `obj1_sjd`, que por defecto se busca junto al checkout de EDA. `OBJ1_SJD_ROOT` o `--obj1-root` seleccionan otra copia autorizada. `--eda-root` permite apuntar a un snapshot EDA aislado.

## Insumos y selección

- Step 11 de EDA publica `data_analytic/clinical_episode_spine_all.parquet` y `clinical_episode_spine_sjd.parquet`. Si falta la espina completa, Step 11 puede prepararla en una copia autorizada a partir de `visits_long_collapsed_by_clinical_episode_codebook_corrected.parquet` de 09d y `outputs/qc/10_clinical_baseline_qc/10_clinical_baseline_comparison.csv` de 10. La construcción de episodios ya se hizo en los pasos anteriores.
- Step 00 de `obj1_sjd` filtra la espina SjD por coincidencia exacta con `data/raw/list_ids_longitudinal.csv`. El registro usa el mismo cruce. Si está disponible `data/intermediate/00_episode_spine_all.parquet`, compara también sus claves y baselines. `data/intermediate/00_clinical_visit_spine.parquet` es la vista clínica de Block A. Si está presente el producto POP en `data/intermediate/01_pop_distribution/01_visit_level_classification.parquet`, queda cubierto por la comprobación de hashes.
- Se admiten pacientes fuera de la cohorte analítica con una única categoría histórica comparadora conocida, sin códigos 1, 2 o 4 ni decisiones positivas de criterios SjD. La mezcla de categorías, los valores desconocidos y los casos discordantes quedan en revisión. Los antecedentes comparadores dentro de SjD se cuentan como solapamiento histórico y sus pacientes permanecen en SjD. La etiqueta refleja selección retrospectiva.
- `--criteria` acepta un CSV o Parquet autorizado con `patient_id` y las decisiones booleanas ya evaluadas `meets_2002` y/o `meets_2016`. En los árboles revisados se encontraron componentes clínicos, pero no un insumo canónico de decisiones binarias por paciente. Sin una decisión explícita, el resultado queda sin comprobar. Un positivo en cualquiera de las dos evaluaciones impide admitir al paciente como comparador.
- El reference baseline es el primer episodio clínico con fecha ancla, ordenado por fecha de inicio e ID como en el baseline original de Step 10. El productor valida el anclaje original cuando está publicado. Lee `data_analytic/visits_long.parquet` (05) y `data_intermediate/clinical_episode_row_map.parquet` (08c) para saber qué clasificación se documentó en la fecha ancla y qué protocolos contribuyeron al episodio. Se conservan visitas únicas y participantes sin baseline. Un episodio posterior puede aportar a la selección retrospectiva, mientras que la clasificación de referencia requiere evidencia en la fecha ancla del episodio de referencia.

## Productos locales

| Carpeta bajo EDA | Archivos |
| --- | --- |
| `data_intermediate/12_build_comparator_cohort_registry/` | `cohort_membership.parquet`, `classification_history.parquet`, `comparator_episode_spine.parquet` |
| `outputs/qc/12_build_comparator_cohort_registry/` | `cohort_inventory.csv`, `validation.json` |
| `outputs/reports/12_build_comparator_cohort_registry/` | `cohort_inventory.html` |
| `outputs/logs/12_build_comparator_cohort_registry/` | `execution.log` |

En el inventario, `All` cuenta cada paciente y episodio una vez. Cada protocolo cuenta sus episodios y los pacientes únicos con al menos un episodio de ese protocolo. Un episodio con ambos protocolos figura en las dos vistas de protocolo. Los conteos de visitas, baseline y seguimiento de esos pacientes usan su historia completa. Los códigos históricos de un mismo paciente pueden solaparse. El seguimiento observado requiere una fecha clínica posterior a la de referencia. El HTML usa alias locales, días relativos y Plotly incluido en el archivo. Los códigos originales que contienen texto no reconocido se conservan en la historia privada y se muestran como desconocidos en el reporte.

## Frontera EHR para la siguiente fase

`src/19_filter_btris_patients.py` usa el MRN de la espina SjD y el catálogo `data_raw/unique_OrderSets.csv` para filtrar los extractos autorizados `data_raw/BTRIS/{11D,15D}/`. La siguiente fase tendría que incorporar los IDs admitidos y su vínculo autorizado a MRN al insumo de selección del paso 19, con salidas separadas de los CSV SjD en `data_intermediate/BTRIS/{11D,15D}/`. Para integrar laboratorios posteriormente también harían falta los productos de 20c, 20 y 20b para los comparadores. El registro se ejecuta de forma independiente del orquestador y de Block A.
