# Reorganización de salidas de EDA

Revisiones de referencia

- `eda_sjd/main@42829d7d7cd88e7a70af5553748089c53ee68e26`
- `obj1_sjd/main@439dbf97f49f7f924cca7fc1d8725a425b5b84b0`

La primera fase centraliza rutas en `src/common.py`, migra los escritores y los dos lectores internos y separa los logs y los Excel. Los Excel se generan completos en un temporal y se verifican antes de sustituirlos. En 04 se recuperó la parte descriptiva de las visitas deduplicadas que `dict.update()` reemplazaba por las hojas de auditoría.

La segunda fase registra métricas agregadas y archivos por intento. 20b evalúa el QC bloqueante antes de publicar. Los productores que publican grupos relacionados preparan sus archivos en el mismo filesystem y conservan enlaces temporales a los archivos previos mientras realizan los reemplazos. Los errores de publicación provocan reversión. Los reemplazos individuales permiten que un lector externo vea un grupo parcialmente actualizado durante la publicación. Una interrupción del proceso o el fallo de una etapa posterior también pueden dejar outputs de distintas ejecuciones.

## Mapa de rutas

Los nombres de archivo se conservan salvo donde se indica. Las rutas operativas se consultan en el [contrato de entradas](obj1_input_contract.md).

| Productor | Ruta anterior | Ruta nueva | Consumidor o cambio |
| --- | --- | --- | --- |
| Cada script principal, incluido `00_super_main` | `logs/pipeline.log` | `outputs/logs/<script>/execution.log` | Cada log registra el intento actual. El orquestador resume estados y duraciones de sus 14 etapas. |
| `01_ingest`, `04_dedup_rules`, `05_build_backbone`, `09_interval_collapse_audit` | `reports/eda_unificado.xlsx` | `outputs/tables/<script>/eda_summary.xlsx` | Cuatro libros independientes y hojas consolidadas en memoria por intento. |
| `04_dedup_rules` | `data_intermediate/conflict_log.{csv,parquet}` | `outputs/qc/04_dedup_rules/conflict_log.{csv,parquet}` | Auditoría sin lectores activos en los repositorios revisados. |
| `05_build_backbone` | `reports/05_backbone/` | `outputs/figures/05_build_backbone/` | Boxplot de visitas por paciente. |
| `08c_build_clinical_episode_map` | `reports/clinical_episode_map/` | `outputs/qc/08c_build_clinical_episode_map/` | Incluye procedencia y el checkpoint de rendimiento existente. |
| `09_interval_collapse_audit` | `reports/interval_collapse_*.csv` y `reports/09_same_date_interval_merge_report.csv` | `outputs/qc/09_interval_collapse_audit/` | Informes de colapso. |
| `09b_merge_essdai_versions` | CSV `*_dropped_empty_columns` y XLSX `*_collapsed_15d_optional_value_overlap_report` junto al dataset | `outputs/qc/09b_merge_essdai_versions/` | QC. `--output-base` conserva el destino del dataset y su basename para los diagnósticos. |
| `09b_merge_essdai_versions` | CSV `*_sjogrens_class_patient_cohorts` junto al dataset | `outputs/tables/09b_merge_essdai_versions/` | Tabla descriptiva sin lectores operativos identificados. |
| `09c_clinical_episode_collapse` | `reports/clinical_episode_collapse/` | `outputs/qc/09c_clinical_episode_collapse/` | 09d lee `09c_episode_variable_conflicts.csv`. |
| `09d_finalize_clinical_episode_dataset` | `reports/clinical_episode_finalize/` | `outputs/qc/09d_finalize_clinical_episode_dataset/` | Conflictos, revisión y armonización. |
| `10_clinical_baseline_qc` | `reports/clinical_baseline/` | `outputs/qc/10_clinical_baseline_qc/` | 11 lee `10_clinical_baseline_comparison.csv`. |
| `11_build_clinical_episode_spine` | `reports/clinical_episode_spine/` | `outputs/qc/11_build_clinical_episode_spine/` | QC de ambas espinas. |
| `11_codebook_value_audit` | `reports/codebook_value_audit.xlsx` y candidato en la misma ruta pública que 09b | `outputs/qc/11_codebook_value_audit/` | Auditoría independiente. Requiere su fuente histórica. El candidato conserva el basename de 09b y queda en la carpeta de QC. |
| `19_filter_btris_patients` | `reports/btris_patient_*.csv` | `outputs/qc/19_filter_btris_patients/` | Cobertura y filtrado. Los extractos filtrados permanecen en `data_intermediate/BTRIS/`. |
| `20_btris_visit_date_match_report` | `reports/btris_labs/` | `outputs/qc/20_btris_visit_date_match_report/` | Conserva su propio `20_core_interpretation_evidence_qc.csv`. |
| `20b_btris_baseline_labs` | `reports/btris_labs/20b/` | `outputs/qc/20b_btris_baseline_labs/` | `20b_core_input_evidence_qc.csv` es el único nombre vigente para la evidencia de 20b. `failed_qc.csv` corresponde al último fallo de QC y se identifica en el log de ese intento. |
| `20c_btris_lab_rule_harmonization` | `reports/btris_labs/20c/` | `outputs/qc/20c_btris_lab_rule_harmonization/` | Los Lab filtrados se armonizan en sus rutas operativas después de preparar ambos protocolos. |

20b sobrescribía el informe de 20 en la carpeta antigua con una copia de `20b_core_input_evidence_qc.csv`. Los repositorios revisados no contienen lectores activos de ese alias ni de `conflict_log`. Antes de actualizar procedimientos externos, verifica con el custodio si algún proceso del HPC leía esas rutas. La migración deja de actualizarlas y conserva los archivos históricos en su sitio.

## Ejecución y transición

Desde la raíz de una copia autorizada, ejecuta `python src/00_super_main.py --list-steps` para consultar el orden. Ejecuta `python src/00_super_main.py` para producir el árbol en la copia aislada. Para una etapa individual usa `python src/<script>.py` y consulta su log. Las categorías aparecen al escribir el primer archivo correspondiente.

Antes de sincronizar con una publicación existente, conserva las salidas previas, revisa consumidores externos y compara el resultado con fuentes congeladas autorizadas. El procedimiento de publicación y la comparación clínica requieren revisión humana. El orden de ciertos campos de 09c todavía depende de la semilla de Python. La procedencia del snapshot histórico que consume el importador de obj1 sigue pendiente.

## Validación sintética

Usa Python 3.12.14, las dependencias fijadas en `requirements.txt` para EDA y las fuentes generadas por `tests/cleanup_fixture.py`. Con dos copias aisladas, exporta `PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg`. Ejecuta en cada copia `python tests/cleanup_fixture.py fixture "$PWD"` y luego `python src/00_super_main.py`. Para obtener el informe propio de 20 de la base, ejecuta ese script una segunda vez con `--report-dir "$scratch/base-step20-qc" --output-path "$scratch/base-step20.parquet"`. Desde el candidato, compara con:

```sh
python tests/cleanup_fixture.py compare "$base" "$candidate" \
  --relocated-outputs --reference-step20 "$scratch/base-step20-qc"
python -m pytest -q
```

La base limpia y la primera fase aprobaron 220 pruebas cada una. El test de `--list-steps` excluye ahora los `__pycache__` de la copia del fixture para que una ejecución anterior no afecte la comprobación. La suite final aprobó 234 pruebas. Las dos fases completaron las 14 etapas en copia aislada. En cada fase, 35 artefactos coincidieron por contenido y 34 por SHA-256. El Parquet largo de Step 20 contiene la ruta absoluta de la copia. La comparación ampliada verificó 82 pares reubicados, incluidos los dos QC de entrada internos que también se comprueban con el conjunto de 35, y el PNG existente. En los QC tabulares solo se normalizaron prefijos de procedencia y se excluyó la duración de asignación de 08c. El checkpoint JSON de 08c contiene métricas propias del intento. Los XLSX de 01, 04, 05 y 09 se verificaron por hojas y valores tras repetir el pipeline sobre los mismos resultados.

Las pruebas dirigidas de obj1 se ejecutaron sobre su revisión de referencia con `PYTHONPATH="$PWD/tests:$PWD"` y seleccionaron spine, serología, importador, medicación y Graph N3. Resultado de la suite sin conectar EDA: 71 aprobadas, 7 omitidas y 5 fallidas. Los fallos fueron un mock obsoleto de Step 00, un fixture de medicación sin columnas requeridas y tres fixtures del adaptador interno N3 que esperan una ruta analítica anterior. En un checkout aislado, obj1 sincronizó la espina, generó cuatro filas analito-episodio y cinco filas anchas de serología, importó cuatro filas del producto legado y validó cuatro documentos de medicación en simulación. También cargó dinámicamente el productor de 20b mediante su consumidor de armonización semántica. Las cinco rutas de EDA en la configuración Graph N3 estaban presentes en el fixture.

| Puerta | Estado | Evidencia |
| --- | --- | --- |
| G1 Inventario | PASS | Mapa por productor, variantes CLI y consumidores versionados revisados. |
| G2 Estructura | PASS | Raíces nuevas sin escrituras en `reports/` o `logs/` antiguos en la ejecución por defecto. |
| G3 Reejecución | PASS | Los cuatro Excel conservaron sus hojas y su contenido tras una segunda ejecución. |
| G4 Compatibilidad interna | PASS | Ambas dependencias reubicadas, 14 etapas en orden, overrides sintéticos y propagación del código de salida. |
| G5 Contrato downstream | PASS sintético con limitaciones | Equivalencia en los productos de EDA y consumo directo por obj1. Cinco fallos preexistentes en pruebas dirigidas de obj1. Equivalencia clínica y fuentes externas BLOCKED. |
| G6 Publicación segura | PASS | Preservación de ambos Parquet y el QC válido de 20b ante un fallo. Error de escritura del segundo protocolo de 20c y reversión de reemplazos probados. |
| G7 Propiedad | PASS en código | Dos productos de evidencia distintos confirmados. Codebook rechaza ruta directa, ruta equivalente, enlaces, companion CSV y override del workbook hacia el destino público. Procedencia histórica y lectores externos BLOCKED. |
| G8 Ejecución y privacidad | PASS | Dos ejecuciones sin argumentos, logs separados con estado y conteos, IDs sintéticos ausentes de logs, outputs excluidos de Git. |
| G9 Documentación | PASS | Contrato, inventario y procedimiento actualizados. |

### Árbol del fixture

Los directorios y conteos se obtuvieron de la ejecución canónica exitosa. `11_codebook_value_audit.py` se verificó aparte con una tabla histórica sintética y generó un XLSX y el par candidato en su carpeta de QC.

```text
outputs/
├── figures/
│   └── 05_build_backbone/ (patient_master_n_visits_boxplot.png)
├── logs/
│   ├── 00_super_main/ (execution.log)
│   ├── 01_ingest/ (execution.log)
│   ├── 04_dedup_rules/ (execution.log)
│   ├── 05_build_backbone/ (execution.log)
│   ├── 08c_build_clinical_episode_map/ (execution.log)
│   ├── 09_interval_collapse_audit/ (execution.log)
│   ├── 09b_merge_essdai_versions/ (execution.log)
│   ├── 09c_clinical_episode_collapse/ (execution.log)
│   ├── 09d_finalize_clinical_episode_dataset/ (execution.log)
│   ├── 10_clinical_baseline_qc/ (execution.log)
│   ├── 11_build_clinical_episode_spine/ (execution.log)
│   ├── 19_filter_btris_patients/ (execution.log)
│   ├── 20_btris_visit_date_match_report/ (execution.log)
│   ├── 20b_btris_baseline_labs/ (execution.log)
│   └── 20c_btris_lab_rule_harmonization/ (execution.log)
├── qc/
│   ├── 04_dedup_rules/ (conflict_log.csv, conflict_log.parquet)
│   ├── 08c_build_clinical_episode_map/ (12 archivos)
│   ├── 09_interval_collapse_audit/ (6 archivos)
│   ├── 09b_merge_essdai_versions/ (visits_long_collapsed_by_interval_codebook_corrected_collapsed_15d_optional_value_overlap_report.xlsx, visits_long_collapsed_by_interval_codebook_corrected_dropped_empty_columns.csv)
│   ├── 09c_clinical_episode_collapse/ (5 archivos)
│   ├── 09d_finalize_clinical_episode_dataset/ (6 archivos)
│   ├── 10_clinical_baseline_qc/ (4 archivos)
│   ├── 11_build_clinical_episode_spine/ (11_clinical_episode_spine_qc.csv, 11_clinical_episode_spine_qc.parquet)
│   ├── 19_filter_btris_patients/ (3 archivos)
│   ├── 20_btris_visit_date_match_report/ (21 archivos)
│   ├── 20b_btris_baseline_labs/ (16 archivos)
│   └── 20c_btris_lab_rule_harmonization/ (4 archivos)
└── tables/
    ├── 01_ingest/ (eda_summary.xlsx)
    ├── 04_dedup_rules/ (eda_summary.xlsx)
    ├── 05_build_backbone/ (eda_summary.xlsx)
    ├── 09_interval_collapse_audit/ (eda_summary.xlsx)
    └── 09b_merge_essdai_versions/ (visits_long_collapsed_by_interval_codebook_corrected_sjogrens_class_patient_cohorts.csv)
```
