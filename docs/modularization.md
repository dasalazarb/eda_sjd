# Modularización de productores

## Responsabilidades

Los cuatro ejecutables conservan su CLI, sus rutas y la coordinación de lectura, cálculo, QC y publicación con las utilidades de `common.py`. El plan de 14 etapas sigue en `src/00_super_main.py`. Los módulos de `src/_internal/` reciben los insumos de cada etapa y devuelven los resultados a su ejecutable.

| Ejecutable | Paquete interno | Responsabilidades |
| --- | --- | --- |
| `08c_build_clinical_episode_map.py` | `s08c_clinical_episode_map` | `preparation` prepara filas y unidades de actividad. `assignment` asigna episodios por firmas y propaga el mapa. `manifest` construye el manifiesto y la procedencia. `qc` verifica asignaciones y detalla conflictos. |
| `09d_finalize_clinical_episode_dataset.py` | `s09d_clinical_episode_finalize` | `inputs` alinea las fuentes. `conflict_resolution` resuelve conflictos generales. `essdai` selecciona evaluaciones y calcula totales. `finalization` compone la tabla analítica. `qc` valida los resultados y prepara los informes. |
| `20_btris_visit_date_match_report.py` | `s20_btris_visit_date_match` | `normalization` interpreta fechas, resultados e intervalos de referencia. `semantics` aplica la referencia de pares. `matching` enlaza mediciones con la espina. `qc`, `qc_semantics` y `qc_interpretation` agrupan informes de cobertura, semántica y evidencia. |
| `20b_btris_baseline_labs.py` | `s20b_btris_baseline_labs` | `interpretation` interpreta la evidencia. `selection` aplica la temporalidad y selección por variable. `derivation` valida los insumos y produce las tablas larga y ancha. `qc` calcula los informes y controles bloqueantes. |

Cada paquete reúne sus constantes compartidas en `config.py`. Los módulos se importan entre sí en una sola dirección. Las funciones públicas movidas se siguen exponiendo en el ejecutable original. Las rutas de QC, los logs y los contextos de publicación se resuelven desde ese ejecutable. Consulta [el plan y los productos](pipeline_minimal.md) y [el contrato de entradas de obj1](obj1_input_contract.md).

El cargador de armonización semántica de `obj1_sjd` sigue proporcionando el `common.py` de EDA al cargar 20b por archivo. El ejecutable vincula su implementación a un paquete privado asociado a la ruta real de esa copia. Así conserva las identidades de funciones y clases al repetir la carga, incluso con el `common` y el `_internal` de obj1 presentes. Las funciones de cálculo de 20b tienen sus dependencias dentro del paquete. La fachada sigue exponiendo `build_patient_baseline_frame`, `REQUIRED_LAB_COLUMNS`, `STABLE_SOURCES`, `DYNAMIC_SOURCES`, `derive_long` y `derive_wide`. El cargador existente funciona con esta revisión de EDA.

## Validación sintética

La base fue `eda_sjd/main@26bf9a933e2f1dd1856c59d8c447146095eb7133`. El consumidor se verificó en `obj1_sjd/main@439dbf97f49f7f924cca7fc1d8725a425b5b84b0`. Las dos copias de EDA usaron Python 3.12.14 y las versiones de `requirements.txt`, entre ellas pandas 2.3.3, NumPy 2.5.5, PyArrow 26.0.1 y pytest 9.2.0.

Con el mismo entorno virtual activo, ejecuta estos comandos desde cada copia aislada sin datos. Usa la misma semilla para el orden de columnas que hereda 09c.

```sh
export PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
python -m pip check
python tests/cleanup_fixture.py fixture "$PWD"
python src/00_super_main.py --list-steps
python src/00_super_main.py
python -m pytest -q
```

Desde esta revisión, verifica esquemas, claves, tipos, orden, valores y nulos de los 35 artefactos del contrato con `python tests/cleanup_fixture.py compare "$base" "$candidate"`, usando las rutas de las dos copias. La comparación completa verificó los mismos nombres relativos y el contenido de los 136 archivos en los árboles analítico, intermedio y de salidas.

| Categoría | Equivalentes | SHA-256 idéntico |
| --- | ---: | ---: |
| Datos analíticos | 20 | 19 |
| Datos intermedios | 12 | 12 |
| QC, incluida la procedencia y el checkpoint de 08c | 83 | 76 |
| Tablas | 5 | 1 |
| Figuras | 1 | 1 |
| Logs del orquestador y productores | 15 | 0 |
| **Total** | **136** | **109** |

Las diferencias fueron el prefijo absoluto de procedencia en un Parquet y cuatro CSV, las mediciones y marcas temporales de 08c, los tiempos y recursos registrados en los logs y los metadatos de creación o modificación de los Excel. Se conservaron los esquemas Parquet y el contenido de las hojas Excel. Se compararon íntegramente los resultados, rutas relativas, conteos, estados y warnings de los logs. Además, los 17 archivos de la ejecución aislada de 08c con `--qc-mode full --write-core-csv --export-full-provenance-csv --profile` fueron equivalentes con las mismas normalizaciones aplicables.

La base de EDA aprobó 234 pruebas. La candidata aprobó 235, con cero fallos u omisiones en ambas. Las pruebas incluyeron el plan, la parada del orquestador al fallar una etapa, el rollback al fallar un reemplazo, la reejecución y un fallo inducido de hard QC de 20b. Los dos Parquet previos, todos los QC previos de 20b y el informe de interpretación de 20 conservaron sus bytes. El fallo dejó `failed_qc.csv` y se registró como `FAILED`. Los cuatro `--help` y `--list-steps` se ejecutaron sin crear salidas.

La carga real de 20b en obj1 reprodujo dos filas de baseline, 14 filas largas y dos filas anchas sin diferencias. Se comprobó el origen de `common.py` y de los módulos internos, la identidad al repetir la carga, el aislamiento entre copias y la ausencia de escrituras al importar. Step 00 sincronizó la espina y generó seis episodios y cinco visitas clínicas. Step 01 produjo cuatro filas analito-episodio y cinco por tabla de serología y ancha. Step 08 validó cuatro documentos sin publicar. Estos resultados coincidieron en ambas copias. Las pruebas dirigidas de obj1 dieron 193 aprobadas, una omitida por requerir datos generados localmente y dos fallos en la revisión de referencia. El mock de `test_cli_override_does_not_sync` aún espera `common.ensure_output_dirs` y el fixture de `test_leap_year_boundaries_priority_and_patient_isolation` carece de `canonical_medication_name`.

### Medición en el fixture

Medianas de tres ejecuciones alternadas por versión con entradas sintéticas comunes. El tiempo de proceso incluye el arranque del intérprete. Las diferencias en este fixture no miden el rendimiento de una cohorte clínica.

| Paso | Pared del proceso (s), base → candidata | CPU (s), base → candidata | RAM pico (MiB), base → candidata |
| --- | ---: | ---: | ---: |
| 08c | 0,804 → 0,762 | 0,230 → 0,209 | 149,55 → 146,40 |
| 20 | 0,818 → 0,821 | 0,280 → 0,293 | 147,86 → 147,18 |

### Criterios de aceptación

| ID | Estado | Evidencia |
| --- | --- | --- |
| M1 | PASS | Cuatro ejecutables con paquetes internos por responsabilidad. |
| M2 | PASS | Interfaces de importación conservadas y dependencias internas sin ciclos. |
| M3 | PASS | Mismo plan de 14 pasos, ejecución directa, ayuda y propagación de errores. |
| M4 | PASS sintético | 136 archivos equivalentes en las rutas vigentes. |
| M5 | PASS en EDA | 235 pruebas aprobadas. Las dos incidencias de obj1 se reprodujeron en su base. |
| M6 | PASS sintético | Carga real de 20b desde obj1 y resultados equivalentes en memoria. |
| M7 | PASS | Publicaciones válidas preservadas ante hard QC y rollback verificado. |
| M8 | PASS en código y fixture | Cuerpos de funciones, constantes y reglas conservados en la extracción. |
| M9 | PASS | Mapa operativo, revisión del diff y evidencia de validación documentados. |

La validación con fuentes clínicas congeladas quedó en **NOT RUN**. La comparación en un entorno autorizado sigue siendo un requisito previo a la publicación productiva.
