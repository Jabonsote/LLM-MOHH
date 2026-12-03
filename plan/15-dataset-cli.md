# Dataset mQAP 80/20 y compatibilidad con CLI de Morales

## Partición común: requisito y evidencia observada

Para la nueva comparación experimental, GE y LLaMEA —individual/cooperativo, con/sin feedback— deben usar **el mismo manifiesto congelado**: 80% búsqueda y 20% exclusivamente evaluación final. Test no participa en generación, selección, ranking, fitness, feedback ni ajuste de hiperparámetros. El baseline de regresión de Morales usa las instancias originales caracterizadas, que pueden no ser 80/20; no sustituirlas para hacer pasar la regresión. Dos perfiles científicos distintos y trazables, sin cambiar el original.

Inspección previa de `cluster` commit `bc3bed22279f13928561e85d4b56b3396e79866a`: `datasets/mqap/train/` contiene 80 archivos `.txt`, `test/` 20. Hay un nombre repetido `KC64-2fl-1rl.txt` entre ambos, pero SHA-256 diferentes: train `247c766e57b19fef0823fb1e0dc7d02c2abb14b69f638beb272e52825908de64`, test `9d1f29a94a6555a79cc8c6729c83f51add313b5473d6a4460b4def0c69f207fd`. Una comparación de SHA-256 de los 100 archivos no mostró contenidos idénticos. **Esto no demuestra ausencia de contaminación semántica**, identidad única ni cuál de los dos debe asociarse al nombre en resultados históricos. Además, `train-metadata.csv`/`test-metadata.csv` emplean nombres como `uni_...`/`rl_...`, distintos de los nombres `KC...` observados; su correspondencia necesita investigación. No regenerar, renombrar ni resolver automáticamente esta ambigüedad.

**Comparación directa posterior:** en el commit fijado, ambas tienen 64 instalaciones y 2 objetivos, pero la cabecera de train indica seed `23553497` y `max_distances=177`, mientras la de test indica seed `23553474` y `max_distances=190`. El elemento de la matriz de distancias en fila 1, columna 2 es respectivamente `112` y `97`; por tanto no son la misma instancia con las mismas matrices, ni la diferencia se limita a metadatos o formato. El nombre sí colisiona y puede causar confusión al identificar resultados. No se ha comprobado equivalencia matemática bajo reetiquetado ni dependencia estadística entre las instancias. Fuentes: [train](https://github.com/Jabonsote/mohh/blob/bc3bed22279f13928561e85d4b56b3396e79866a/datasets/mqap/train/KC64-2fl-1rl.txt) y [test](https://github.com/Jabonsote/mohh/blob/bc3bed22279f13928561e85d4b56b3396e79866a/datasets/mqap/test/KC64-2fl-1rl.txt).

También existe `datasets/mqap_original/` con 6 archivos train y 16 test, un universo diferente. Las carpetas 80/20 son evidencia de una partición física, no prueba de que fuera la usada en cada experimento. `cluster/src/mohh/llamea/run.py:146-153,486` selecciona desde train/test y puede elegir subconjuntos; un mismo directorio no garantiza un mismo conjunto efectivo para GE y LLaMEA. Comparar manifiestos, configuraciones y resultados históricos antes de aprobar el split. Ningún cambio de datos fue realizado.

Manifiesto propuesto: `schema_version`, `dataset_id`, `split_id`, fuente/commit, semilla si se conoce (no inventar 42), criterio y proporción, lista ordenada de identidades estables con ruta relativa y hash de cada archivo, `dataset_sha256` y `split_sha256` definidos sobre una canonicalización sin dependencia circular. Distinguir ID físico con hash del nombre histórico y mantener alias explícito. Ante mismo alias en train/test el validador bloquea hasta aclaración del responsable científico; no modificar silenciosamente una partición histórica. Verificar metadatos, tamaño real, conteos, hash y grupos de procedencia; posible fuga por instancias derivadas de una misma fuente requiere análisis de dominio, no solo comparación de bytes. Agregar datos no modifica el split anterior; nuevo manifiesto y nueva identidad. El hash completo de la partición integra `experiment_id`.

## CLI original auditada y traducción

Referencia de CLI Morales commit `e68afe1fef6ea18b8fe6ad8d16d9a3bcb0e49bf1`: `src/mohh/cli.py:9-129`, `src/mohh/main.py:27-66`, `src/mohh/run_evaluation.py:3-27`, `src/mohh/evaluation/params.py:14-29` y `evaluation/algorithms.py:23-43`.

| Comando / argumento | Semántica observada y traducción prevista |
|---|---|
| `mohh-generate --models` | Default `MOEAD`; lista separada por comas: `main.run_generation` itera modelos y ejecuta **búsquedas independientes**, no cooperación. |
| `--population-size`, `--generations`, `--elite-size` | `None` en argparse significa heredar defaults de generación: 50, 30, 15 en esta revisión; traducir a parámetros efectivos. |
| `--mo-population-size`, `--mo-generations` | Sobrescriben la etapa aplicable; generación defaults 105/300, evaluación 105/500. En `mohh-run --full` los argumentos compartidos sobrescriben ambas etapas. |
| `mohh-evaluate experiment_path --models` | Posicional obligatorio; `--models` ausente descubre ordenadamente archivos `*_operators.txt`; valores seleccionan operadores generados, no solvers. |
| `--solvers` | Para evaluación, default `MOEAD,NSGAII,SMSEMOA` desde params; distinto de models. |
| `--n-experiments` | Evaluación: default efectivo 11 repeticiones por combinación/instancia. |
| `--eval-budgets` | Cadenas `etiqueta:entero` separadas por comas; default `10k:10500,30k:31500,50k:52500`. El callback convierte a generaciones con `max(1, budget // population_size)`: no reinterpretar como cortes exactos sin caracterización. |
| `mohh-run --full` | Requiere flag de confirmación; genera y evalúa, defaults de models y solvers como arriba; sin `--full` falla antes de ejecutar. |

Valores y overrides son los de este commit, no necesariamente de una ejecución histórica. El adaptador CLI heredado traduce a los mismos casos de uso y contratos que la CLI nueva, registra configuración efectiva y mantiene identidad/manifiestos nuevos. `--models A,B --ranking individual` lanza búsquedas separadas; `--ranking global` explícito solicita una sola búsqueda cooperativa, disponible solo con estrategia aprobada. `--method`, `--ranking`, `--grammar`, selección de dataset/split, feedback, proveedor y backend son extensiones nuevas; validar combinaciones. `--solvers` nunca altera implícitamente los MOEAs de búsqueda.

Importador de resultados históricos de solo lectura: `discover_models` reconoce `*_operators.txt`, y `extract_operators` divide cada línea en el primer `:` y conserva expresión (`run_evaluation.py:3-27`); generación escribe etiquetas Best/Middle/Worst (`main.py:40-61`). Preservar el orden y texto, registrar archivos/hash y datos ausentes como desconocidos, no atribuir semillas/protocolo faltantes. No ejecutar expresiones al importar. Para compatibilidad con `mohh-evaluate`, resolver ruta antigua a manifest importado sin modificar ni sobrescribir originales; usar mismos casos de uso de evaluación. Si un formato o licencia no permite recuperación íntegra, fallar con diagnóstico.

## Criterios y pruebas

DATA-01–09 y CLI-01–09 en `12-catalogo-pruebas.md`; para el split real primero resolver alias/metadata y verificar procedencia. Probar traducción de defaults, múltiples models independientes, cooperación explícita, solvers, `--full`, labels, orden de extracción y límites de snapshot con fixtures, sin iniciar experimentos largos ni ejecutar operadores desconocidos.
