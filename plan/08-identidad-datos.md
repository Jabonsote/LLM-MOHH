# Identidad experimental, configuración y contratos de datos

Diseño preliminar: ningún identificador ni esquema existe aún. La identidad se especificará y probará antes de incorporar GE o LLaMEA; no presupone que todos los parámetros de infraestructura sean científicamente irrelevantes.

## Ciclo de configuración

Parsear YAML/JSON con cargador seguro y límites → validar estructura, versión y campos desconocidos → resolver referencias sin ciclos, defaults y unidades → validar semántica, compatibilidad y protocolo → separar proyección científica de operativa por una política versionada → canonicalizar → hash. Guardar configuración efectiva sin credenciales; no resolver secretos dentro del objeto persistido. Rechazar claves duplicadas y valores ambiguos; normalizar rutas a identidades de datos, no a rutas absolutas de máquina. Orden de listas se conserva salvo que el protocolo declare expresamente que el orden es irrelevante. Resolver rutas relativas de manera determinista y prevenir escapes.

Usar RFC 8259, JSON Schema Draft 2020-12, RFC 8785/JCS para canonicalización, RFC 3339 UTC, UUID para runs, SHA-256 y SemVer para esquemas. Una librería JCS debe justificarse, fijarse y contrastarse con vectores oficiales, Unicode, números, negativos cero y límites; `json.dumps(sort_keys=True)` no implementa JCS completo. JCS sigue restricciones de interoperabilidad numérica: definir tratamiento de enteros grandes, Unicode inválido, floats, `NaN` e infinitos. Nunca convertirlos a otro valor científico: usar representación etiquetada reversible versionada o arrays numéricos; probar roundtrip y el comportamiento original antes de decidir.

## Cinco identidades y construcción propuesta

Todas llevan algoritmo, versión y hash SHA-256 completo. Usar *domain separation* y un objeto JCS versionado, por ejemplo `SHA256(JCS({"kind":"config", "identity_version":"1.0.0", "payload":...}))`, evitando concatenación ambigua. Registrar el payload canónico o información suficiente para reconstruirlo.

| ID | Payload y alcance | Invariantes |
|---|---|---|
| `config_id` | Proyección científica efectiva con seed, presupuesto y política, búsqueda, ranking, MOEAs y parámetros LLM | Defaults explícitos equivalentes y orden de claves iguales producen mismo hash; comentarios, espacios, log, ruta de salida y secretos no entran. |
| `experiment_id` | `config_id`, hashes de datasets/orden de instancias, operadores externos, versión del protocolo, código científico y lock/dependencias científicas, versión del esquema de identidad | Cambiar datos, código o entorno científico cambia ID. Repetir idéntico permite nuevo run. El manifiesto registra todos los commits, no solo el de la aplicación. |
| `run_id` | UUID de cada ejecución | Nuevo por repetición, incluso mismo experimento/backend; sin sobrescritura. |
| `task_id` | Hash de `experiment_id` + especificación efectiva de tarea: operador, MOEA/versión, instancia/hash, repetición, seed, presupuesto, fase y demás entradas científicas | Orden del plan no altera ID; define trabajo lógico, no intento; si necesita contexto de cohorte o estado, incluir sus hashes. |
| `artifact_id` | SHA-256 del contenido exacto, con tamaño y tipo registrados aparte | Verificación independiente; prefijos de directorio son solo presentación y deben detectar colisiones. |

`attempt_id` es distinto de `task_id`: UUID o contador transaccional único por intento en un run, con timestamps y referencia al task. Una tarea científica puede aparecer en distintos runs y cada run debe mantener sus propios intentos y resultados aceptados. No reutilizar automáticamente resultados de otro run: política científica y de procedencia explícita.

Semilla, presupuesto, MOEA, modo de ranking, modelo, temperatura y parámetros relevantes cambian `config_id`. Instancia modificada cambia `experiment_id`; su selección puede cambiar también `config_id` si forma parte de la configuración efectiva. Backend/partición/recursos solo se excluyen tras demostrar equivalencia para ese protocolo; en algoritmos asíncronos, precisión numérica o RNG dependiente de concurrencia incluir la política y parámetros relevantes en el payload científico. Si aún no se sabe, **no afirmar equivalencia** ni compartir `experiment_id` basándose solo en backend. Git dirty: por defecto rechazar experimento reproducible; alternativa explícita captura hash del árbol/diff y contenido no rastreado pertinente, sin secretos, con revisión; no basta `git_dirty=true`. Registrar hardware, librerías, modelo y resultados no deterministas aunque no todos formen parte de la identidad: política versionada y validación científica necesaria.

El payload científico de GE incluye hash del BNF exacto, orden de producciones, símbolo inicial, parámetros de mapper y hash versionado del registro y de las implementaciones efectivamente usadas, incluidas sus dependencias científicamente relevantes. El split mQAP congelado incluye IDs y hashes de archivos; cambiarlo modifica el `experiment_id` y, si se configura explícitamente, también `config_id`. Los hashes originales no suponen permiso para redistribuir.

## Esquemas y validación

Definir `schemas/{experiment-config,experiment-manifest,run-manifest,task-spec,task-result,operator,instance,ranking,checkpoint,artifact,event}.schema.json`. Cada documento lleva `schema_version`; `$id` y política de compatibilidad por SemVer, migraciones explícitas y rechazo de versiones incompatibles. JSON Schema controla estructura, no reemplaza validación semántica, compatibilidad entre representaciones/operadores/MOEA ni reglas científicas de cada protocolo.

| Documento | Campos mínimos además de versión |
|---|---|
| Config | búsqueda, evaluación, ranking, problemas/instancias, semillas y presupuestos; campos operativos separados. |
| Experiment | IDs completos y versiones, config resuelta, procedencia/código/datos/dependencias y protocolo. |
| Run | UUID, experiment_id, backend, recursos, timestamps UTC, estado y referencias a entorno. |
| Task/spec y result | task_id, run_id, attempt_id, entradas científicas completas, estado, contadores y referencias verificadas a salidas. |
| Operator/instance | ID, tipo, representación, procedencia, hash de contenido y metadatos compatibles. |
| Ranking | cohorte ordenada, estado histórico, MOEA, referencias/HV/ranks/scores, dirección y versión de protocolo. |
| Checkpoint | identidad/contexto, generación, estado evolutivo y RNG, presupuestos, tareas, hashes de artefactos. |
| Artifact/event | hash/tamaño/tipo y productor; evento con secuencia, run/task/attempt, tiempo UTC y clase de evento. |

Archivos mQAP y otros formatos como datos: manifiesto con `instance_id` único, problema, split, ruta relativa, representación, variables, objetivos y SHA-256, validados contra el contenido. Detectar archivos ausentes, IDs duplicados y hashes iguales entre train/validation/test salvo excepción científica documentada. Verificar que rutas distintas no encubran contaminación. Una instancia en formato existente no requiere editar Python.

## Almacenamiento y CLI

`results/experiments/<experiment_id>/{experiment.json,config.resolved.json,provenance.json,runs/<run_id>/...}`; cada run incluye manifiesto, entorno, eventos JSONL, `tasks/`, `checkpoints/`, `rankings/`, `operators/`, `llm/`, `fronts/`, `reports/`. El almacén global de artefactos por contenido es opcional hasta demostrarse necesidad. NPY/NPZ sin objetos ni pickle para arrays; Parquet solo si se justifica. JSON no confiable y arrays tienen límites de tamaño y forma; nunca deserializar pickle proveniente de workers.

CLI propuesta: `mohh validate`, `config resolve`, `experiment identify`, `plan`, `run --backend`, `status`, `resume`, `cancel`, `verify`, `compare`, `report`, `replay`. `plan` no ejecuta operadores ni LLM; muestra cardinalidad de tareas, semillas/presupuestos, instancias, MOEAs, recursos y estimaciones con incertidumbre. Por ejemplo 5 candidatos × 3 MOEAs × 2 instancias × 3 repeticiones = 90 tareas **si el protocolo establece esas repeticiones**; no atribuir ese ejemplo al baseline. IDs y configuración resuelta deben corresponder exactamente a lo ejecutado.
