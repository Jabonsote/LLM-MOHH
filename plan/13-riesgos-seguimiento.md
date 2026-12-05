# Riesgos, seguimiento y métricas del plan

Estado al 2026-12-05: **0/13 fases y 0/26 incrementos aceptados formalmente**. Hay implementación y verificación parcial en el árbol de trabajo, pero todavía no se ha cerrado ningún incremento bajo sus Definition of Done. La evidencia más reciente está en `docs/validation/local-validation.md`; las métricas de pruebas no equivalen a porcentaje de incrementos aceptados. `plan/` es privado en este clon; cuando se aprueben contratos/ADR, crear documentación pública rastreada adecuada, sin copiar automáticamente información privada.

| Riesgo | Impacto / evidencia | Mitigación y puerta |
|---|---|---|
| Commit histórico incorrecto | Resultados de investigación no reproducibles; `01-auditoria.md` | Confirmar publicación/experimentos y configuración; bloquear oráculo definitivo. |
| Ranking dinámico mal reconstruido | Cambia selección; estado consolidado y nadir `02-ranking.md` | Fixtures multigeneración, cohortes, empates y supervivientes; fase 05. |
| Fitness LLaMEA confundida con GE | `cluster` tiene panel, HV y transformación | Caracterizar flags y estado, separar adaptación de ranking; incremento 16. |
| Licencia o datos sin permiso | Reutilización/redistribución no autorizada | Auditoría y autorización, fixtures sintéticos si procede; fase 00. |
| `experiment_id` incompleto | Falsa equivalencia de experimentos | Proyección versionada de código/lock/datos y sensibilidad a backend; HASH-01–12. |
| Conflictos de concurrencia | Resultados duplicados o sobrescritos | Intentos separados, aceptación única y reconciliación; PER-07–12. |
| Sandbox inexistente o débil | Acceso al host, datos y secretos | Aislamiento real y fail-closed; SEC-01–15 por entorno. |
| SLURM sin capacidades requeridas | Código inseguro o recursos incumplidos | Revisar políticas y pruebas autorizadas; deshabilitar worker no confiable. |
| Drift de pymoo/RNG y orden paralelo | Frente o trayectoria distintos | Lock, oráculos, estados RNG, barreras cuando protocolo permita; SCI-03/05. |
| LLM remoto no determinista y timeout incierto | Imposible replay exacto o cobro duplicado | Registrar respuestas; replay; idempotencia del proveedor cuando exista. |
| Métricas incentivadas incorrectamente | Fragmentación o falsa calidad | Excepciones justificadas, mutación y revisión de diseño; objetivos no absolutos. |
| Plan privado como única documentación | Conocimiento no reproducible por colaboradores | Versionar decisiones/contratos aprobados durante desarrollo. |

## Registro por incremento

Cada entrada futura debe incluir: incremento y fecha UTC; requisito, decisión y commit completo; motivo y resumen del diff; comando y resultado de pruebas (incluido skip/entorno), cobertura y hallazgos disponibles; métricas/herramientas/versiones y diferencia frente a baseline comparable; grafo de imports cuando corresponda; riesgos y pendientes, rollback y responsable de aprobación. No usar cifras ilustrativas como datos reales. Guardar reportes JSON y gráficos derivados con identificador del commit y `dirty` declarado; nunca guardar secretos ni resultados históricos en `plan/`.

## Próximos pasos de planificación y aprobación

1. Confirmar con responsable científico revisión de Morales, versión de LLaMEA utilizada, instancias/splits, presupuestos efectivos, semillas y reglas de resultados especiales.
2. Completar auditoría de licencias, datasets, diferencias entre revisiones y protocolo HV final; preparar oráculos pequeños y repetibles sin publicar datos sin permiso.
3. Acordar proyección científica de identidad, implementación JCS y política de código dirty; validar influencia de concurrencia y backend antes de excluirlos.
4. Diseñar y aprobar estrategia cooperativa, faltantes y equidad de recursos; demostrar primero identidad para un MOEA.
5. Verificar localmente y en clúster autorizado aislamiento, scheduler y filesystem; elegir controles medibles antes de ejecutar código no confiable.
6. Aprobar umbrales, política de excepciones, herramientas mínimas y denominadores de métricas; medir solo tras existir código representativo.

## Evidencia incremental posterior

### 2026-12-05 — Caso de uso configurable de evaluación final (sin commit)

Se añadieron el parser estricto de configuración, la resolución del diseño
experimental, el preflight del manifiesto/split/evaluadores/presupuestos, la
verificación de emparejamiento de cohortes y un serializer de ejecuciones que
conserva evidencia de checkpoints capturados y no capturados. Se separaron
orquestación, ejecución de celdas, construcción de observaciones y persistencia;
el orquestador pasó de 257 a 95 líneas. Los checkpoints parciales se conservan,
se persisten las observaciones disponibles y el run termina con estado `partial`
sin publicar marcos incompletos.

El manifiesto captura automáticamente commit, estado del árbol, hash de código,
lock y versiones instaladas. El feedback activo se agrega al prompt efectivo;
la política inactiva usa el prompt base y rechaza una fábrica de feedback sin
generador compatible. Verificación de árbol sucio: 1,266 pruebas aprobadas y 7
omitidas; cobertura de líneas 90.16% y ramas 81.51%; Ruff, formato y Mypy (215
módulos) pasan. La suite
no ejecuta búsquedas GE/LLaMEA de producción. El runner permite inyectar un
resolver confiable, pero la CLI aún no resuelve artefactos generados de forma
segura. El muestreo de población es una política reproducible nueva sin
equivalencia demostrada con Morales. Strong priors siguen sin implementar y la
cooperación no tiene ledger histórico persistente. Por ello, este trabajo es
parcial y no acepta el incremento ni cambia el contador formal 0/26.

### 2026-12-04 — `f86a922b6bc143fd23e015ac17b789c83c861207`

Se añadió una evaluación final reducida con cuatro marcos aislados, selección
de medianas por HV, frentes consolidados normalizados y persistencia hash-
verificada. El smoke utiliza dos instancias reales, declaradas por un
manifiesto de hashes dentro del split reservado `mqap_original/test`; GE y
LLaMEA se generan sobre entrenamiento sintético. Se probó además un modelo
local Ollama (`qwen2.5-coder:7b-instruct`) sin consultas de pago. En esta
corrida la propuesta coincidió con CX y fue rechazada; el resultado LLaMEA
final fue el incumbente inicial. Por tanto, no se afirma novedad ni aceptación
de un operador LLM.

Validación: suite completa 1006 aprobadas y 3 omitidas; 90.90% de líneas y
82.47% de ramas. Ruff, formato y Mypy pasan. La puerta de ramas de 85% sigue
pendiente. E2E local: 2 instancias, 16 corridas, 384 evaluaciones objetivo,
4 perfiles y 12 artefactos verificados. Evidencia detallada en
`docs/validation/local-validation.md`; los artefactos permanecen localmente en
`.artifacts/final-evaluation-current/`.

Estado: cálculo y persistencia de los cuatro perfiles PARTIAL respecto al
protocolo integral. No se conservan todavía las poblaciones MOEA iniciales ni
tiempos desglosados; la política de escalas degeneradas difiere explícitamente
y aún requiere caracterización. No se declara equivalencia científica ni se
acepta el incremento 19.

### 2026-12-04 — `66e14d86b445c28a807bc80833270b2871bb9fdb`

Se conectaron pruebas de búsqueda GE y LLaMEA con evaluación histórica,
MOEA/D real y checkpoints JSON. El smoke GE usa población 2, dos generaciones
y una generación MOEA por evaluación; el smoke LLaMEA usa dos iteraciones y
replay local. Ambas rutas comparan ejecución continua y reanudada. Evidencia
detallada: `docs/validation/local-validation.md`.

Validación del commit: `764 passed, 1 skipped`; cobertura 90.24% de líneas y
82.03% de ramas; Ruff, formato Ruff, Mypy y `uv sync --locked --group dev`
aprobados. La puerta de ramas permanece pendiente. El análisis de tamaño
reporta 13 módulos, 42 funciones y 3 clases sobre el umbral de revisión; se
requiere revisión gradual por responsabilidad y no fragmentación automática.

El estado de los incrementos científicos no cambia por estas pruebas: son
integraciones reducidas sintéticas y no demuestran equivalencia con una
referencia externa, búsqueda de calidad, sandbox validado, proveedor LLM
remoto, ni terminación de GE o LLaMEA bajo sus protocolos completos.

### 2026-12-04 — corridas reducidas CLI y tres objetivos sobre `6a82da5`

Se ejecutaron CX, PMX y OX con el comando `mohh demo`, semilla 42 y el
presupuesto reducido de la configuración demo (tres generaciones solicitadas).
Los tres manifiestos verifican. El manifiesto legado reporta cuatro en el
contador interno `generations` y doce evaluaciones objetivo; esta diferencia
queda registrada como limitación de presentación del presupuesto, no se
interpreta como cuatro generaciones científicas completadas.

Se ejecutó además MOEA/D real para tres objetivos con CX, PMX y OX, una
población efectiva de tres, dos generaciones completadas y seis evaluaciones
objetivo por corrida. Los tres artefactos tipados verifican. Los detalles y
límites están en `docs/validation/local-validation.md`.

La revisión supervisora del mismo HEAD encontró dos asuntos a mantener
explícitos: los mappings inválidos no deben llegar a ejecutar el MOEA y los
checkpoints aún no identifican todos los semánticos de mapper/primitivas y
callbacks LLM. Se implementó después rechazo y regeneración acotada de mappings
inválidos en inicialización y variación; el factor de intentos es parte de la
configuración y de la identidad de dinámica al reanudar. La deduplicación de
fenotipos se incorporó como política explícita y ahora forma parte del hash de
configuración y checkpoint. La validación funcional con el protocolo original
sigue pendiente. La unidad `candidate_evaluations` de GE debe mantenerse
diferenciada de las evaluaciones objetivo MOEA.

### Regeneración de mappings inválidos — parcial

GE descarta mappings inválidos durante la inicialización y generación de hijos,
y vuelve a muestrear hasta completar el tamaño solicitado. La configuración
`rejection_attempt_factor` limita cada etapa; al agotarse, falla con un error
explícito en vez de evaluar una cohorte incompleta o entrar en un bucle sin fin.
El valor predeterminado 30 sigue el límite de rechazos de RVD de Morales para
inicialización: las muestras válidas no consumen ese presupuesto. El límite en
descendencia es una salvaguarda de ingeniería, porque el bucle de descendencia
original no tiene límite. Los fenotipos duplicados se rechazan de acuerdo con
el contexto: la población inicial evita duplicados y la generación compara
hijos con los fenotipos parentales, sin actualizar ese conjunto con hijos ya
aceptados durante la misma generación. El flujo configurado valida el fenotipo
con primitivas confiables, una pareja fija y RNG local; una prueba fallida causa
rechazo y regeneración. Es una aproximación determinista, no una réplica literal
de la prueba aleatoria original. Persistir cada intento rechazado y comparar
diferencialmente el ciclo completo GE siguen pendientes. El checkpoint permanece
en schema 11 y la identidad de dinámica avanzó a `ge-search-4`; checkpoints
previos no se reanudan bajo esta dinámica distinta.

Validación de esta actualización: 1,076 aprobadas, 8 omitidas; cobertura
90.56% de líneas y 81.83% de ramas. Ruff, formato (281 archivos), Mypy (186
módulos), smoke GE configurado y verificación de artefactos pasan. El gate de
ramas de 85% sigue pendiente.

### Diferencias científicas GE pendientes — auditoría estática 2026-12-04

La implementación actual usa `numpy.random.default_rng` y un dominio de codones
con extremo superior exclusivo; Morales utiliza RNG global de Python para
inicialización/selección, `randint` inclusivo y también RNG global de NumPy en
otros operadores. La evaluación GE actual deriva semilla por índice de instancia,
mientras la referencia entrega la misma semilla al solver. Estos cambios
favorecen aislamiento y control, pero no equivalen a la secuencia aleatoria de
Morales. Mantenerlos identificados como protocolo actual; no declararlos
reproducción exacta sin implementar un perfil compatible y una comparación
diferencial.

`GESearchResult.evaluations` cuenta entradas de candidatos enviadas al evaluador,
incluidos individuos cuyo frente ya estaba cacheado y que solo vuelven a rankearse.
No equivale a candidatos nuevos, ejecuciones MOEA ni evaluaciones objetivo. El
resultado persistido debe conservar unidades distintas y no llamar a ese valor
“evaluaciones MOEA”. Morales también persistía conjuntos de soluciones y
conteos de soluciones únicas/dominancia por candidato e instancia; recuperarlos
requiere verificar primero sus fórmulas exactas en el solver de referencia.
Los artefactos GE actuales tampoco contienen directamente la población inicial
efectiva por evaluación, todos los intentos rechazados ni una traza completa
pre/post reemplazo. Estas son brechas de trazabilidad; no afectan la conclusión
de que el ranking compartido funciona, pero impiden reconstruir todo el análisis
sin información adicional.

### 2026-12-04 — `b934f13`

`GESearchResult` distingue las entradas de candidatos de las evaluaciones
objetivo; el segundo contador es `None` cuando un evaluador genérico no lo
expone. Prueba vertical: 10 entradas y 12 evaluaciones objetivo. Validación:
765 aprobadas, 1 omitida, 90.23% de líneas y 82.03% de ramas; Ruff, formato y
Mypy aprobados. Los umbrales de revisión siguen registrando 13 módulos, 42
funciones y 3 clases excedidas.

Se corrigió un rótulo del diagrama de arquitectura que atribuía
«nadir · HV · rangos» en conjunto a un autor. La redacción actual refiere al
procedimiento observado y mantiene HV como indicador general. La búsqueda
textual adicional no encontró otras atribuciones directas de HV a ese autor en
el código, documentos versionados y diagramas inspeccionados.

### Caracterización semántica de operadores — corridas reducidas

Sobre el banco determinista de cuatro parejas, CX, PMX y OX se ejecutaron 20
veces cada uno (40 descendientes por operador), con semilla 42. Se observaron
40/40 descendientes válidos por operador; salidas únicas: 4, 12 y 16; clones
iguales a algún padre: 30, 14 y 20. Esto solo verifica el flujo del
caracterizador y sus salidas para ese banco pequeño; no demuestra propiedades
generales de los operadores ni superioridad relativa. El reporte JSON se
conserva localmente bajo `.artifacts/operator-characterization/`.

### Límites MOEA/D y calidad de ramas — `066c6c6`

Se probaron valores inválidos de particiones, vecinos y generaciones, y el
límite efectivo de direcciones de referencia para K=3. Resultado global:
770 pruebas aprobadas, 1 omitida, 90.37% de líneas y 82.31% de ramas. Ruff,
formato y Mypy pasan. El comando `check_branch_coverage.py --minimum 85`
confirma que el gate de ramas falla; no se reduce el umbral.

### Gramática versionada y muestreo — `fc799bb`

Se añadió una BNF sintética pequeña como fixture versionado y se reutiliza en
la prueba GE→ranking→MOEA/D con checkpoint. La CLI la muestreó con 64 genomas
de longitud 4 y semilla 42: 64 mapeos válidos, 64 genotipos únicos y 9
fenotipos. Las observaciones detalladas y los hashes están en
`docs/validation/local-validation.md`; el JSON de corrida no se versiona.

Validación del commit: `uv sync --locked --group dev`, 766 pruebas aprobadas y
1 omitida, 90.25% de líneas y 82.09% de ramas; Ruff, formato y Mypy pasan. La
gramática es exclusivamente sintética para integrar mapeo/caracterización; no
representa una reproducción de una gramática publicada. La falta de una
política aprobada para mapeos inválidos se mantiene fail-fast.

### Productividad de componentes recursivas — `01e7f32`

La clasificación ahora distingue componentes totalmente productivas,
totalmente no productivas y parcialmente productivas; se agregó una prueba
con resultado calculable manualmente. Se movió el conteo de recursividad
indirecta al módulo de grafos y el analizador quedó en 139 líneas. Validación:
771 aprobadas, 1 omitida; líneas 90.37%, ramas 82.31%; Ruff, formato y Mypy
aprobados. El gate de ramas de 85% sigue pendiente.

### Distribución módulo optimizada — `963f484`

La probabilidad exacta por residuo ahora usa cociente/resto, evitando tiempo
proporcional al tamaño del dominio de codones. La prueba compara con
enumeración manual en dominios pequeños y cubre un dominio de 32 bits.
Validación: 773 aprobadas, 1 omitida; líneas 90.37%, ramas 82.31%; Ruff,
formato y Mypy pasan. El umbral de ramas permanece sin alcanzar.

### Persistencia de random walk gramatical — trabajo derivado de `2ca8823`

La CLI `grammar random-walk` serializa ahora un artefacto versionado con la
identidad de gramática, semilla, genotipo inicial y observaciones, y permite
persistirlo con `--output`. La prueba comprueba repetibilidad y coincidencia
entre salida y archivo. Validación local: 774 aprobadas, 1 omitida; Ruff,
formato y Mypy aprobados. No se midió cobertura nueva para este cambio. Esta
entrega mejora trazabilidad y no completa la caracterización dinámica ni
constituye evidencia científica sobre gramáticas de investigación.

### Refactor local del CLI de gramáticas — `cd7284d`

`run_grammar_command` delega ahora las operaciones de muestreo y random walk
por caso de uso y comparte la resolución de identidad gramatical. La función
principal queda debajo del umbral de 30 líneas sin alterar las decisiones del
muestreo ni del random walk. En validación del commit: 774 aprobadas, 1
omitida; 90.39% de líneas y 82.33% de ramas; Ruff, formato y Mypy aprobados.
La revisión de tamaño aún reporta 13 módulos, 41 funciones y 3 clases sobre
sus umbrales. Gate de ramas de 85% pendiente.

### Identidad completa del archivo de ranking — `3bb77b1`

Los archivos históricos incorporan ahora identidad contextual, instancias en
orden, MOEA, semilla y presupuesto. Las funciones públicas de ranking validan
esta identidad, y los esquemas internos de estado GE y LLaMEA se versionaron
para rechazar snapshots antiguos con identidad incompleta. Pruebas negativas
cubren contexto, semilla, MOEA y presupuesto distintos. Validación: 778
aprobadas, 1 omitida; 90.38% de líneas, 82.32% de ramas; Ruff, formato y Mypy
aprobados. El gate de ramas y la verificación diferencial científica siguen
pendientes.

### Identidad y disponibilidad de feedback LLaMEA — `75f7427`

Cada feedback basado en ranking identifica el contenido del snapshot: cohorte,
contexto completo, frentes, nadir, HV, ranks y fitness. En la primera propuesta,
cuando el score singleton no es comparable, el artifact registra
`no_comparable_cohort` y no pasa el rango trivial al generador. La comparación
padre-hijo continúa utilizando la misma cohorte científica. Se versionó el
checkpoint por el nuevo campo. Validación: 779 aprobadas, 1 omitida; 90.41% de
líneas y 82.38% de ramas; Ruff, formato y Mypy aprobados. El gate de ramas
(85%) sigue pendiente y las políticas de protocolo externo no se consideran
caracterizadas por estas pruebas.

### Revisión de seguimiento — código `75f7427`, HEAD documental `80d3adf`

Los smokes de bajo presupuesto sí se ejecutaron antes de este HEAD: GE por API
con gramática sintética, MOEA/D, dos objetivos, población 3, una generación y
semilla 42; GE con población 2 y dos generaciones más evaluación MOEA/D de una
generación; y LLaMEA con dos propuestas de replay, evaluación de cohorte,
MOEA/D y comparación continua frente a reanudada. También existen corridas
clásicas CLI para CX/PMX/OX y MOEA/D de tres objetivos. Son verificaciones de
integración con datos sintéticos, no búsquedas de calidad, evaluación sobre el
split 80/20 ni equivalencia con código de referencia. Los manifiestos clásicos
y la semántica de generaciones del demo tienen las limitaciones descritas en
`docs/validation/local-validation.md`.

Medición estática del paquete fuente correspondiente al código de `75f7427`
(HEAD `80d3adf` solo añade documentación): `scripts/check_code_size.py` encontró
14 módulos >150 líneas, 43 funciones >30 líneas y 3 clases >100 líneas.
Lizard 1.22.1 (`lizard -l python -C 10 -i -1 src/mohh`) reportó 8.704 NLOC,
541 funciones, CCN media 4,7 y 52 advertencias (CCN >10 según la regla
configurada). Los casos de mayor
riesgo deben revisarse por cohesión y responsabilidad antes de dividirlos; las
alertas no son una instrucción de fragmentar automáticamente. Complejidad
cognitiva, duplicación del código actual, fan-in/fan-out y ciclos medidos
siguen sin tener evidencia actual asociada a este HEAD. CI aplica el límite
ciclomático de Ruff y gates de cobertura, pero el último resultado verificado
permanece en 90,41% de líneas y 82,38% de ramas: falla el mínimo de ramas de
85%. Por tanto, el estado sigue siendo 0/26 incrementos aceptados hasta cerrar
las puertas científicas y de integración definidas en `11-incrementos.md`.

### Refactor de contratos y composición GE — `d870250`, `196194d`

`MappingResult.__post_init__` delega sus validaciones a cuatro helpers
cohesivos, conservando el orden y los mensajes de error. `build_report` separa
validación y serialización. La integración `run_configured_ge` compone
MOEA/D, NSGA-II o SMS-EMOA mediante el registro existente y devuelve la
clasificación de la cohorte usada para el último reemplazo. Verificación en
`196194d`: 787 pruebas aprobadas, 1 omitida; 90,52% líneas, 82,49% ramas;
Ruff y Mypy pasan. El gate de ramas falla. Tamaños: 14 módulos, 42 funciones
y 3 clases sobre umbrales; Lizard: 8.808 NLOC, CCN media 4,7 y 50
advertencias. Los detalles están en `docs/validation/local-validation.md`.

El flujo GE continúa disponible como API programática. No existe aún un caso
de uso CLI/configurado y persistido que ejecute una búsqueda GE/LLaMEA, y el
smoke no usa operadores nuevos ni datos del split 80/20. El resultado no
acepta incrementos por sí mismo ni acredita equivalencia científica.

### Seguimiento de evaluación final y resultados MOEA — `0c3dd8d`

El artefacto MOEA v2 preserva la población inicial evaluada y sus objetivos,
además de los tiempos de preparación del adaptador y ejecución de `pymoo`; se
mantiene lectura del esquema v1. El contrato valida que las dimensiones de
decisión coincidan entre cohortes inicial y final. Los snapshots de evaluación
final excluyen las duraciones de su identidad para que ruido de reloj no cambie
la identidad científica. Capturar la cohorte inicial agrega trabajo al tiempo
medido de ejecución; ese overhead no consume RNG ni evaluaciones objetivo.

Validación de `0c3dd8d57be090a39bf0d63ff717d553a3bb5982`: 1,031 pruebas
aprobadas, 3 omitidas; 90.99% de líneas y 82.57% de ramas. Ruff, formato y Mypy
pasan; el gate de ramas (85%) sigue pendiente. El smoke integrado con
`qwen2.5-coder:7b-instruct` y dos instancias KC del split test completó los
cuatro marcos, 16 corridas y 384 evaluaciones objetivo; no constituye búsqueda
de calidad ni equivalencia con el protocolo de referencia. Artefactos locales
verificados: 13, en el experimento identificado por
`868022221671810474e99cb016006b266013f5b29bf71964ed58f63fcbbf26be`.

### Pooling de evaluadores y cohortes iniciales — `9b3a707`

La evaluación final acepta más de un MOEA evaluador por marco. El consolidado
y la normalización siguen agrupados por marco, instancia y presupuesto; las
median runs conservan el agrupamiento por candidato, MOEA y configuración. La
identidad de observación distingue método/modelo generador, operador,
representante, mutación, probabilidades y configuración del evaluador cuando
esos valores se conocen. El muestreo inicial registra identificador de grupo,
configuración, semilla, hash y tipo de datos.

Una cohorte compartida se compara por contenido, forma y dtype; poblaciones u
objetivos diferentes con el mismo identificador se rechazan. No se fuerza el
emparejamiento entre grupos con identidades distintas. Las pruebas sintéticas
verifican dos MOEAs en el mismo marco y la selección independiente de medianas.

Validación: 1,036 pruebas aprobadas y 3 omitidas; cobertura 90.97% de líneas y
82.55% de ramas. Ruff, formato y Mypy pasan. El smoke con modelo Ollama local y
dos instancias reales KC completa 16 corridas, 384 evaluaciones objetivo, los
cuatro marcos y 13 artefactos verificados. La corrida local está registrada
bajo `.artifacts/final-evaluation-multi-moea/`; no se versiona.

Estado: pooling de evaluadores y validación de cohortes iniciales implementados.
Los checkpoints multi-presupuesto y la publicación de series finales también
están conectados: el smoke local ejecutó 16 corridas MOEA/D, capturó tres
presupuestos por corrida y verificó 48 observaciones y 12 snapshots. Sigue
pendiente validar el pooling con varios MOEAs en un mismo experimento real,
completar la comparación diferencial y alcanzar el gate de ramas. No se declara
equivalencia del protocolo completo ni se acepta por ello el incremento de
evaluación final.

### Checkpoints multi-presupuesto — completado en perfil reducido

Los adaptadores pymoo de MOEA/D, NSGA-II y SMS-EMOA pueden capturar varios
estados en una sola ejecución y conservarlos en el artefacto de resultado. El
presupuesto nominal sigue la conversión histórica a generación; los
checkpoints registran el contador real y distinguen snapshot capturado de
presupuesto nominal alcanzado. Los snapshots pueden expandirse en
observaciones finales, y los marcos se calculan y persisten por separado para
cada presupuesto. Pruebas enfocadas pasan (127), Ruff y Mypy pasan.

Validación: 1,052 pruebas aprobadas, 3 omitidas; cobertura 90.53% líneas y
81.78% ramas. Ruff, formato y Mypy pasan. El smoke con Ollama local produjo 16
corridas, 48 observaciones de tres presupuestos, 12 snapshots de marco y 384
evaluaciones objetivo reales. Las pruebas comprueban persistencia, reintento
idempotente, configuración GE serializada y no interferencia para los tres
MOEAs registrados.

Pendiente: caracterización diferencial completa contra la implementación
científica fijada. Los presupuestos nominales siguen la conversión histórica a
generaciones; los artefactos guardan además el contador real, por lo que no se
interpreta el nombre nominal como garantía de haber ejecutado exactamente ese
número de evaluaciones.

### Pooling real de evaluadores — 2026-12-04

El smoke con modelo local ya evalúa GE, LLaMEA, CX y PMX mediante MOEA/D y
NSGA-II sobre las dos instancias KC reservadas. Una población se muestrea una
vez por instancia y repetición y se inyecta a ambos evaluadores; el validador
comprueba igualdad de soluciones y objetivos iniciales. Los identificadores
de ejecución incluyen explícitamente candidato, instancia, repetición,
semilla y evaluador; la configuración de evaluación distingue el operador
como artefacto sin etiquetarlo como CX.

Evidencia de esta corrida: 32 ejecuciones, 96 checkpoints (tres presupuestos
por ejecución), 12 snapshots y 768 evaluaciones objetivo. La suite completa
pasó (1,052 aprobadas, 3 omitidas); cobertura 90.53% de líneas y 81.78% de
ramas; Ruff, formato y Mypy pasaron. El pooling está verificado en perfil
reducido con datos reales. La equivalencia diferencial completa sigue
pendiente y la cobertura de ramas continúa por debajo del objetivo de 85%.

### Diferencial de evaluación final con la fuente fijada — 2026-12-04

La prueba `tests/test_morales_final_differential.py` toma el checkout cuyo HEAD
es `e68afe1fef6ea18b8fe6ad8d16d9a3bcb0e49bf1` y ejecuta funciones originales
extraídas de su árbol para comparar frentes después de `comprobate`, límites,
normalización, HV por observación y mediana. Cuatro casos pasan para todos los
marcos con MOEA/D y NSGA-II, incluyendo mediana con tres y cuatro repeticiones.
La referencia `[1.1, 1.1]` de Morales se compara exactamente en dos objetivos;
los casos de tres y cuatro objetivos verifican la extensión que replica 1.1
por dimensión. El checkout y los archivos fuente deben coincidir con el
commit; la prueba se activa con `MORALES_REFERENCE_ROOT`. La comparación
diferencial del algoritmo de búsqueda GE, los solvers completos y sus métricas
históricas sigue pendiente.

Verificación combinada posterior: `MORALES_REFERENCE_ROOT` apuntó al checkout
fijado y `MOHH_OLLAMA_MODEL=qwen2.5-coder:7b-instruct` ejecutó el smoke real.
Pytest completo: 1,059 aprobadas y 1 omitida; cobertura 90.59% de líneas y
81.83% de ramas (1,936/2,366). Ruff, formato (278 archivos) y Mypy (184
módulos) pasaron. La corrida produjo 32 ejecuciones, 96 observaciones, 12
snapshots y 768 evaluaciones objetivo. La prueba diferencial ejercita medianas
impares, pares y empates. La rama de búsqueda GE aún no tiene prueba
diferencial completa.
