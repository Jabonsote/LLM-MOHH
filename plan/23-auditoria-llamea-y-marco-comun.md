# Ampliación de la meta — LLaMEA, marco común y fidelidad científica

## Propósito

Ampliar el checkpoint de continuidad con la auditoría entregada el 2026-12-05.
El resultado esperado es un framework funcional de inicio a fin, compatible,
adaptable y estable, que preserve las reglas científicas de Morales. La
generación GE y LLaMEA puede diferir; la evaluación de su desempeño debe usar el
mismo servicio y contexto científico.

## Referencias fijadas

| Fuente | Commit | Uso |
|---|---|---|
| `AdrianMP1/MOHH-Specialized-Operators` | `e68afe1fef6ea18b8fe6ad8d16d9a3bcb0e49bf1` | Búsqueda, fitness, ranking, MOEA y evaluación final |
| `Jabonsote/mohh` (cluster) | `bc3bed22279f13928561e85d4b56b3396e79866a` | Funcionalidad de LLaMEA, proveedores, prompts, priors y costes |
| `Jabonsote/LLM-MOHH` | HEAD efectivo en cada incremento | Implementación que se audita y modifica |

Cluster no es oráculo del fitness: su normalización/clipping durante búsqueda,
ranking de panel y desempate por HV no sustituyen el ranking de Morales.

## Contratos científicos que no deben cambiar accidentalmente

1. Los candidatos pendientes se evalúan mediante el evaluador compartido.
2. Los frentes válidos de entrenamiento actualizan el archivo histórico por
   instancia; los candidatos rechazados no pierden su contribución histórica.
3. El HV de búsqueda usa el nadir histórico crudo común a la cohorte.
4. El ranking de cada instancia ordena HV descendente y promedia posiciones en
   empates; el fitness es la media de ranks y se minimiza.
5. Búsqueda y evaluación final son protocolos separados. La normalización,
   `comprobate`, referencia 1.1 y medianas pertenecen a evaluación final.
6. Métricas auxiliares, duplicación, coste y diversidad no alteran el fitness.
7. LLaMEA compara incumbente y propuesta en el mismo snapshot; nunca compara
   scores de cohortes incompatibles.
8. Empate y aceptación de LLaMEA son política de reemplazo explícita, no una
   extensión silenciosa del fitness de Morales.

## Trabajo añadido a la meta

Los estados describen la evidencia actual, no una promesa. Revalidar contra el
HEAD al iniciar cada actividad.

| Área | Estado inicial | Cierre requerido |
|---|---|---|
| Fitness común Morales | PARTIAL | Diferencial por instancia, archivo, nadir, HV, ranks, empates y media de ranks contra el código fijado |
| Contexto compartido | PARTIAL | Incluir todas las condiciones que cambian resultados y demostrar poblaciones iniciales efectivamente emparejadas |
| LLaMEA end-to-end | PARTIAL | Priors opcionales, generación, extracción, evaluación común, ranking conjunto, aceptación, persistencia y reanudación |
| Strong priors | PARTIAL | La configuración permite priors relativos; el runner evalúa inicial+priors juntos, selecciona el menor score y persiste el screening. La recuperación reinicia la cohorte completa en un run con lineage, validando identidad y artefactos; sigue pendiente el reanálisis por candidato |
| Estrategias generativas | UNVERIFIED | Recuperar/refactorizar `create` y `refine`; registrar por separado la fuente del prompt y el incumbente con el que compite la propuesta |
| Feedback habilitado | PARTIAL | El prompt incluye ID del snapshot/scores y el resultado persiste contexto/valores; faltan escalado y validación con proveedores/replay |
| Feedback deshabilitado | PARTIAL | Persiste motivo y repair metadata sin scores; falta validar filtración indirecta por historial, nombres, instrucciones y resultados |
| Fallos LLM | PARTIAL | Truncado, error proveedor, parseo, contrato, política de seguridad, ejecución y fallo MOEA tienen estados distintos; preservar incumbente y continuar si procede |
| Selección LLaMEA | PARTIAL | Comparar padre e hijo en un único snapshot; persistir decisión ante aceptación y rechazo; aplicar política explícita de empate |
| Priors y fitness | PARTIAL | Scores de screening separados del score de búsqueda; falta reanálisis detallado y reanudación de priors sin repetir MOEA |
| Costos y presupuestos | PARTIAL | Contabilizar solicitud lógica, intentos, respuestas, tokens, coste, candidatos y evaluaciones objetivo; terminar controladamente |
| Proveedores | PARTIAL | Verificar Ollama, vLLM y proveedores soportados, parámetros/endpoint, retries, timeout, respuesta, uso, replay y reanudación |
| Cooperación | PARTIAL | La evaluación por lotes calcula snapshots separados y agrega fitness, pero no hay ledger persistente cooperativo por MOEA/instancia |
| Persistencia de búsqueda | PARTIAL | Reconstruir incumbente/propuesta, frentes, archivo, nadir, HV/ranks, snapshot, decisión, genealogía y costes sin repetir MOEA/LLM |
| Artefactos de operador | PARTIAL | GE exporta representantes content-addressed y la CLI final resuelve artefactos GE/LLaMEA por hash; falta validar el ciclo de producción completo y sandbox/IPC extremo a extremo |
| Evaluación final | PARTIAL | Cuatro marcos, pooling de evaluadores, dimensiones completas, población común, presupuestos, mediana superior y diferencial con Morales |

## Auditoría paralela del HEAD `9ec7df0`

La revisión de priors y cooperación confirmó lo siguiente:

- **Strong priors: PARTIAL.** La configuración acepta fuentes opcionales,
  evalúa candidato inicial y priors en una sola cohorte, selecciona el menor
  score y conserva el reporte/hash de cada fuente. El seleccionado se vuelve a
  evaluar como `llamea:initial`, por lo que su score de screening no se mezcla
  con el score de búsqueda. Falta reanudar el screening y reconstruirlo sin
  repetir MOEA.
- **Cooperación por lote: PARTIAL.** Hay evaluación/snapshots independientes
  por MOEA, media de fitness configurable y equivalencia estática de un MOEA.
  No hay ledger histórico cooperativo persistente ni reproducción de decisiones
  multi-iteración. El agregador inyectable debe validar también cohortes iguales;
  la etiqueta del snapshot debe coincidir con su MOEA efectivo.
- **Reanudación de priors y cooperación: NOT_IMPLEMENTED.** Faltan catálogo,
  cursor/orden y resultados vinculados a snapshots, así como restauración sin
  volver a ejecutar MOEAs.
- Estas conclusiones son inspección estática; no equivalen a una prueba de
  fidelidad científica ni cambian los criterios de aceptación.

### Revisión supervisora de riesgos científicos

- **Semillas por instancia: UNVERIFIED / FAIL como equivalencia demostrada.**
  La semilla actual se deriva de la posición de la instancia en el manifiesto;
  reordenarlo puede cambiar resultados. Falta contrastar el flujo real de
  semillas contra Morales y persistir la población efectiva.
- **Política GE para mappings inválidos: PARTIAL.** Los productores reintentan
  y filtran candidatos antes de evaluar; agotado el límite, la búsqueda falla.
  Falta decidir/replicar el tratamiento del protocolo y guardar cada intento y
  causa sin confundirlo con fallo de MOEA.
- **Fallos de propuesta LLaMEA: PARTIAL.** Errores normalizados como
  `LlmProviderError`, parseo y validación se checkpointan sin cambiar incumbente
  ni score. La etapa, solicitud, recepción de respuesta y política de reintento
  quedan registradas; el presupuesto de reintentos persiste al reanudar y los
  errores marcados como no reintentables no se vuelven a solicitar. Falta un
  ledger append-only de solicitudes/intentos/respuestas que sobreviva a la
  terminación del proceso, además de política y recuperación para fallos MOEA.
- Los fallos de evaluación de cohorte ahora se exponen como
  `LLaMEAEvaluationError`, con IDs y tipo de causa; la ejecución configurada
  registra etapa `evaluation` y termina sin resultado de fitness. El checkpoint
  anterior conserva el incumbent. No se reintenta automáticamente: sigue
  pendiente clasificar errores transitorios y verificar posibles efectos
  parciales del MOEA.
- **Feedback: PARTIAL.** El proveedor puede incluir contexto/scores y acepta un
  renderer; falta una prueba directa del renderer predeterminado y una prueba
  negativa de filtración indirecta cuando feedback está desactivado.
- **Contabilidad GE: PARTIAL.** El contador llamado `evaluations` cuenta
  miembros de cohorte, incluidos padres evaluados; separar candidatos nuevos,
  evaluaciones MOEA, intentos rechazados y participaciones de ranking.
- **Población inicial GE/LLaMEA: PARTIAL.** GE conserva snapshots por instancia
  y valida hash, forma y tipo. LLaMEA ahora conserva esos snapshots en su
  checkpoint y exige cobertura completa para evaluaciones nuevas; compara
  candidatos dentro de su propio contexto. Los checkpoints históricos de
  esquema 5 se migran marcando explícitamente la evidencia previa como
  `legacy_unavailable`, sin inventarla. Esto no demuestra igualdad entre GE y
  LLaMEA ni equivalencia con el muestreo de Morales; falta compartir un artefacto
  de población inicial entre ambos evaluadores cuando el protocolo lo requiera.
  El muestreador fijo pasó a ser compartido por la infraestructura MOEA y GE
  expone sus snapshots en `GESearchExperimentResult`; ambos son puntos de
  integración, pero aún no existe un plan/orquestador que suministre una misma
  cohorte antes de iniciar las dos búsquedas.
- **Presupuesto y captura final: PARTIAL.** En Morales, `EVAL_BUDGETS` expresa
  evaluaciones objetivo; `MyCallback` las convierte en generación mediante
  `max(1, budget // population_size)` y toma varios snapshots durante una misma
  ejecución. La implementación actual conserva esa fórmula y ahora valida el
  calendario por presupuesto, evaluador, configuración e instancia, permitiendo
  generaciones distintas cuando cambia el tamaño poblacional por instancia.
  La prueba diferencial contra el commit fijado verifica cinco casos del
  procesamiento de frentes, pero todavía no compara ejecuciones crudas de los
  solvers en ambos repositorios.
- **Emparejamiento final: PARTIAL.** La validación exige coherencia de identidad
  del sampler y grupo inicial entre evaluadores emparejados dentro del mismo
  estrato de repetición y población. Si los tamaños efectivos difieren, se
  conservan como estratos distintos; hace falta que el plan experimental
  suministre explícitamente el banco o plan común antes de ejecutar los MOEAs.
- **Sandbox LLaMEA: PARTIAL.** La evaluación final resuelve fuentes desde
  artefactos verificados y crea el adaptador aislado; la CLI hace preflight del
  sandbox antes de evaluar. Falta validar el flujo completo de generación,
  resolución, IPC y evaluación de producción.
- El supervisor prioriza semillas y transiciones de fallos antes de ampliar
  métricas. Las referencias de código y los casos pendientes quedan listados
  aquí; verificar que aún corresponden al HEAD antes de editarlos.

### Corrección de composición de feedback

El renderer predeterminado ahora incluye contexto y scores del snapshot cuando
la política está activa. La composición acepta renderer inyectado; si existe
`feedback_factory` sin generador que soporte feedback, la búsqueda lo rechaza
al inicio. Cuando la política es `disabled`, se manda exactamente el prompt
base y se omite el renderer personalizado. Pruebas mock comparan hashes del
prompt efectivo. Este cierre es parcial: no valida aún los datos indirectos de
historial ni el comportamiento en todos los proveedores reales.

## Diseño de generación y comparación LLaMEA

Cada iteración debe persistir, como mínimo:

- `incumbent_id`, `proposal_id` y `operator_artifact_id` distintos.
- Estrategia: `create`, `refine` u otra registrada; `prompt_parent_id` no se
  confunde con `incumbent_id`.
- Cohorte y snapshot utilizados para el fitness de ambos.
- Resultados por instancia, archivo/nadir versionado, HV, rank y fitness.
- Política y resultado de aceptación, motivo y nuevo incumbente.
- Feedback solicitado, aplicado y enviado; identidad de los datos fuente.
- Consulta, intentos, respuesta original, tokens, latencia, costo y estado.
- Artefactos y errores necesarios para repetir el análisis sin otra consulta.

El presupuesto inicial consumido por priors se reporta aparte de consultas LLM,
pero cuenta como trabajo de evaluación. Si el incumbente ya dispone de una
evaluación compatible, solo se evalúa la propuesta pendiente; si cambia el
contexto, ambos se vuelven a comparar en un contexto común o la comparación se
rechaza.

## Fallos y política de continuidad

- Una respuesta truncada o inválida no recibe HV, rank ni fitness sintético.
- Un error del proveedor no se registra como operador de bajo desempeño.
- Una propuesta no evaluable no reemplaza al incumbente.
- La búsqueda continúa mientras exista presupuesto y el error sea recuperable;
  cualquier parada se registra con causa, etapa y contadores.
- No publicar ranking parcial si faltan instancias necesarias.
- Los reintentos pertenecen al mismo request lógico, pero tienen identidad y
  coste propios.
- Una corrida con presupuestos MOEA no alcanzados se marca `partial`, conserva
  evidencia capturada y no publica marcos incompletos como completos.

### Estado implementado en el núcleo LLaMEA

- `LLaMEAConfig.generation_retries` limita fallos de propuesta de proveedor,
  validación o parsing. El valor predeterminado es cero.
- El contador usa los fallos persistidos de la iteración; reanudar no reinicia
  el límite. Cada solicitud iniciada consume el ordinal y recibe un nuevo
  `request_id`. Un fallo declarado no reintentable impide una repetición tras
  reanudar.
- Estos fallos se guardan en el estado/checkpoint con iteración, índice de
  reintento, etapa y tipo de excepción. No incluyen candidato ni score ficticio.
- El incumbente, score, ranking y número de iteraciones completadas permanecen
  intactos durante un fallo de generación. El error se propaga después de
  persistir el checkpoint si el reintento no procede o el presupuesto se agota.
- Los errores de proveedor normalizados se registran como fallos de generación,
  con código de error y estado de retryabilidad; no se capturan excepciones
  genéricas ni fallos de identidad de replay.
- El checkpoint `llamea-search-state-5` persiste retryabilidad y mantiene
  lectura compatible con esquemas 3 y 4; los checkpoints antiguos no inventan
  esa información.
- La restauración de checkpoints de esquema 3 requiere usar la política
  predeterminada de cero reintentos, pues el checkpoint histórico no guardaba
  esa configuración.

### Poblaciones iniciales en evaluación final

- Las observaciones finales conservan la población y objetivos iniciales; el
  validador compara su contenido exacto entre tratamientos emparejados.
- El emparejamiento se hace dentro de estratos de repetición, configuración de
  muestreo y tamaño de población. Por tanto, MOEAs con tamaños efectivos
  distintos pueden participar en el mismo marco sin declarar iguales cohortes
  de diferente tamaño. Las comparaciones entre candidatos del mismo estrato
  siguen exigiendo la misma población y objetivos iniciales.
- Esto verifica el contenido del protocolo configurado; no demuestra que el
  muestreador final reproduzca la inicialización de Morales. Esa comparación
  requiere el checkout original fijado y casos diferenciales.

## Feedback: controles experimentales

Los perfiles con y sin feedback son tratamientos distintos.

| Control | Feedback activo | Feedback inactivo |
|---|---|---|
| Métricas incluidas | Campos y snapshot explícitos | Ningún dato de desempeño |
| Prompt persistido | Mensajes exactos enviados | Mensajes exactos enviados |
| Historial | Referencias y procedencia verificables | Excluir resúmenes/ranks que filtren calidad |
| Validación | Rechazar score desactualizado, ajeno o sin snapshot | Rechazar cualquier campo derivado de desempeño |
| Selección evolutiva | Fitness común de Morales | El mismo fitness común de Morales |

El test debe inspeccionar el prompt efectivo, no solo la configuración declarada.

## Cooperación y extensibilidad

- Mantener archivos de búsqueda independientes por MOEA e instancia.
- Calcular primero el fitness de Morales dentro de cada MOEA.
- Definir y versionar la agregación entre MOEAs sin fusionar archivos ni cambiar
  el fitness base.
- El caso de un MOEA debe reproducir el modo no cooperativo con las mismas
  semillas, cohortes y decisiones.
- GE, LLaMEA, CX y PMX comparten validación semántica y evaluación final;
  adaptadores específicos no duplican ranking, persistencia ni protocolo MOEA.
- Proveedores, estrategias generativas, métricas y formatos deben poder
  añadirse detrás de contratos pequeños sin cambiar el núcleo científico.

## Pruebas nuevas exigidas por esta ampliación

| ID | Verificación |
|---|---|
| LLMEA-PRIOR-01 | Varios priors evaluados en un mismo contexto y sus frentes entran al histórico |
| LLMEA-PRIOR-02 | Coste de prior contado y score no atribuido a otro operador |
| LLMEA-GEN-01 | `create` y `refine` registran prompt-parent e incumbente por separado |
| LLMEA-FEEDBACK-01 | Feedback habilitado llega al prompt efectivo con IDs fuente |
| LLMEA-FEEDBACK-02 | Feedback obsoleto, ajeno o sin snapshot se rechaza |
| LLMEA-FEEDBACK-03 | Perfil sin feedback no expone métrica ni resumen derivado |
| LLMEA-FAIL-01 | Truncado, fallo proveedor, extracción, contrato, sandbox y MOEA no reciben fitness ficticio |
| LLMEA-FAIL-02 | Propuesta fallida conserva incumbente y la búsqueda consume presupuesto de forma controlada |
| LLMEA-SELECT-01 | Padre/hijo se rankean juntos en el mismo snapshot |
| LLMEA-SELECT-02 | Rechazo conserva historial y persiste fitness actualizado del incumbente |
| LLMEA-SELECT-03 | Empate sigue la política declarada, sin desempate de HV implícito |
| LLMEA-REPLAY-01 | Replay reproduce prompts, respuestas, decisiones y contadores |
| COOP-01 | Ledger aislado por MOEA e instancia |
| COOP-02 | Un MOEA cooperativo equivale a su ejecución individual |
| COOP-03 | Tres MOEAs agregan fitness sin fusionar sus archivos |
| COMMON-01 | Un operador común por GE y LLaMEA produce el mismo resultado bajo contexto idéntico |
| PERSIST-01 | Reanálisis reconstruye decisión sin consultar LLM ni repetir MOEA |

Las pruebas deben usar mocks/replay o modelos locales pequeños. No realizar
llamadas pagadas ni usar test para diseñar feedback, prompts o políticas.

## Criterio de ingeniería

- Revisar el estado y el tamaño antes de añadir una abstracción.
- Mantener funciones, variables y módulos con una responsabilidad identificable;
  respetar los límites documentados de tamaño sin dividir artificialmente.
- Evitar duplicar el fitness o los procedimientos de Morales.
- Versionar contratos, configuración y artefactos; las opciones experimentales
  deben ser explícitas y reproducibles.
- Ejecutar prueba dirigida, regresión completa, Ruff, formato, Mypy, arquitectura
  y validación científica pertinente después de cada cambio de núcleo.
- Mantener evidencia por HEAD/commit y registrar skips y gates fallidos.
- No afirmar fidelidad, compatibilidad o estabilidad solo porque el flujo termina:
  exigir pruebas diferenciales, replay, checkpoint/reanudación y artefactos
  verificables.

## Próxima secuencia consolidada

1. Verificar el árbol, ejecutar la suite y preservar evidencia del checkpoint.
2. Auditar y demostrar diferencialmente semillas, poblaciones iniciales,
   inicialización, mapping inválido, regeneración, duplicados y reemplazo GE.
3. Añadir transiciones explícitas a fallos recuperables de LLaMEA: conservar
   incumbente, contabilizar intento y continuar sin fitness ficticio.
4. Terminar evaluación final parcial, checkpoints y artefactos verificables.
5. Integrar strong priors, estrategias create/refine y persistencia del feedback
   en perfiles activos e inactivos; validar la ausencia de filtraciones.
6. Ligar artefactos GE/LLaMEA al contenido ejecutable y verificar el IPC del
   sandbox sin ejecutar código generado en el coordinador.
7. Cerrar cooperación histórica por MOEA/instancia y validar modo single-MOEA.
8. Ejecutar una integración reducida completa con instancias reales autorizadas,
   modelo local pequeño y presupuestos/repeticiones reducidos.
9. Completar diferencial de búsqueda/evaluación con Morales y recuperar métricas
   originales/persistencia que falten.
10. Solo entonces aceptar incrementos y ampliar experimentos.
