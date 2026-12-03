# Tareas, estados, checkpoints y reproducibilidad

## Contratos y planificación

El coordinador produce un plan inmutable de tareas científicas con identidad estable (`08-identidad-datos.md`) y dependencias explícitas, sujeto a presupuestos globales. Cada intento recibe una especificación sin credenciales ni autoridad para escribir resultados científicos. El backend gestiona el ciclo de vida; el coordinador valida artefactos y decide aceptación. `submit`, `status`, `cancel`, `collect` y `reconcile` son operaciones propuestas del puerto, sin obligar a SLURM y local a tener idénticos mecanismos internos. Plan local y clúster comparten la lógica científica; su equivalencia solo se declara tras pruebas.

```mermaid
sequenceDiagram
  participant U as Investigador
  participant C as Coordinador confiable
  participant E as Ejecutor
  participant W as Worker aislado
  participant S as Almacén
  U->>C: validar / resolver / planificar
  C->>S: manifiesto y tareas
  C->>E: JobSpec y límites
  E->>W: iniciar intento sin secretos
  W-->>E: salida acotada
  E-->>C: estado e identificadores
  C->>C: validar salida y calcular métricas
  C->>S: publicar resultado aceptado + hashes
```

El cálculo de objetivos y fitness se mantiene confiable; si el costo del canal por invocación exige un diseño diferente, documentar límites de confianza, amenazas y validación antes de aceptarlo. No confiar en el estado del scheduler para afirmar validez científica: validar existencia, esquema, integridad y relación con tarea/intento. Sin garantías suficientes de aislamiento, negar ejecución de código no confiable.

## Estados e idempotencia

Estados de **intento** propuestos:

```mermaid
stateDiagram-v2
  [*] --> Pending
  Pending --> Queued
  Pending --> Cancelled
  Queued --> Running
  Queued --> Failed
  Queued --> Interrupted
  Queued --> Cancelled
  Running --> Completed: salida verificada
  Running --> Failed
  Running --> Interrupted
  Running --> Cancelled
```

Todos los estados finales son terminales; reintento crea otro `attempt_id`, nunca `Completed → Running`. Pendiente/en cola/en ejecución pueden fallar por error de planificación o infraestructura; conciliación puede observar estados intermedios ausentes y debe registrar evidencia. La **tarea lógica** resume sus intentos: pendiente, activa, completada con un único resultado aceptado, fallida, interrumpida o cancelada. Run: creado → planificado → activo → completado/fallido/interrumpido/cancelado; `resume` crea nuevos intentos de tareas pendientes/interrumpidas bajo el mismo run si su checkpoint y política lo permiten, sin reabrir intentos terminales. La transición exacta de un run interrumpido a activo requiere un evento de recuperación auditado; un run completado es terminal, la repetición usa nuevo run.

Publicar resultados con compromiso único por `(run_id, task_id)` y control de concurrencia apropiado al filesystem o almacén; dos intentos completados compiten, solo uno se acepta. Otros quedan archivados con su costo; si difieren, registrar conflicto y bloquear la consolidación hasta una política aprobada. `rename` atómico por sí solo no proporciona exclusión mutua ni semántica durable universal; verificar garantías de montaje, sincronización de datos y directorio, cierre por crash y recuperación. Workers escriben shards temporales; un coordinador valida y publica; CSV nunca coordina workers. Ante timeout LLM no se puede garantizar exactamente una vez: usar clave de idempotencia si el proveedor la admite, registrar solicitud e intento incierto, reintento y costo potencial, sin prometer ausencia de facturación duplicada.

## Checkpoint y recuperación

Checkpoint versionado y autenticado por hash vinculado al experiment/run, commit/árbol, lock, datasets y protocolo: población ordenada e identidades, genomas/fenotipos, generación y fase interna de transición, historial, cohortes, frentes acumulados y nadir por MOEA/instancia, HV/ranks/fitness pre y post reemplazo, RNG de Python/NumPy/pymoo y búsqueda, presupuesto reservado/consumido, tareas e intentos/artefactos aceptados, consultas LLM y respuestas o solicitud incierta. Serialización segura sin pickle de origen no confiable; definir formatos para estado RNG y migraciones en cada versión.

Escritura temporal, sincronización y publicación atómica solo donde se verifique, con checksum, anterior checkpoint conservado y recuperación ante disco lleno o crash. Reinicio verifica identidad, versión y hashes, concilia trabajos activos y resultados publicados, no repite tareas aceptadas, y reserva recursos una sola vez. No reanudar con código/datos incompatibles sin migración explícita. Prueba determinista esencial: generaciones 1–10 continuas frente a 1–5 + checkpoint + 6–10, comparar población, estado RNG, rankings, artefactos científicos y costos; con replay LLM registrado. No esperar mismas respuestas de llamadas remotas independientes.

## Aleatoriedad y replay

Baseline: conservar orden, seeds, generadores y efectos del código de Morales caracterizado; no sustituirlo con derivación nueva. Extensión opcional: función versionada de derivación de semilla desde master seed e identidad lógica de tarea, con dominio para búsqueda, MOEA, operador e instancia y mapeo acotado al RNG de cada biblioteca; especificar colisiones, rangos y vectores de prueba. No derivar circularmente task_id de una seed que a su vez depende del task_id: derivar desde clave científica de tarea sin seed, después incluir seed en task_id final. La estabilidad frente al orden de planificación debe probarse.

La independencia del orden de finalización no es automática: usar barreras y orden canónico de incorporación cuando el protocolo lo permita; el baseline debe mantener su orden original. Un modo asíncrono dependiente de finalización debe formar parte del protocolo y su identidad. Guardar solicitudes/respuestas LLM, versión de prompt/modelo, configuración, tokens, errores y reintentos bajo controles de privacidad; redactar secretos sin alterar silenciosamente el material necesario para replay, y definir acceso/retención. `replay` consume registros verificados y no llama a proveedor; respuestas no disponibles o modificadas producen fallo explícito.
