# Seguridad, ejecución, recursos y persistencia

## Modelo de amenazas

El operador generado y la respuesta LLM son entrada adversaria. El coordinador, credenciales, cálculo de objetivos/indicadores, selección y almacenamiento de resultados son confiables; el worker no lo es. Riesgos: robo de secretos, red, lectura/escritura arbitraria, procesos hijos, agotamiento CPU/RAM/disco, escape, salidas falsas, manipulación de fitness, prompt injection y respuestas malformadas. Incluso un worker aislado puede mentir sobre su salida: validar estructura y permutación y volver a calcular objetivos/fitness en el lado confiable. El código no decide métricas ni escribe directamente en el almacén de resultados.

Exigir aislamiento verificable de filesystem, usuario, red, procesos, CPU, RAM, tiempo y almacenamiento, entorno mínimo sin credenciales, canales acotados, limpieza y límites impuestos por el sistema operativo. AST, `eval`, `exec`, señales o un subprocess por sí solos no son sandbox. Evaluar sandbox de contenedor endurecido o aislamiento superior según entorno, sin declarar una tecnología segura hasta probarla. Si no están disponibles todos los controles requeridos, fallar cerrado; pruebas T17–T22 y escape de procesos. La gramática GE también puede producir expresiones ejecutables: aplicar política de confianza explícita, no limitar el análisis al LLM.

Prompt injection: separar instrucciones confiables y datos, no conceder herramientas ni credenciales al texto generado, limitar información enviada al proveedor y registrar versiones de prompts sin secretos. Los tests normales usan LLM simulado.

## Local y clúster

La lógica científica es común; el backend traduce un `JobSpec` a procesos locales o SLURM. Antes de habilitar ejecución generada en cluster comprobar cgroups/limites, namespaces o alternativa, identidad, red, filesystem compartido, scratch, cuotas, cancelación y políticas del centro. Registrar evidencia de pruebas por entorno; SLURM no es aislamiento de seguridad por sí solo. Arrays y reintentos requieren IDs idempotentes; no reenviar automáticamente tareas con efectos no confirmados. Detectar cancelaciones y timeouts explícitamente.

## Recursos y costos

Presupuesto del experimento como autoridad central: concurrencia total y por MOEA, CPU, RAM, tiempo, almacenamiento; número de candidatos, corridas MOEA, evaluaciones objetivo, consultas, tokens y costo LLM. Evitar pools anidados sin tokens del planificador global. Distinguir ejecución inicial, búsqueda, reevaluación, pruebas y evaluación final; registrar costos de cada MOEA y totales. Definir reserva, consumo, cancelación y qué sucede al agotar cada límite antes de implementar. El cálculo de equivalencia de costo individual/cooperativo es decisión experimental, no asumir mismo número de generaciones implica igual costo.

## Datos y reanudación

Un ID irrepetible por experimento y subcorrida; manifiesto con commits completos, modificaciones locales si se admiten, hash de datasets, código del candidato, configuración resuelta, versions/lock, plataforma, semillas y estados RNG, configuración de sandbox y presupuestos. Artefactos inmutables por ejecución; escritura temporal + rename atómico cuando el filesystem lo garantice, shards por worker y consolidación verificable. Checkpoint versionado incluye población y orden, scores y cohorte, frentes históricos/nadir por MOEA e instancia, estado de búsqueda y RNG, cuentas de recursos, trabajos y resultados confirmados. Validar compatibilidad y hash antes de reanudar; no sobrescribir históricos ni duplicar consumo. Evitar guardar credenciales o respuestas sensibles sin política explícita.

Formatos propuestos, no aprobados: JSON versionado para manifiestos/estado, JSONL por worker para eventos, NPZ/POF para frentes y CSV de exportación. Migraciones versionadas y límites de tamaño; reproducir semántica de formatos heredados solo mediante importadores probados.
