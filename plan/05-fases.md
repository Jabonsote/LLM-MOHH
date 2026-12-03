# Roadmap ejecutable y puertas de aceptación

**Nota de consolidación:** este documento agrupa criterios de aceptación de las 13 fases; no es una segunda secuencia operativa. El único orden de ejecución y las dependencias entre incrementos están en `11-incrementos.md`. Las referencias a orden interno en este documento describen puertas y pueden cumplirse mediante incrementos no consecutivos; el estado se registra en `13-riesgos-seguimiento.md`.

Todas las fases requieren: precondiciones satisfechas; registrar requisitos/contratos, recursos y dependencias; pruebas apropiadas y documentación; revisión de diferencias científicas; commit independiente cuando el usuario inicie el desarrollo y lo solicite. Ante regresión científica inexplicada detenerse. Rollback común: revertir el commit de la fase sin borrar datos ni alterar repositorios de referencia; restaurar manifiestos/checkpoints de pruebas únicamente desde copias. Este plan privado no será incluido en esos commits. Los nombres de archivos son orientativos, no obligan a crear estructuras vacías. El roadmap tiene 13 fases, actualmente **0/13 aceptadas**.

## 00 — Auditoría y congelación
* Entrada: tres checkouts y permisos de lectura. Tareas: verificar commit histórico de publicación/experimentos, diffs, licencias y datasets; catalogar entradas, defaults efectivos, I/O, escenarios, seguridad y dependencias; cerrar incógnitas de `01-auditoria.md` y `02-ranking.md`.
* Entregables previstos: `docs/audit/{original_morales,original_llamea,cluster_modifications,ranking_protocol,dependency_audit,security_audit}.md`, inventario y hashes. Riesgos: revisión remota puede no ser la histórica; licencias ausentes. Prueba: cada afirmación relevante enlazada a código fijado, configuración y líneas; revisión por responsable científico. Rollback: retirar solo documentación nueva, preservar evidencia.
* Salida: auditoría validada, permisos y pendientes explícitos; no declarar completos los aspectos no verificados.

## 01 — Caracterización
* Entrada: referencias y entornos congelados, permiso de uso de datos; definir conjuntos diminutos y seeds. Ejecutar oráculos en entornos separados y registrar entradas/salidas, orden, RNG, versiones, frentes/nadir/HV/ranks/scores, selección y estados de varias generaciones. Usar datos sintéticos si no se autoriza redistribución.
* Archivos: `tests/fixtures/reference/` y scripts reproducibles de captura; fixtures de mQAP, CX/PMX, MOEA/D, ranking, empate, actualización de nadir, selección, LLaMEA y HV final. Pruebas: repetir oráculo y validar hashes y procedencia; experimentos baratos. Riesgo: no determinismo o revisión equivocada; registrar y bloquear avance. Rollback: conservar oráculos externos, quitar fixtures nuevos.
* Salida: evidencia reproducible y primera prueba científica diseñada para comparar original contra futuro baseline; no afirmar equivalencia antes de implementar fase 05.

## 02 — Repositorio y CI
* Entrada: repo independiente ya existente, decisión sobre documentación rastreada. Añadir solo packaging, uv.lock, pytest, ruff, configuración de CI y docs mínimas; no copiar cluster. Contrato: instalación y ejecución de tests sin red ni API LLM. Dependencias aprobadas por función.
* Pruebas: instalación limpia, lint, formato y tests; CI sin credenciales. Riesgo: sobreescribir trabajo existente; inspeccionar diff. Rollback: revertir infraestructura de esta fase. Salida: CI verde y entorno reproducible.

## 03 — Núcleo científico
* Entrada: fixtures de problema y operadores; autorización de reutilización. Implementar mQAP, solución, presupuestos, CX y PMX en `src/mohh/{core,problems,operators}`. Contratos en `03-arquitectura.md` sujetos a fixtures; preservar representación.
* Pruebas: T01/T02, equivalencia de objetivos y salidas con RNG controlado, propiedades de permutaciones; dependencias numéricas justificadas. Riesgo: convenciones de índices y RNG. Rollback: revertir módulos, fixtures intactos. Salida: regresión aprobada.

## 04 — MOEAs
* Entrada: núcleo y oráculo de MOEA/D. Adaptador `moea/` con `run(problem,operator,budget,seed)`, frentes, evaluación y recursos; integrar MOEA/D primero y otros gradualmente. Bloquear versión pymoo y contrato de `n_gen` histórico.
* Pruebas: T03/T10/T14 y comparación de inicialización, frentes, semillas y terminación. Riesgo: drift pymoo y evaluación inicial; caracterizar. Rollback: revertir adaptador. Salida: compatibilidad demostrada con configuración congelada.

## 05 — Ranking individual
* Entrada: fases 01 y 04 y datos originales. Implementar estado de consolidación, nadir, HV, ranks, media y selección con la semántica observada; interfaz definitiva después de fixtures. Archivos `evaluation/individual.py`, `ranking/original.py` según necesidad.
* Pruebas: T04; empate exacto, instancias, repetición según protocolo real, pre/post reemplazo, score de sobrevivientes, cambios de nadir y casos especiales contra original. Riesgo: sustituir datos históricos por cohorte actual. Rollback: desactivar ranking nuevo y revertir fase. Salida: primera regresión científica obligatoria aprobada.

## 06 — Cooperación
* Entrada: fase 05 aprobada y decisión científica sobre agregación y fallos. Componer un ranking original con estado separado por MOEA y agregador independiente; mismo conjunto de candidatos, contexto explícito.
* Pruebas: T05/T06/T07/T11, identidad para un MOEA comparando scores, selección y estado, independencia de rankings y presupuesto global. Riesgo: scores de cohortes distintas y faltantes. Rollback: deshabilitar modo cooperativo; baseline intacto. Salida: segunda regresión obligatoria aprobada; sin fórmula aprobada solo diseñar, no habilitar M>1.

## 07 — Aislamiento
* Entrada: modelo de amenazas, entorno de pruebas y capacidades reales. Implementar coordinador confiable, worker aislado y protocolo validado sin credenciales; aplicar límites de recursos y política fail-closed.
* Pruebas: T17–T23, procesos descendientes, escape de filesystem/red, spoofing y limpieza, inyección de prompt; evidenciar garantías por plataforma. Riesgo: sandbox insuficiente o scheduler sin capacidades; no habilitar en ese entorno. Rollback: deshabilitar worker y revertir backend, no ejecutar código generado. Salida: evaluación de seguridad aprobada.

## 08 — GE
* Entrada: fases 03–06 según modalidad y política segura de expresión. Recuperar gramática, representación, RNG, selección, mutación, crossover y reemplazo originales; consumir el evaluador compartido.
* Pruebas: T08, fixtures de generaciones, decisiones y scores, equivalencia baseline. Riesgo: diferencias en reintentos/duplicados y orden RNG. Rollback: desactivar búsqueda GE. Salida: regresión multigeneración aprobada.

## 09 — LLaMEA
* Entrada: fases 05, 07 y especificación de versión/feedback; fase 06 para cooperación. Integrar generación, selección, prompts y evaluación por población sin duplicar ranking; mocks para proveedor.
* Pruebas: T09/T15/T16/T23/T28; actualización de padres, semántica maximizar/minimizar, feedback on/off y fallos API. Riesgo: dependencia upstream cambiante y fitness antigua incompatible. Rollback: deshabilitar adaptador. Salida: E2E sin llamadas reales y sandbox comprobado.

## 10 — HV y evaluación final
* Entrada: protocolo histórico de HV verificado y operadores/instancias autorizados. Implementar cuatro marcos independientes y K objetivos; no reutilizar automáticamente métricas de búsqueda.
* Pruebas: T12/T13 con fixtures de referencia, normalización, duplicados, casos degenerados y comparaciones clásicas. Riesgo: referencia 1.1 o límites incorrectos. Rollback: retirar indicador nuevo y preservar artefactos. Salida: comparación reproducible aprobada.

## 11 — Local y clúster
* Entrada: ejecutor local, contrato, política de recursos y capacidades verificadas. Implementar backend SLURM, control central de recursos, checkpoints y reanudación idempotente. No habilitar ejecución no confiable sin fase 07 validada en ese entorno.
* Pruebas: T24–T27, límites, cancelación, archivos simultáneos, fallos y equivalencia local/SLURM con semillas; scheduler simulado más ensayo real autorizado. Riesgo: filesystem y aislamientos distintos. Rollback: desactivar SLURM; mantener resultados. Salida: protocolos idénticos y recuperación comprobada.

## 12 — Validación integral
* Entrada: fases anteriores aprobadas, definición experimental firmada. Ejecutar matriz completa, revisión de seguridad y licencias, rendimiento, extensibilidad y experimento pequeño extremo a extremo con LLM simulado. Registrar discrepancias y reproducir desde manifiesto.
* Pruebas: T01–T28, cobertura de requisitos, revisión de artefactos y aprobación científica. Riesgo: resultados antiguos incompatibles o costos reales no medidos. Rollback: deshabilitar release, conservar evidencias; nunca sobrescribir datos. Salida: aceptación documentada antes de experimentos de tesis.
