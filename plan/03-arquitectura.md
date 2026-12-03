# Arquitectura, casos de uso y contratos propuestos

Monolito modular; los diagramas describen dependencias lógicas, no archivos ya implementados.

```mermaid
flowchart TD
  CLI[CLI / configuración] --> EXP[Coordinador de experimento]
  EXP --> SEARCH[GE o LLaMEA]
  SEARCH --> EVAL[Evaluador de población]
  EVAL --> MOEA[Adaptadores MOEA]
  MOEA --> PROB[Problemas y operadores]
  EVAL --> RANK[Ranking individual original]
  RANK --> AGG[Agregación opcional]
  AGG --> SEARCH
  EXP --> EXEC[Ejecutor local / SLURM]
  EXEC --> BOX[Worker aislado]
  EXP --> STORE[Manifiestos / checkpoints]
  EXP --> FINAL[Evaluación final / indicadores]
  SEARCH --> LLM[Puerto LLM]
```

Dependencias dirigidas hacia contratos del dominio, no hacia adaptadores: `search → evaluation contract`; `evaluation → moea contract + ranking contract`; `infrastructure → contracts`. Inyección desde el coordinador; no importar clientes LLM ni SLURM desde el núcleo. `original` no importa algoritmos concretos; `aggregation` no reimplementa ranking. Los nombres de paquetes propuestos por el usuario son mapa inicial, no obligación de crear directorios vacíos.

## Casos de uso y fronteras

| Actor | Caso y resultado | Condición |
|---|---|---|
| Investigador | Configura instancia, MOEA, seeds y GE; obtiene población, scores y procedencia | Reproducibilidad original demostrada. |
| Investigador | Configura LLaMEA con/sin feedback | Cliente sustituible por simulador; ejecución de código solo con aislamiento. |
| Investigador | Compara candidatos en varios MOEAs | Misma cohorte declarada; agregación aprobada, presupuesto global. |
| Investigador | Evalúa operadores finales contra clásicos | Cuatro marcos HV separados del fitness de búsqueda. |
| Operador de clúster | Envía, cancela y reanuda tareas | Backend y sandbox validados para el entorno real. |
| Analista | Inspecciona y exporta resultados | Artefactos inmutables y procedencia verificable. |

## Contratos preliminares, sujetos a fixtures

* `Problem`: identidad, número/sentido de objetivos, representación, evaluación, hash de instancia. No imponer un protocolo de representación genérico antes de mQAP.
* `Candidate`: ID estable, representación/artefacto con hash y procedencia, sin autoridad para escribir resultados de fitness.
* `Moea.run(problem, operator, budget, seed) → RunResult`: frente, opcionalmente soluciones, evaluaciones contabilizadas, estado/error y recursos; contrato de límite explícito, más estado requerido para reproducir. `n_gen` histórico se conserva cuando así corresponda, sin fingir equivalencia con `n_eval`.
* `Evaluator.evaluate(cohort, context, state) → EvaluationSnapshot`: resultados por candidato/instancia/MOEA, cohorte y estado versionados. Contexto contiene seeds, presupuesto y protocolo; resultados incompletos identificados, no imputados silenciosamente.
* `OriginalRank.rank(snapshot, state) → RankSnapshot`: firmas provisionales, preservar población ordenada, frentes históricos, referencias, HV, ranks y score por instancia y global; el estado original de evaluación no cabe necesariamente en `original_rank(results)` puro.
* `Aggregator.aggregate(rank_snapshots) → RankSnapshot`: pluggable, asegura identidad para un elemento y comprueba compatibilidad. No aprobar fórmula por defecto.
* `Search`: solicita generación/evaluación de una cohorte y consume fitness/feedback; semántica de minimización/maximización explícita, estado serializable. GE y LLaMEA comparten evaluación, no necesariamente mecánica evolutiva.
* `Executor.submit(JobSpec) → JobHandle`: espera/estado/cancelación y recuperación; `JobSpec` inmutable, límites globales y entorno explícito; mismo protocolo local/SLURM.
* `Sandbox.run(operator, inputs, limits) → validated_output`: worker no confiable; el coordinador calcula y persiste fitness. Un proceso normal no satisface este contrato por sí mismo.

## Marcos HV finales

`ge_vs_classics` = GE/CX/PMX; `llamea_vs_classics` = LLaMEA/CX/PMX; `llamea_vs_ge` = LLaMEA/GE; `all` = GE/LLaMEA/CX/PMX, según `docs/reengineering/04_scientific_protocols.md`. Asociar cada marco a sus datos, normalización, referencia y versión; ningún dato de un marco contamina otro. Verificar en código histórico consolidación/deduplicación, `comprobate`, referencias 1.1, K objetivos, degeneración y entradas exactas. No reutilizar implícitamente nadir de búsqueda.
