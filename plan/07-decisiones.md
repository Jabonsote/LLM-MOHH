# Registro de decisiones y cuestiones abiertas

| ADR | Estado | Decisión / justificación |
|---|---|---|
| 001 | Propuesta | Monolito modular en repo independiente, con puertos para MOEA, búsqueda, ejecución y ranking. El repo ya existe: no crear uno nuevo ni borrar su contenido. |
| 002 | Condición obligatoria | Procedimiento de ranking del commit de referencia como baseline; fixtures antes de portar. Confirmar revisión de los experimentos históricos. |
| 003 | Condición obligatoria | Evaluador compartido y ranking individual por MOEA; identidad completa para un MOEA. |
| 004 | Pendiente | Agregación para múltiples MOEAs: comparar alternativas y obtener aprobación científica; no habilitar fórmula por omisión. |
| 005 | Condición obligatoria | Código no confiable solo en aislamiento real y probado; fail-closed por entorno. |
| 006 | Propuesta | Datos inmutables, manifiestos versionados y checkpoints completos; validar semántica real del filesystem. |
| 007 | Pendiente | Política de fallos, candidatos ausentes, empates cooperativos, denominadores, repeticiones y comparación de costos. |
| 008 | Pendiente | Versión y configuración histórica concreta de LLaMEA/cluster; adaptación de score minimizado a selección maximizada y feedback. |
| 009 | Pendiente | Licencia y permiso de reutilización de Morales, cluster y datasets; MIT de LLaMEA sujeto a avisos completos. |
| 010 | Pendiente | Protocolo HV final exacto, `comprobate`, K objetivos y comportamiento degenerado cotejados en código y datos históricos. |
| 011 | Propuesta | IDs separados de configuración, experimento, run, tarea, intento y artefacto; SHA-256 con dominio/versionado y JCS probado. Identidad científica final pendiente de validar. |
| 012 | Propuesta | JSON Schema 2020-12, migraciones explícitas y representación reversible de valores no finitos; elección concreta pendiente. |
| 013 | Propuesta | Calidad continua y gates proporcionales por cambio/PR/release; umbrales iniciales no son mediciones. |
| 014 | Pendiente | Atomicidad, exclusión mutua y durabilidad concretas en el filesystem del clúster; aceptación única por tarea y run. |
| 015 | Pendiente | Política de replay, retención, privacidad, redacción de prompts y tratamiento de solicitudes LLM inciertas. |
| 016 | Propuesta | Secuencia de 26 incrementos con identidad y persistencia tempranas, subordinada a las 13 puertas científicas originales. |
| 017 | Requisito | Perfiles nuevos GE/LLaMEA comparten el split mQAP 80/20 explícito; regresión de Morales conserva sus instancias originales. Alias repetido y procedencia del split requieren resolución científica previa. |
| 018 | Pendiente | Agregación candidata `mean(moea × instancia)` descrita en `02-ranking.md`; no aprobada, no mezclar frentes entre MOEAs. |
| 019 | Requisito | Gramática configurable y mapper caracterizado; BNF de referencia inmutable sujeto a permisos, primitivas con contratos y hashes. |
| 020 | Requisito | Compatibilidad de CLI heredada mediante traducción común; `--models` múltiples no implica cooperación, `--full` conserva confirmación. |
| 021 | Requisito | GE y LLaMEA comparten evaluación, ranking y fitness científicos; selección y generación son específicos de cada búsqueda. Feedback desactivado no desactiva evaluación. |
| 022 | Pendiente | Cohorte y política de mejor histórico en LLaMEA: ningún score de snapshot distinto se compara sin recalcular en un contexto común autorizado. |
| 023 | Pendiente | Política de información diagnóstica en prompts sin feedback y versión histórica exacta de LLaMEA 1.4 de cluster; `16-llamea-ranking-compartido.md`. |
| 024 | Candidata | LLaMEA (1+1) con cohorte padre/hijo y consolidado histórico; conservar padre en empate. No equivale a GE completo y requiere aprobación y caracterización. |

## Decisiones que requieren responsable científico

1. Confirmar commit de Morales y configuración efectiva de publicación, lista/orden de train, repeticiones realmente aplicables, seeds y paquetes usados.
2. Elegir población/cohorte para ranking LLaMEA y actualización de padres, sin asignar scores de cohortes diferentes como si fueran comparables.
3. Precisar qué constituye igualdad individual/cooperativa: además de identidad del ranking, misma configuración, orden, estado histórico y RNG; los costos de implementación pueden diferir.
4. Seleccionar estrategia M>1 y protocolo de faltantes, empates y evaluación fallida después de estudiar sensibilidad; definir equidad presupuestaria y métricas de costo.
5. Aprobar entornos de sandbox y verificar scheduler real antes de ejecutar código no confiable; determinar qué se permite si no dispone de aislamiento.
6. Identificar los derechos y licencias de cada fuente y dataset antes de copiar, redistribuir o publicar fixtures.

El documento `docs/audit/scientific_protocols.md` existente dice que commits externos y empates están pendientes. Para la revisión fijada aquí ya se observaron, pero siguen pendientes su validación como referencia histórica y las reglas de empates **cooperativos**. No modificar ese archivo rastreado durante la planificación privada.
