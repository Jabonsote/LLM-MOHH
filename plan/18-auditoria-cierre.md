# Cierre de auditoría y preparación del incremento 00

## Estado y procedencia

Fecha: 2026-12-02. Rama remota `cluster` observada y checkout sparse local de referencia: `bc3bed22279f13928561e85d4b56b3396e79866a`; LLaMEA etiqueta `v1.4.0` `cbc889009c8e9a2cd41adefecc24dcf718a1d393`, `pyproject.toml:3` declara 1.4.0. `cluster/pyproject.toml` fija `llamea==1.4.0`; la etiqueta es la referencia de código de esa versión, pero falta demostrar que el wheel instalado históricamente coincide y registrar su hash. Ambas copias están en `plan/`, sin modificar las fuentes originales. El checkout de cluster es sparse: incluye `src`, `scripts`, `datasets`, `config`, `slurm` y archivos de raíz, no todos los resultados históricos.

## Métricas medidas con métodos comparables

Comando: `lizard 1.22.1 -l python -C 10 -i -1` aplicado al paquete `src/mohh` de cada referencia; el reporte de Morales está en `14-gramaticas-ge.md`, el de cluster en [`18-cluster-lizard.txt`](18-cluster-lizard.txt), también [`CSV`](18-cluster-lizard.csv). `-i -1` permite que la herramienta termine con avisos y no altera las mediciones. CCN es ciclomática de Lizard; NLOC excluye comentarios/espacios según su definición. El conjunto cluster tiene más funcionalidades: cifras no constituyen comparación de desempeño ni culpabilidad.

| Fuente | Archivos | NLOC | Funciones | CCN media | Funciones con CCN >10 |
|---|---:|---:|---:|---:|---:|
| Morales `e68afe1` | 38 | 2.578 | 210 | 3,2 | 9 |
| cluster `bc3bed2` | 122 | 19.193 | 940 | 5,2 | 99 |
| LLaMEA etiqueta 1.4.0, paquete `llamea/` | 16 | 2.608 | 166 | 3,9 | 9 |

Cluster: `run_llamea` NLOC 495, longitud física 599, CCN 80; `run_simple` 302/347/53; `run_experiments` 273/437/55; `_evaluate_batch` 97/114/33. Reporte contiene todas las funciones y tamaños de módulos. Complejidad cognitiva, duplicación, fan-in/fan-out numéricos y código muerto efectivo **aún no medidos**; son tareas de auditoría pendientes, no sustituir CCN por cognitiva. `ruff check --select F401,F841` informó 64 hallazgos sintácticos: reexports intencionales y nombres usados por `eval` producen falsos positivos; no concluir que son código muerto ni eliminarlos sin análisis. `pydeps --externals` observó, entre otros, numpy, pymoo, scipy, pandas, matplotlib, llamea, openai, torch, transformers, fastapi y yaml; incluye módulos estándar/faltantes y no prueba qué dependencias efectivamente se cargan o faltan en instalación mínima.

Grafo generado con `pydeps 3.0.9 --max-bacon 0 --include-missing`: [`18-cluster-imports.svg`](18-cluster-imports.svg), [`DOT`](18-cluster-imports.dot). La salida `--show-cycles --show-dot --no-output` señaló `generation.params ↔ generation.saver` y nodos de `llamea`, `llamea.fitness`, `llamea.vllm`; inspeccionar la direccionalidad y carga de paquetes antes de contabilizar componentes fuertemente conexos. Grafo estático incompleto para imports dinámicos. Comparar con [`14-morales-imports.svg`](14-morales-imports.svg) y medir el proyecto nuevo solo cuando exista implementación.

## LLaMEA 1.4 y experimentos

En `plan/ref-llamea-1.4.0/llamea/llamea.py:100,170-174,567-580,615-623` hay evaluación por población opcional y actualización de padres; `668-728` incluye resumen con scores y feedback en prompt; `777-793` compara best-so-far histórico; `1028-1064` usa selección más/coma; `1322-1360` ejecuta evolución y selección. El presupuesto real usa `len(run_history) < budget` (`1322`), mientras docstring `:139` lo llama número de generaciones: no asumir equivalencia. `cluster/slurm/llamea-single.slrm:228-245,252-264` configura `SIMPLE=1` por defecto, pudiendo seleccionar `--legacy`. Esto demuestra el default de ese script en el commit, no qué ruta usó cada experimento existente. Los manifiestos, logs y comandos históricos de cada run no se han auditado: clasificarlos antes de reclamar reproducción. La ruta simple no es simplemente LLaMEA 1.4 sin cambios; ver `16-llamea-ranking-compartido.md`.

## Dataset: identidad recuperada

`datasets/mqap/train-metadata.csv:63`: seed `23553497`, archivo histórico `rl_033_n64_m2_rho-0.8353.txt`; `test-metadata.csv:2`: seed `23553474`, `rl_010_n64_m2_rho-0.1877.txt`. Coinciden con las semillas de las cabeceras respectivas de `KC64-2fl-1rl.txt`, aportando evidencia de correspondencia; falta verificar cadena completa de renombrado y metadatos de los 100 archivos. `src/mohh/postanalysis/analyze_search.py:489-495` reconoce explícitamente el alias repetido con matrices distintas. Conservar los 80+20 archivos, identificar por split+hash y mantener alias histórico; no declarar fuga por compartir nombre. No modificar ni regenerar datos. El manifiesto compartido y su validación son trabajo futuro.

## Perfiles científicos propuestos

* `morales_original`: regresión estricta contra commit, configuraciones e instancias originales caracterizadas; no imponer 80/20 retrospectivamente.
* `shared_80_20`: GE/LLaMEA, con/sin feedback y evaluación individual/cooperativa con mismo manifiesto 80/20 y ranking compartido Morales; selección y representación pueden diferir. Cohorte pareada y agregación multialgoritmo son decisiones específicas pendientes (`02-ranking.md`).
* `cluster_legacy`: lectura y reproducción selectiva de protocolos históricos identificados, con normalizaciones, modos o penalizaciones solo si documentados y autorizados; no etiquetar equivalentes a Morales. No exige portar todo cluster.

Cada perfil versiona configuración, código, datos, dependencia, gramática y semántica; nunca cambia comportamiento por nombre sin manifiesto y pruebas. Los perfiles son propuesta de planificación hasta aprobación científica.

## Preparación del primer incremento operativo: 00

**Entrada:** referencias fijadas, repo limpio, fuentes y permisos de lectura. **Objetivo:** cerrar auditoría y congelación, sin implementar plataforma. **Contrato:** inventario reproducible por URL/commit, comandos y herramientas, evidencia por archivo/función/línea y reporte que distingue observado, inferido y desconocido. **Tareas restantes:** confirmar revisión de Morales y experimentos utilizados; comprobar permisos/licencias/datos; completar matriz de diferencias y mediciones faltantes, incluyendo historial de ejecuciones disponibles y versión wheel; decidir dónde preparar el oráculo aislado y mínimo, sin ejecutarlo sobre código no confiable fuera de sandbox. **Fixtures/oráculos:** especificar entradas diminutas, seeds, datos sintéticos autorizados y salida a capturar para ranking/mapper/selección; generarlos y repetirlos en incremento 01, no afirmar que ya existen. **Dependencias mínimas:** Git, Python y herramienta de caracterización, con versiones fijadas; para auditoría Lizard/Pydeps solo desarrollo. **Pruebas de aceptación:** referencias accesibles y hashes exactos, evidencias trazables y revisión humana de ranking, derechos y contexto; ninguna afirmación no verificada como hecho. **Rollback:** retirar únicamente artefactos de auditoría nuevos, preservar fuentes y resultados.

## Decisiones pendientes por bloqueo

| Bloquea | Pendiente | Efecto |
|---|---|---|
| 00/01 | commit/config de publicación y autorización de fuentes/fixtures | Bloquea cerrar auditoría y fijar oráculo histórico definitivo. |
| 01/03/05/06 | entorno, semillas y salidas originales reproducibles | Bloquea aceptación de regresión científica, no planificación de infraestructura. |
| 07 y entrega compartida | validar manifiesto 80/20 completo, aliases y procedencia | No cambiar split; bloquea experimento comparativo definitivo. |
| 12 | política de ejecución de expresiones GE no confiables | Usar solo fixtures confiables hasta sandbox real. |
| 15/16 | sandbox validado por plataforma y versión/ruta histórica LLaMEA | Bloquea ejecutar código LLM e integración fiel. |
| 16 | cohorte y mejor histórico LLaMEA, empates y fallos | Propuesta pareada en `02-ranking.md`; requiere validación antes de fijar comportamiento. |
| 18 | agregación multialgoritmo, errores/faltantes y cohortes | No habilitar M>1 hasta aprobar; identidad M=1 verificable independientemente. |
| 19 | protocolo HV final y degeneración/K | Bloquea aceptación de comparación final. |
| 21/22 | scheduler, filesystem, seguridad y reintentos LLM inciertos | Bloquea autorización de ejecución distribuida. |

No desarrollar arquitectura especulativa para resolver decisiones futuras: incremental, monolito modular y componentes justificados por el primer flujo funcional.
