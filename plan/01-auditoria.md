# Auditoría y referencias congeladas para planificación

Los siguientes hashes son los observados; fijarlos en los manifiestos de cada experimento futuro, junto con versiones exactas y estado de trabajo. `main` representa la revisión observada, no necesariamente la usada por Morales en un artículo.

| Fuente | Commit completo | Evidencia y función |
|---|---|---|
| [Morales](https://github.com/AdrianMP1/MOHH-Specialized-Operators/tree/e68afe1fef6ea18b8fe6ad8d16d9a3bcb0e49bf1) | `e68afe1fef6ea18b8fe6ad8d16d9a3bcb0e49bf1` | `/tmp/opencode/mohh-reference`; GE, mQAP, MOEAs y ranking. HEAD remoto coincidía. |
| [LLaMEA](https://github.com/XAI-liacs/LLaMEA/tree/bfbd0e11e5f7d4919ca0449835fb6d18dd09db54) | `bfbd0e11e5f7d4919ca0449835fb6d18dd09db54` | `/tmp/opencode/llamea-reference`; ciclo evolutivo LLM. HEAD remoto coincidía. |
| [cluster](https://github.com/Jabonsote/mohh/tree/bc3bed22279f13928561e85d4b56b3396e79866a) | `bc3bed22279f13928561e85d4b56b3396e79866a` | `/home/jabonsote/Desktop/MOOHH-R`, rama local `cluster`; adaptaciones y experimentos. Tiene archivos no rastreados: excluirlos de la referencia. No se verificó si el remoto avanzó. |

Los enlaces de evidencia siguientes usan rutas relativas a cada fuente fijada; los números son líneas del checkout. Para una auditoría definitiva contrastar con el commit utilizado en los experimentos y comparar recursivamente código, configuración y dependencias; no se ha hecho aún un diff exhaustivo entre historias ni se ha demostrado identidad de la copia local sin `.git`.

## Inventario y diferencias observadas

| Comportamiento | Evidencia | Decisión |
|---|---|---|
| GE, datos, mQAP, gramática, operadores y MOEA/D, NSGA-II, SMS-EMOA | Morales `src/mohh/generation/params.py:14-125`, `algorithm/multiobjective.py:85-134`, `grammars/naturals.bnf` | Referencia principal para reproducción, con valores efectivos registrados. |
| Ranking GE y selección | Morales `algorithm/hyperheuristic.py:104-260,275-380,422-463`, `utilities/algorithm/HH_auxiliars.py:6-24`, `operators/selection.py:48-80` | Ver protocolo detallado en `02-ranking.md`. |
| LLaMEA upstream | `llamea/llamea.py:102-233,746-769`, `llamea/solution.py:112-126` | La evaluación puede ser individual o de población y actualizar padres; identificar configuración histórica exacta antes de adoptar un ciclo. |
| LLaMEA cluster | `src/mohh/llamea/fitness.py:576-687,991-...`, `setup.py:130-148`, `run.py:328-342` | Hay evaluación batch/ranking GE y también modos de HV; no tratar todas las versiones de fitness como equivalentes. Caracterizar ambos y registrar flags concretos. |
| Ejecución y análisis | cluster `slurm/`, `src/mohh/evaluation/`, `src/mohh/analysis/`, `src/mohh/comparison/`; `LLM-MOHH/docs/audit/cluster_audit.md` | Inventariar opciones y formatos concretos antes de portar; SLURM y recursos reales aún sin verificar en el clúster. |
| HV final | `LLM-MOHH/docs/audit/scientific_protocols.md`, `docs/reengineering/04_scientific_protocols.md` | Evidencia secundaria: consolidación, no dominación, normalización y referencia 1.1; verificar código, entradas y caso degenerado antes de congelar protocolo. |

## Licencias y dependencias

Morales: no se encontró archivo de licencia en la raíz ni resultado por patrón `**/*license*`; `pyproject.toml:5-19` tampoco declara licencia. **No asumir permiso de copiar o redistribuir**: verificar avisos por archivo, datos, historial y solicitar autorización si corresponde. LLaMEA declara MIT en `pyproject.toml:8` y contiene `LICENSE`; preservar texto y atribución al reutilizar, previa revisión de terceros. Cluster: verificar licencia y derechos de autores, dataset y código incorporado; no inferirlos por pertenecer al usuario. Documentar procedencia y avisos antes de distribución.

Morales declara Python >=3.10, numpy, pymoo, matplotlib, pandas y tqdm (`pyproject.toml:12-19`), sin versiones exactas bloqueadas allí. LLaMEA declara Python >=3.11.5 y múltiples SDKs en `pyproject.toml:6-22`, además de extras: no copiar todos automáticamente. Las pruebas de referencia necesitan resolver y registrar versiones reales, plataformas y `uv.lock` cuando exista; rangos mínimos no equivalen a un entorno histórico reproducible. Herramientas de desarrollo propuestas: uv, pytest, ruff, hypothesis, pytest-cov, mypy, pip-audit y bandit, incorporadas según fase y justificadas.

## Datos, seguridad y pendientes de auditoría

Morales carga instancias de texto, genera JSON de población y frentes; cluster utiliza adicionalmente CSV, POF, JSONL y artefactos por experimento (`LLM-MOHH/docs/audit/data_formats.md`). Inventariar esquema, versiones, ejemplos anonimizados, convenciones de train/test y derechos antes de fixtures. Se observa `eval` de expresiones en Morales `generation/utilities/algorithm/HH_auxiliars.py:43-53` y cluster `src/mohh/core/problem/instance.py:112`; código generado necesita aislamiento real. La auditoría previa `docs/audit/security_audit.md` identifica más riesgos que deben verificarse con líneas y pruebas antes de calificarlos como corregidos.

No se han ejecutado originales, comprobado resultados ni revisado exhaustivamente cada caso de uso, licencia de datos o capacidades del scheduler. Por tanto la fase 0 sigue abierta aunque este plan ya identifique sus tareas y fuentes.

Inspección adicional de `cluster` commit fijado: `src/mohh/llamea/fitness.py:623-646,676-696` contiene un ranking contra panel que transforma el rango medio en `k+1-rango` para maximización; `:991-1002,1091-1190` describe otro evaluador por población, con `raw_rank` y transformación opcional. El modo alternativo usa HV y puede penalizar repetidos (`:732-820`). Estas adaptaciones no prueban equivalencia al estado histórico de GE y deberán caracterizarse con configuración concreta. `compilation.py:334-378` detecta ciertos RNG propios sin seed: es una validación parcial, no garantía de reproducibilidad. El original llama `random.seed` en `generation/params.py:157-161`; aún deben rastrearse otras fuentes de aleatoriedad y condiciones iniciales antes de afirmar equivalencia.
