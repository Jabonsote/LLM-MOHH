# LLM-MOHH

Prototipo inicial de una plataforma experimental de operadores multiobjetivo.
El incremento 01 de caracterización contra Morales continúa bloqueado por
permisos; el código actual **no demuestra equivalencia científica**.

## Entorno, instalación y pruebas

```bash
uv sync --locked --group dev
uv run pytest
uv run ruff check src scripts tests
uv run ruff format --check src scripts tests
uv run mypy
```

La instalación del paquete local y sus dependencias se realiza con `uv sync`; los
comandos de prueba y calidad usan las mismas herramientas del proyecto.

La suite incluye una comprobación estática de ciclos de imports y de que los
módulos científicos actuales no dependan de la CLI; no detecta imports
dinámicos ni sustituye pruebas de arquitectura en ejecución.

`numpy` representa datos numéricos y `pymoo` proporciona MOEA/D. El lockfile
fija las dependencias para este prototipo, no para experimentos históricos.

El perfil MOEA/D canónico está documentado en `docs/moead-profile.md` y su
JSON está en `configs/moead-profile.json`. Ese perfil fija `mu = lambda = 50`,
`N = |w| = 50`, `generations = 300`, `elite_size = 15`, `crossover_probability
= 1`, mutación apagada por defecto, pesos Riesz energy y las 31 semillas
finales reproducibles. También fija los defaults de búsqueda GE:
`population_size = 50`, `generations = 30`, `offspring_size = 50` y hasta 15
operadores aislados; para LLaMEA fija `iterations = 1500`.

## Marcos finales y variación final

`src/mohh/evaluation/final_contracts.py` define los marcos finales
immutables:

- `ge_vs_classics`: generador GE contra operadores clásicos `cx`/`pmx`.
- `llamea_vs_classics`: generador LLaMEA contra operadores clásicos `cx`/`pmx`.
- `llamea_vs_ge`: generador LLaMEA contra generador GE.
- `all`: unión de los anteriores.

Cada `FinalFrameSpec` declara además la variación final por defecto:
`mutation_id = "none"`, `mutation_probability = 0.0` y
`crossover_probability = 1.0`. Los operadores seleccionados se ejecutan sobre un
MOEA con mutación apagada y cruce con probabilidad uno. El presupuesto, las
semillas y la configuración se declaran por ejecución; el conjunto canónico de 31
semillas se fija en `FINAL_EXPERIMENT_SEEDS`.

## MOEAs disponibles

El registro central incluye `moead`, `nsga2`, `nsga3`, `smsemoa` y `rvea`. NSGA-III
y RVEA usan direcciones de referencia en `NSGA3Config`/`RVEARunConfig` y comparten
el adaptador genérico de pymoo con cruce/mutación inyectados.

## Demostración sintética

Con un directorio de salida existente:

```bash
uv run mohh demo --operator cx --seed 42 --output-dir /ruta/existente
uv run mohh demo --operator pmx --seed 42 --output-dir /ruta/existente
uv run mohh validate configs/demo.json
uv run mohh run configs/demo.json --output-dir /ruta/existente
uv run mohh verify /ruta/existente/<run-id>.json
```

Cada ejecución secuencial usa un problema propio de tres instalaciones, dos
objetivos, cuatro direcciones y tres generaciones. Guarda un JSON nuevo por
ejecución con configuración, identificador, versiones, frente y evaluaciones.
La publicación local escribe un temporal completo y crea el resultado sin
reemplazar archivos existentes; requiere soporte de enlaces duros en el sistema
de archivos. La durabilidad tras fallos del sistema y la ejecución distribuida
todavía no están validadas.
Esos son los valores por defecto: `configs/demo.json` puede cambiar los
parámetros permitidos. `schemas/demo-config.schema.json` describe su estructura;
`mohh validate` también comprueba reglas semánticas, como la relación entre
vecinos y población.
El checksum permite detectar alteraciones accidentales del contenido, pero no
autentica el archivo frente a modificaciones maliciosas.
`schemas/demo-manifest.schema.json` documenta su estructura; la suite valida
el esquema, mientras que `mohh verify` comprueba los hashes y su coherencia.
Es una prueba funcional, no reproduce todavía el presupuesto, el protocolo ni
los resultados del protocolo histórico de referencia. El identificador de
configuración del demo usa RFC 8785 y está versionado, pero todavía no resuelve
defaults ni constituye una identidad experimental completa. No incluir
credenciales en configuraciones.

## Búsqueda GE configurable

La CLI puede validar una configuración GE, ejecutar una búsqueda reducida y
comprobar la consistencia de sus artefactos:

```bash
uv run mohh search ge validate configs/ge-smoke.json
uv run mohh search ge run configs/ge-smoke.json --output-dir runs/ge-001
uv run mohh search ge verify runs/ge-001
```

La configuración referencia un archivo BNF y componentes conocidos por los
registros del framework. La ejecución conserva el BNF, la configuración
resuelta, la procedencia, los checkpoints y el ranking final. `verify` comprueba
la estructura y coherencia de esos artefactos mediante hashes; no autentica su
origen ni demuestra equivalencia científica. Las pruebas de integración usan
instancias sintéticas pequeñas.

La captura futura del oráculo se documenta en
`scripts/characterization/README.md`. No ejecutar la referencia hasta confirmar
los permisos aplicables. Las decisiones sobre selección LLaMEA y agregación
cooperativa permanecen pendientes.

El prototipo calcula `experiment_id` con hashes de sus matrices sintéticas, los
archivos Python instalados de `mohh` y `uv.lock`; también registra versiones y
plataforma. Si no encuentra el lockfile, no guarda un run verificable. El
verificador comprueba la coherencia de los hashes registrados y del contenido
del manifiesto: no reconstruye ni certifica automáticamente el entorno histórico.

Para datos locales autorizados, `mohh dataset-manifest entradas.json --root DIR`
emite un manifiesto por stdout; `mohh dataset-verify manifiesto.json --root DIR`
vuelve a calcular sus hashes. Las entradas son objetos con `id`, `path`
relativo y `split` (`train` o `test`). Se rechazan IDs duplicados, rutas fuera
del directorio y contenido idéntico entre splits; un mismo nombre histórico
puede utilizarse para archivos distintos. Para comprobar los conteos del perfil
actual, añadir `--train-count 80 --test-count 20` a `dataset-verify`. Los
conteos y hashes no certifican la procedencia semántica de los datos.

## Búsqueda LLaMEA

```bash
uv run mohh search llamea validate configs/validation/llamea-local-experiment.json
MOHH_SANDBOX_BACKEND=docker uv run mohh search llamea run \
  configs/validation/llamea-local-experiment.json --output-dir results/llamea-local
```

La configuración local usa proveedor `ollama`, modelo `qwen2.5-coder:7b-instruct`,
endpoint `http://127.0.0.1:11434`, `iterations = 1`, `moea = nsga2` y sandbox
Docker. A10 usa `gpt-oss:20b` o `qwen4:8b-q4_K_M` con ajustes de token
`temperature = 0`, `num_predict = 1024` y ledger `llm-ledger.jsonl`.

## Evaluación final y POFs

```bash
uv run mohh evaluate final validate configs/validation/final-full-smoke.json
MOHH_SANDBOX_BACKEND=docker uv run mohh evaluate final run \
  configs/validation/final-full-smoke.json \
  --operator-artifact-dir <dir-ge> --operator-artifact-dir <dir-llamea>
uv run mohh evaluate final resume <run_dir> --output-dir <out> \
  --operator-artifact-dir <dir-ge> --operator-artifact-dir <dir-llamea>
```

La evaluación final persiste frames por presupuesto y publica POFs en la
categoría `results`. El formato sigue a Morales: header `# N M` y filas con
`f"{num:1.6e}"`, junto a los frentes normalizados y medianos. La nomenclatura y
la estructura de rutas son propias de LLM-MOHH, pero el contenido numérico del
POF es compatible con la referencia.

## Plantilla para nuevos marcos y operadores

Para un nuevo marco MOEA o generador:

1. Implementar el contrato común en `src/mohh/moea/contracts.py`.
2. Registrar capacidades y builder en `src/mohh/moea/registry.py`.
3. Registrar en `src/mohh/moea/composition.py` mediante `MoeaRegistration`.
4. Añadir config/operadores con mutación apagada y cruce probabilidad uno en la
   evaluación final.
5. Añadir pruebas de budget/checkpoint y final-frame en los suites de MOEA/evaluación.
6. Publicar POF con el mismo formato Morales y validar línea por línea contra JSON.
