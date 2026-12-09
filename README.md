# LLM-MOHH

Prototipo inicial de una plataforma experimental de operadores multiobjetivo.
El incremento 01 de caracterización contra Morales continúa bloqueado por
permisos; el código actual **no demuestra equivalencia científica**.

## Entorno y pruebas

```bash
uv sync --locked --group dev
uv run pytest
uv run ruff check src scripts tests
uv run ruff format --check src scripts tests
uv run mypy
```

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
