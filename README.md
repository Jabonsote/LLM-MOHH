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

`numpy` representa datos numéricos y `pymoo` proporciona MOEA/D. El lockfile
fija las dependencias para este prototipo, no para experimentos históricos.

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
Esos son los valores por defecto: `configs/demo.json` puede cambiar los
parámetros permitidos. `schemas/demo-config.schema.json` describe su estructura;
`mohh validate` también comprueba reglas semánticas, como la relación entre
vecinos y población.
El checksum permite detectar alteraciones accidentales del contenido, pero no
autentica el archivo frente a modificaciones maliciosas.
Es una prueba funcional, no reproduce todavía el presupuesto, el protocolo ni
los resultados de Morales. El identificador de configuración usa RFC 8785 y
está versionado, pero todavía no resuelve defaults ni constituye una identidad
experimental completa. No incluir credenciales en configuraciones.

La captura futura del oráculo se documenta en
`scripts/characterization/README.md`. No ejecutar la referencia hasta confirmar
los permisos aplicables. Las decisiones sobre selección LLaMEA y agregación
cooperativa permanecen pendientes.

Existe una función `experiment_id` que combina el identificador de configuración
con hashes completos de datos, código y lock suministrados explícitamente por
el llamante. El prototipo `demo` aún no obtiene ni valida automáticamente esa
procedencia, por lo que su manifiesto no afirma una identidad experimental
completa.
