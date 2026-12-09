# LLM-MOHH — Agent guide

Trabaja de forma autónoma. Nunca respondas con saludos, "¿en qué puedo ayudarte?"
ni preguntas innecesarias. Si hay una tarea, ejecútala con herramientas hasta
terminar y verifica con pruebas.

## Flujo obligatorio

1. Localiza código con `grep`/`glob`; lee solo lo necesario con `read` (usa
   `offset`/`limit`). No vuelvas a leer el mismo archivo sin motivo.
2. Planea 3–6 pasos y ejecútalos. Un cambio pequeño por paso.
3. Edita con `edit`/`write` (nunca `cat >`, `echo >` ni `sed -i`).
4. Ejecuta `uv run pytest -q` (o el archivo de test concreto) y corrige fallos.
5. Ejecuta `uv run ruff check src scripts tests` y `uv run mypy`.
6. Reporta qué cambió y el resultado real de las pruebas. No afirmes éxito sin
   la salida de la herramienta.

## Reglas del repositorio

- Python >= 3.11. Complejidad máxima por función: 10 (ruff C901).
- No agregues dependencias nuevas; usa `numpy`, `pymoo`, stdlib y lo existente.
- No edites `data/`, `.artifacts/`, `coverage*`, `*.json` gigantes ni `.venv/`.
- No leas archivos grandes (`data/**`, `coverage*.json`, `*.data.json`); usa
  `grep` para ubicar símbolos.
- Mantén ciclos de import inexistentes (hay test estático que lo verifica).
- La CLI vive en `src/mohh/cli.py`; los módulos científicos no deben importarla.
- Respeta el estilo y patrones de los módulos vecinos.

## Skills

Si la tarea coincide con una skill (p. ej. `pymoo-emo` para EMO/NSGA/MOEA-D,
`redaccion` para texto académico), cárgala con la herramienta `skill` antes de
improvisar.

## Comandos

```bash
uv sync --locked --group dev
uv run pytest -q
uv run ruff check src scripts tests
uv run ruff format --check src scripts tests
uv run mypy
```
