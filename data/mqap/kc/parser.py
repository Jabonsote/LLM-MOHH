"""Parser de instancias mQAP en formato Knowles-Corne (KC).

Formato de archivo (ver reference.md y el generador oficial):
    línea 1        : `n` (instalaciones) y `k` (#objetivos / matrices de flujo)
    luego A        : matriz de distancias entre locaciones, n x n
    luego B1..Bk   : k matrices de flujo entre instalaciones, n x n cada una

Decisión de mQAP = permutación (qué instalación va en cada locación), así que
n_var = n. Se leen los tokens con np.loadtxt y se re-arriman (fila por fila).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


def _is_numeric(token: str) -> bool:
    try:
        float(token)
        return True
    except ValueError:
        return False


def _read_kc_header(text: str):
    """Lee `facilities: n objectives: k` de la cabecera oficial si existe.

    Acepta tanto `facilities: N objectives: K` (kc/Knowles-Corne) como
    `facilities = N objectives = K ...` (formato del generador Knowles-Corne).
    """
    import re

    m = re.search(r"facilities\s*[:=]\s*(\d+)\s+objectives\s*[:=]\s*(\d+)", text)
    return (int(m.group(1)), int(m.group(2))) if m else None


def read_kc_header_fields(path):
    """Variables del generador extraídas de la cabecera KC (si existen).

    Devuelve el mejor intento de "meta" de generación (corr, seed, overlap,
    A/B/M/K/m, max_distances, max flows). Los campos ausentes quedan `None`.
    """
    import re

    raw = Path(path).read_text()

    def num(pattern: str):
        m = re.search(pattern, raw)
        return float(m.group(1)) if m else None

    head = raw.splitlines()[0] if raw else ""
    fields = {
        "max_distances": num(r"max\s*_?\s*distances?\s*[:=]\s*([\d.]+)"),
        "max_flows": num(r"max\s*_?\s*flows?\s*[:=]\s*([\d.]+)"),
        "correlation": num(r"correlation\s*[:=]\s*([-.\d]+)"),
        "overlap": num(r"overlap\s*[:=]\s*([-.\d]+)"),
        "seed": num(r"seed\s*[:=]?\s*(\d+)"),
        "a": num(r"\bA\s*=\s*([-.\d]+)"),
        "b": num(r"\bB\s*=\s*([-.\d]+)"),
        "m": num(r"\bM\s*=\s*([-.\d]+)"),
        "k": num(r"\bK\s*=\s*([-.\d]+)"),
        "m0": num(r"\bm\s*=\s*([-.\d]+)"),
    }
    # correlaciones múltiples en cabeceras real-like (correlation2 = ...)
    corrs = re.findall(r"correlation(\d+)\s*=\s*([-.\d]+)", raw)
    if corrs:
        fields["correlations"] = [float(v) for _, v in corrs]
    # descartar campos sin valor
    fields = {k: v for k, v in fields.items() if v is not None}
    return fields


def read_kc(path, **kwargs):
    # Se leen todos los tokens numéricos (ignoran cabecera/espacios/líneas en
    # blanco). El orden es: A fila por fila, luego B1, B2, ... bk.
    raw = Path(path).read_text()

    header_nk = _read_kc_header(raw)
    tokens = np.asarray(
        [t for t in raw.split() if _is_numeric(t)], dtype=float
    )

    if header_nk is not None:
        n, k = header_nk
        # La cabecera oficial lleva otros números (correlation, seed, max_dist...):
        # las matrices (A + B1..Bk) son SIEMPRE los ÚLTIMOS n²·(1+k) tokens.
        n2 = n * n
        need = n2 * (1 + k)
        if tokens.size < need:
            raise ValueError(
                f"KC {path}: se esperaban >= {need} valores para n={n}, k={k}, "
                f"se leyeron {tokens.size}"
            )
        values = tokens[-need:]
    else:
        # formato sintético propio: primera línea "n k", luego las matrices
        if tokens.size < 2:
            raise ValueError(f"Archivo KC vacío o sin cabecera: {path}")
        n, k = int(tokens[0]), int(tokens[1])
        n2 = n * n
        values = tokens[2:]
        need = n2 * (1 + k)
        if values.size < need:
            raise ValueError(
                f"KC {path}: se esperaban >= {need} valores para n={n}, k={k}, "
                f"se leyeron {values.size + 2}"
            )

    n2 = n * n
    A = values[:n2].reshape(n, n)
    B = [values[n2 * (1 + i) : n2 * (2 + i)].reshape(n, n) for i in range(k)]

    return {"name": Path(path).stem, "format": "KC", "n": n, "k": k, "A": A, "B": B}


def read_kc_json(path, **kwargs):
    """Lee una instancia mQAP desde su `.instance.json` (estándar único).

    * EL estándar: el manifiesto es CONFIGURACIÓN (sin matrices); los datos
      viven en `<stem>.data.json` (schema `instance-data`, contenedor
      `matrices` con `A` y `B`) apuntado por `data_file`.
    * `data_file` puede apuntar también a un `.dat/.txt` KC (origen): cae a
      `read_kc`.

    Esquemas legacy (matrices embebidas o `.dat` sin manifiesto) NO se aceptan:
    el estándar es único. Devuelve el mismo dict que `read_kc`
    (`name`, `format`, `n`, `k`, `A`, `B`).
    """
    import json

    from instances.build.instance import load_data_doc

    m = json.loads(Path(path).read_text())
    if m.get("schema") != "instance":
        raise ValueError(f"No es un manifiesto de instancia: {path}")
    if m.get("data") is not None:
        raise ValueError(
            f"Manifiesto {path}: 'data' (matrices embebidas) no es un esquema "
            f"soportado — los datos viven en el `data_file` (.data.json)"
        )
    mf = m.get("data_file")
    if not mf:
        raise ValueError(f"Manifiesto {path} sin `data_file`")
    data_path = Path(mf) if Path(mf).is_absolute() else Path(path).parent / mf
    if not data_path.exists():
        raise ValueError(
            f"Manifiesto {path}: `data_file` inexistente: {data_path}"
        )
    if data_path.suffix == ".json":
        dm = load_data_doc(data_path)
        matrices = dm["matrices"]
        if "A" not in matrices or "B" not in matrices:
            raise ValueError(
                f"{data_path.name}: el contenedor `matrices` debe tener "
                f"'A' y 'B' (mQAP)"
            )
        return _from_matrices(m, matrices["A"], matrices["B"], data_path)
    return read_kc(data_path, **kwargs)


def _from_matrices(m, A_raw, B_raw, path):
    """Arma el dict de una instancia desde las matrices A/B del contenedor
    `matrices`."""
    A = np.asarray(A_raw, dtype=float)
    B = [np.asarray(b, dtype=float) for b in B_raw]
    prob = m.get("problem") or {}
    n = int(prob.get("n_var", m.get("n", A.shape[0])))
    k = int(prob.get("n_obj", len(B)))
    if A.ndim != 2 or A.shape[0] != n or A.shape[1] != n:
        raise ValueError(
            f"Matriz A de {A.shape} no cuadrada n={n} en {path}"
        )
    if len(B) != k or any(b.shape != (n, n) for b in B):
        raise ValueError(
            f"Matrices B inconsistentes (esperaba {k} x {n}x{n}) en {path}"
        )
    return {
        "name": m.get("name") or Path(path).stem,
        "format": m.get("format") or "KC",
        "n": n,
        "k": k,
        "A": A,
        "B": B,
    }