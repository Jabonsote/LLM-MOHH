"""Generadores oficiales KC (Knowles-Corne) portados 1:1 a Python.

Incluye `makeQAPuni` (uniforme) y `makeQAPrl` (real-like) usando el PRNG
`ran0` (Park-Miller con máscara): mismo seed + parámetros => mismo archivo que
el **source actual** (verificado contra los binarios compilados).

Matiz de procedencia (test suite legacy en `data/kc/`): los `.dat` RL provienen
de un build más antiguo, así que la regeneración por parámetros reproduce `A`
pero NO `B`; la fuente exacta de los RL oficiales son los manifiestos
convertidos. Las instancias uni se reproducen byte-exactas. Detalles en
`instances/mqap/kc/reference.md`.

Fuentes oficiales (descargadas en `instances/mqap/kc/original/`):
  - Página mQAP: https://staff.cs.manchester.ac.uk/~jknowles/mQAP/
  - makeQAPuni.cc: https://staff.cs.manchester.ac.uk/~jknowles/mQAP/makeQAPuni.cc
  - makeQAPrl.cc:  https://staff.cs.manchester.ac.uk/~jknowles/mQAP/makeQAPrl.cc
  - getQAP.cc (lector C): https://staff.cs.manchester.ac.uk/~jknowles/mQAP/getQAP.cc
  - Copias locales: `instances/mqap/kc/original/{makeQAPuni,makeQAPrl,getQAP}.cc`

Formato de salida idéntico al C (`printf("%2d ")`, cabecera con seed/corr, línea
en blanco antes de cada matriz de flujo). Los `fd/dd` (stdout del C) van a
stderr y no entran en el archivo.

Además del `.dat` escribe la instancia en el **estándar único** (legible y
común a todas las familias): `<stem>.instance.json` (configuración: contrato
del problema, parámetros del generador, fuente) + `<stem>.data.json` (datos:
contenedor `matrices`, ver `instances/build/instance.py`). Véase
`write_instance_json`.
"""

from __future__ import annotations

import math
from pathlib import Path

from instances.build.instance import (
    build_data_doc as _build_data_doc,
)
from instances.build.instance import (
    build_manifest as _build_manifest,
)

# --- PRNG ran0 (Numerical Recipes in C) -------------------------------------
_MASK = 123459876
_IA = 16807
_IM = 2147483647
_AM = 1.0 / _IM
_IQ = 127773
_IR = 2836

_seed = 0


def _ran0():
    """Un valor en [0,1) y avanza el estado global, como `RN` en el C."""
    global _seed
    s = _seed ^ _MASK
    k = s // _IQ
    s = _IA * (s - k * _IQ) - _IR * k
    if s < 0:
        s += _IM
    ans = _AM * s
    _seed = s ^ _MASK
    return ans


def _correl_val(v: float, c: float) -> float:
    """Rejection sampling de la correlación (igual que en el C)."""
    if c == 1.0:
        return v
    if c == 0.0:
        return _ran0()
    p = 0.5
    base = 1.0 - c**p
    while True:
        q = _ran0()
        w = math.exp(-((q - v) ** 2) / (2.0 * base * base)) / base * 2.506
        r = _ran0() / base * 2.506
        if w >= r:
            return q


def _fmt_rows(mat):
    """Filas `%2d ` como el C (espacio tras cada valor, incluido el último)."""
    return ["".join(f"{v:2d} " for v in row) for row in mat]


def make_qap_uni(n=30, k=2, corr=0.0, max_flow=100, max_dist=100, seed=23453464):
    """Port de `makeQAPuni.cc`: distancias y flujos uniformes.

    Distancias en [1, max_dist]; flujos en [1, max_flow]; el objetivo k>=2 se
    correlaciona con el primero mediante `correl_val` (parámetro `corr`).

    Devuelve dict con n, k, corr, seed, A, B (lista), header y text.
    """
    global _seed
    _seed = seed

    A = [[0] * n for _ in range(n)]
    B = [[[0] * n for _ in range(n)] for _ in range(k)]

    d1 = fk = 0
    for i in range(n):
        for j in range(n):
            if i != j:
                d1 = 1 + int(max_dist * _ran0())
                A[i][j] = A[j][i] = d1

    for i in range(n):
        for j in range(n):
            if i != j:
                r1 = _ran0()
                f1 = 1 + int(max_flow * r1)
                B[0][i][j] = B[0][j][i] = f1
                for kk in range(1, k):
                    _ran0()  # r2 = RN consumido (igual que el C)
                    if corr >= 0:
                        fk = 1 + int(max_flow * _correl_val(r1, corr))
                    else:
                        fk = 1 + int(max_flow * (1.0 - _correl_val(r1, -corr)))
                    B[kk][i][j] = B[kk][j][i] = fk

    header = (
        f"facilities = {n} objectives = {k} max_distances = {max_dist} "
        f"max flows = {max_flow} correlation = {corr:.6f} seed = {seed}"
    )
    lines = [header]
    lines += _fmt_rows(A)
    for b in B:
        lines.append("")
        lines += _fmt_rows(b)
    text = "\n".join(lines) + "\n"
    return {"n": n, "k": k, "corr": corr, "seed": seed, "A": A, "B": B, "text": text}


def make_qap_rl(
    n=30, k=2, corr=(0.0,), overlap=0.7, A0=-5, B0=5, M=0, K0=1, m0=100, seed=23453464
):
    """Port de `makeQAPrl.cc`: distancias euclídeas + flujos log-uniformes.

    Coordenadas = clusters de puntos (Taillard'95) con radios M/m y K puntos;
    flujos `f = (int)10^((B-A)*X+A)` (A<0 => sparse); objetivos k>=2 con
    correlación `corr[k-1]` y solapamiento `overlap` respecto al primero.

    Devuelve dict con n, k, corr (lista), overlap, A0, B0, M, K0, m0, seed,
    A, B (lista), header, text y pos (coordenadas XY).
    """
    global _seed
    _seed = seed
    if not isinstance(corr, (list, tuple)):
        corr = [corr] * (k - 1)
    corr = list(corr) + [0.0] * (k - 1 - len(corr))

    # -- puntos en el plano (point_in_plane, Taillard'95)
    pos = []
    num = 0
    done = False
    while num < n and not done:
        theta_c = _ran0() * 2.0 * math.pi
        R = int(_ran0() * M)
        N = int(_ran0() * K0) + 1
        for _ in range(N):
            if num >= n:
                done = True
                break
            theta = _ran0() * 2.0 * math.pi
            r = int(_ran0() * m0)
            pos.append(
                (
                    int(R * math.cos(theta_c) + r * math.cos(theta)),
                    int(R * math.sin(theta_c) + r * math.sin(theta)),
                )
            )
            num += 1

    A = [[0] * n for _ in range(n)]
    B = [[[0] * n for _ in range(n)] for _ in range(k)]
    max_dist = 0
    for i in range(n):
        for j in range(n):
            d1 = int(
                math.sqrt((pos[i][0] - pos[j][0]) ** 2 + (pos[i][1] - pos[j][1]) ** 2)
            )
            A[i][j] = A[j][i] = d1
            if d1 > max_dist:
                max_dist = d1

    max_flow = 0
    fk = 0
    for i in range(n):
        for j in range(n):
            if i != j:
                r1 = _ran0()
                f1 = int(10.0 ** ((B0 - A0) * r1 + A0))
                B[0][i][j] = B[0][j][i] = f1
                if f1 > max_flow:
                    max_flow = f1
                for kk in range(1, k):
                    r2 = _ran0()
                    if r2 > overlap:
                        if B[0][i][j] == 0:
                            r2 = _ran0() * B0
                            fk = int(10.0**r2)
                            B[kk][i][j] = B[kk][j][i] = fk
                        else:
                            fk = 0
                            B[kk][i][j] = B[kk][j][i] = fk
                    else:
                        _ran0()  # r2 = RN consumido dentro del else (igual C)
                        if corr[kk - 1] >= 0:
                            val = _correl_val(r1, corr[kk - 1])
                        else:
                            val = 1.0 - _correl_val(r1, -corr[kk - 1])
                        fk = int(10.0 ** ((B0 - A0) * val + A0))
                        B[kk][i][j] = B[kk][j][i] = fk
                    if fk > max_flow:
                        max_flow = fk

    header = (
        f"facilities = {n} objectives = {k} max_distances = {max_dist} "
        f"max flows = {max_flow} overlap =  {overlap:.2f} seed = {seed}\n"
    )
    for kk in range(1, k):
        header += f"correlation{kk} = {corr[kk - 1]:.3f} "
    header += f"A = {A0} B = {B0} M = {M} K = {K0} m = {m0}"
    lines = [header]
    lines += _fmt_rows(A)
    for b in B:
        lines.append("")
        lines += _fmt_rows(b)
    text = "\n".join(lines) + "\n"
    return {
        "n": n,
        "k": k,
        "corr": corr,
        "overlap": overlap,
        "a": A0,
        "b": B0,
        "M": M,
        "K": K0,
        "m0": m0,
        "seed": seed,
        "pos": pos,
        "A": A,
        "B": B,
        "header": header,
        "text": text,
    }


def make_kc(
    n=10,
    k=2,
    corr=0.0,
    max_flow=100,
    max_dist=100,
    seed=23453464,
    path=None,
    emit_json=True,
):
    """Instancia KC uniforme (port fiel de `makeQAPuni.cc`) y, opcional, guarda en `path`.

    Antes generaba matrices "sintéticas" propias; desde la verificación contra
    el C original genera exactamente lo mismo que `makeQAPuni` con los mismos
    parámetros (mismo PRNG `ran0`, mismo formato de archivo).

    `emit_json`: además del .dat escribe la instancia en el estándar único
    (`.instance.json` = configuración + `.data.json` = matrices), el esquema
    declarado que usa el resto del builder para instancias reproducibles.
    """
    out = make_qap_uni(
        n=n, k=k, corr=corr, max_flow=max_flow, max_dist=max_dist, seed=seed
    )
    if path:
        Path(path).write_text(out["text"])
        if emit_json:
            write_instance_json(out | {"kind": "uni"}, path)
    return out


def make_kc_rl(
    n=10,
    k=2,
    corr=(0.0,),
    overlap=0.7,
    a=-5,
    b=5,
    m=0,
    kk=1,
    r=100,
    seed=23453464,
    path=None,
    emit_json=True,
):
    """Instancia KC real-like (port fiel de `makeQAPrl.cc`) y, opcional, guarda en `path`.

    `emit_json`: escribe también la instancia en el estándar único (ver `make_kc`).
    """
    out = make_qap_rl(
        n=n, k=k, corr=corr, overlap=overlap, A0=a, B0=b, M=m, K0=kk, m0=r, seed=seed
    )
    if path:
        Path(path).write_text(out["text"])
        if emit_json:
            write_instance_json(out | {"kind": "rl"}, path)
    return out


def build_instance_manifest(
    info: dict, data_path, created_at: str | None = None
) -> dict:
    """Manifiesto `<stem>.instance.json` (CONFIGURACIÓN, sin las matrices).

    Formato del estándar único de instancias (ver `instances/build/instance.py`
    y `instances/format.md`): el manifiesto es CONFIGURACIÓN y `data_file`
    apunta a `<stem>.data.json` con el contenedor `matrices`.

    `info` es el dict devuelto por `make_qap_uni`/`make_qap_rl` (+ `kind`); el
    nombre del archivo de datos deriva del de la instancia (`<stem>.data.json`).

    REPRODUCIBILIDAD: `created_at` es solo informativo. Si se pasa el valor de
    un manifiesto ya existente (ver `write_instance_json`), regenerar la misma
    instancia produce EXACTAMENTE los mismos bytes (misma instancia = mismo
    `instance_hash`).
    """
    from datetime import datetime, timezone

    data_path = Path(data_path)
    n = int(info["n"])
    k = int(info["k"])
    kind = str(info.get("kind", "uni"))
    if kind == "rl":
        params = {
            "n": n,
            "k": k,
            "seed": int(info["seed"]),
            "corr": [float(c) for c in info["corr"]],
            "overlap": float(info["overlap"]),
            "A0": int(info["a"]),
            "B0": int(info["b"]),
            "M": int(info["M"]),
            "K": int(info["K"]),
            "m0": int(info["m0"]),
        }
    else:
        params = {
            "n": n,
            "k": k,
            "seed": int(info["seed"]),
            "corr": float(info["corr"]),
            "max_flow": info.get("max_flow", info.get("max_flows", 100)),
            "max_dist": info.get("max_dist", info.get("max_distances", 100)),
        }
    # cada objetivo es la combinación (distancia A, flujo B[i]) del mQAP
    objectives = [
        {
            "name": f"flujo_{i}",
            "kind": "qap",
            "distance_matrix": "A",
            "flow_matrix": f"B[{i}]",
        }
        for i in range(k)
    ]
    problem = {
        "type": "permutation",
        "n_var": n,
        "n_obj": k,
        "n_const": 0,
        "xl": [0] * n,
        "xu": [n - 1] * n,
        "var_label": "asignación instalación->locación",
        "objectives": objectives,
    }
    return _build_manifest(
        suite="mQAP",
        name=data_path.stem,
        data_file=f"{data_path.stem}.data.json",
        problem=problem,
        format="KC",
        generator={
            "engine": "KC (Knowles-Corne)",
            "kind": kind,
            "params": params,
        },
        source={
            "kind": "generator",
            "paper": "Knowles & Corne 2003 (EMO), test suite KC",
            "url": "https://staff.cs.manchester.ac.uk/~jknowles/mQAP/",
            "verified": True,
        },
        tags=["kc", kind, f"n{n}", f"k{k}"],
        created_at=(
            created_at or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        ),
    )


def build_data_doc(info: dict, name: str) -> dict:
    """Documento `<stem>.data.json` — contenedor `matrices`.

    Matrices NOMBRADAS del estándar (ver `instances/build/instance.py`):
    `A` (distancias, n×n) y `B` (lista de k matrices de flujo, n×n), con los
    enteros exactos del `.dat`, más `n`/`k` como control. `info` es el dict
    devuelto por `make_qap_uni`/`make_qap_rl`.
    """
    return _build_data_doc(
        name, info["n"], info["k"], matrices={"A": info["A"], "B": info["B"]}
    )


def _existing_created_at(path) -> str | None:
    """Reutiliza el `created_at` de un manifiesto ya guardado (reproducibilidad:
    regenerar la misma instancia no debe cambiar sus bytes)."""
    try:
        return json.loads(Path(path).read_text()).get("created_at")
    except Exception:
        return None


def write_instance_json(info: dict, data_path: str):
    """Escribe la instancia en el estándar único al lado de `data_path`:

        `<stem>.instance.json`  configuración (manifiesto, sin matrices)
        `<stem>.data.json`      datos (contenedor `matrices`: A y B)

    `info` es el dict devuelto por `make_qap_uni`/`make_qap_rl` (+ `kind`).
    Si ya existe el manifiesto se conserva su `created_at`, de modo que
    re-escribir la misma instancia es byte-idéntico (mismo `instance_hash`).
    """
    import json

    data_path = Path(data_path)
    json_path = data_path.with_name(data_path.stem + ".instance.json")
    manifest = build_instance_manifest(
        info, data_path, created_at=_existing_created_at(json_path)
    )
    data_doc = build_data_doc(info, data_path.stem)
    data_json_path = data_path.with_name(data_path.stem + ".data.json")
    json_path.write_text(json.dumps(manifest, indent=2) + "\n")
    data_json_path.write_text(json.dumps(data_doc, indent=2) + "\n")
    return str(json_path)


if __name__ == "__main__":
    import sys

    args = sys.argv[1:]
    if args and args[0] in ("uni", "rl"):
        mode = args.pop(0)
    else:
        mode = "uni"

    kw = {}
    emit_json = True
    for i in range(0, len(args) - 1, 2):
        t, v = args[i], args[i + 1]
        if t == "-n":
            kw["n"] = int(v)
        elif t == "-k":
            kw["k"] = int(v)
        elif t == "-c":
            kw["corr"] = float(v)
        elif t == "-c1":
            kw["corr"] = [float(v)]
        elif t == "-c2":
            kw["corr"] = [0.0, float(v)]
        elif t == "-c3":
            kw["corr"] = [0.0, 0.0, float(v)]
        elif t == "-f":
            kw["max_flow"] = int(v)
        elif t == "-d":
            kw["max_dist"] = int(v)
        elif t == "-s":
            kw["seed"] = int(v)
        elif t == "-ov":
            kw["overlap"] = float(v)
        elif t == "-A":
            kw["a"] = int(v)
        elif t == "-B":
            kw["b"] = int(v)
        elif t == "-M":
            kw["m"] = int(v)
        elif t == "-K":
            kw["kk"] = int(v)
        elif t == "-m":
            kw["r"] = int(v)
        elif t == "-o":
            kw["path"] = v
        elif t == "--json":
            emit_json = bool(v.lower() in ("1", "true", "yes"))
        elif t == "--no-json":
            emit_json = False
    path = kw.pop("path", None)

    if mode == "rl":
        info = make_kc_rl(path=path, emit_json=emit_json, **kw)
        print(
            f"KC-rl generada: n={info['n']}, k={info['k']}, seed={info['seed']}"
            f" (A={info['a']},B={info['b']},M={info['M']},K={info['K']},m={info['m0']})"
            + (f" -> {path}" if path else "")
        )
    else:
        info = make_kc(path=path, emit_json=emit_json, **kw)
        print(
            f"KC-uni generada: n={info['n']}, k={info['k']}, corr={info['corr']}, "
            f"seed={info['seed']}" + (f" -> {path}" if path else "")
        )
    if path and emit_json:
        print(
            f"    + manifiesto: {Path(path).stem}.instance.json (config)"
            f" + {Path(path).stem}.data.json (matrices)"
        )
