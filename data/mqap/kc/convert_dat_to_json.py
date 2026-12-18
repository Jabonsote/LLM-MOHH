"""Convierte los `.dat` oficiales KC al estándar único JSON (config + datos).

La verdad de las instancias oficiales son los `.dat` originales (generados por
los binarios C de Knowles-Corne). Este script **no regenera nada**: lee cada
`.dat` con el parser KC y embeve las matrices tal cual (element-wise idénticas)
en `<stem>.data.json` (datos), con su `<stem>.instance.json` (configuración:
problema, parámetros del generador, fuente) — estándar en
`instances/templates/instance.template.json`.

Flujo por archivo:
    .dat --read_kc()--> A, B, n, k --> build_instance_manifest()/build_data_doc()
        --> .instance.json (config) + .data.json (matrices)
    config --read_kc_json()--> A', B'  ==  A, B  (verificación)     --> OK/FAIL

Uso:
    micromamba run -n <env> python -m instances.mqap.kc.convert_dat_to_json \
        [data_dir] [--check-only]
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
from instances.mqap.kc.generator import build_data_doc, build_instance_manifest
from instances.mqap.kc.parser import read_kc, read_kc_header_fields, read_kc_json

DEFAULT_DATA_DIR = Path(__file__).parent / "data" / "kc"

# extensiones del estándar
CONF_SUFFIX = ".instance.json"  # configuración (manifiesto)
DATA_SUFFIX = ".data.json"  # datos (contenedor `matrices`)


def _kind_from_name(stem: str) -> str:
    if "uni" in stem:
        return "uni"
    if "rl" in stem:
        return "rl"
    raise ValueError(f"No se pudo inferir kind (uni/rl) del nombre: {stem}")


def _info_from_dat(dat_path: Path):
    """Dict `info` (contrato de `build_instance_manifest`) a partir de un `.dat`."""
    inst = read_kc(dat_path)
    h = read_kc_header_fields(dat_path)
    kind = _kind_from_name(dat_path.stem)
    base = {
        "kind": kind,
        "n": inst["n"],
        "k": inst["k"],
        "seed": int(h["seed"]) if "seed" in h else None,
        "A": inst["A"],
        "B": inst["B"],
    }
    if kind == "uni":
        base.update(
            {
                "corr": float(h.get("correlation") or 0.0),
                "max_flow": int(h.get("max_flows") or 100),
                "max_dist": int(h.get("max_distances") or 100),
            }
        )
    else:
        corrs = [float(c) for c in (h.get("correlations") or [])]
        if not corrs and "correlation" in h:
            corrs = [float(h["correlation"])]
        need = inst["k"] - 1
        corrs = (corrs + [0.0] * need)[:need]
        base.update(
            {
                "corr": corrs,
                "overlap": float(h["overlap"]) if "overlap" in h else 0.7,
                "a": int(h.get("a") or -5),
                "b": int(h.get("b") or 5),
                "M": int(h.get("m") or 0),
                "K": int(h.get("k") or 1),
                "m0": int(h.get("m0") or 100),
            }
        )
    return base, inst


def convert_one(
    dat_path: Path, out_path: Path | None = None, dry_run: bool = False
) -> tuple[bool, str]:
    """Convierte un `.dat` a JSON (config + data) y verifica la igualdad.

    Devuelve (ok, mensaje). `ok=False` si falla la conversión o la verificación.
    Con `dry_run=True` solo verifica los archivos existentes (no escribe nada,
    no los regenera) — modo `--check-only` del CLI.
    """
    import json

    dat_path = Path(dat_path)
    conf_path = out_path or dat_path.with_name(dat_path.stem + CONF_SUFFIX)
    data_path = dat_path.with_name(dat_path.stem + DATA_SUFFIX)
    conf_path = Path(conf_path)

    info, inst = _info_from_dat(dat_path)

    if info["seed"] is None:
        return False, f"no se pudo recuperar el seed del .dat: {dat_path.name}"

    manifest = build_instance_manifest(
        info, dat_path, created_at=_existing_created_at(conf_path)
    )
    # `data_file` relativo al manifiesto (robusto a traslados del repo).
    if conf_path.parent != dat_path.parent:
        manifest["data_file"] = str(Path(os.path.relpath(data_path, conf_path.parent)))
    data_doc = build_data_doc(info, dat_path.stem)

    if not dry_run:
        conf_path.write_text(json.dumps(manifest, indent=2) + "\n")
        data_path.write_text(json.dumps(data_doc, indent=2) + "\n")
    elif not conf_path.exists() or not data_path.exists():
        return False, "faltan archivos del estándar para verificar (config/data)"

    # ---- verificación: A/B del .json deben ser idénticos a los del .dat ----
    inst_json = read_kc_json(conf_path)
    if inst_json["n"] != inst["n"] or inst_json["k"] != inst["k"]:
        return False, (
            f"n/k difieren (dat={inst['n']}/{inst['k']}, "
            f"json={inst_json['n']}/{inst_json['k']})"
        )
    if not np.array_equal(inst_json["A"], inst["A"]):
        return False, "matriz A difiere del .dat"
    for i, (bj, bd) in enumerate(zip(inst_json["B"], inst["B"])):
        if not np.array_equal(bj, bd):
            return False, f"matriz B[{i}] difiere del .dat"

    return True, f"A/B idénticos (n={inst['n']}, k={inst['k']}, seed={info['seed']})"


def _existing_created_at(path) -> str | None:
    """Reutiliza el `created_at` de un manifiesto existente: regenerar los
    oficiales no debe cambiar sus bytes (reproducibilidad)."""
    import json

    try:
        return json.loads(Path(path).read_text()).get("created_at")
    except Exception:
        return None


def convert_all(data_dir: Path = DEFAULT_DATA_DIR, check_only: bool = False) -> int:
    data_dir = Path(data_dir)
    dats = sorted(data_dir.glob("*.dat"))
    if not dats:
        print(f"No hay .dat en {data_dir}")
        return 1

    failed = 0
    for dat in dats:
        if check_only:
            conf_path = dat.with_name(dat.stem + CONF_SUFFIX)
            data_path = dat.with_name(dat.stem + DATA_SUFFIX)
            if not conf_path.exists() or not data_path.exists():
                print(f"  [FALTA] {dat.name} -> {conf_path.name} / {data_path.name}")
                failed += 1
                continue
            ok, msg = convert_one(dat, conf_path, dry_run=True)
        else:
            ok, msg = convert_one(dat)
        status = "OK  " if ok else "FAIL"
        if not ok or "idénticos" not in (msg or ""):
            failed += int(not ok)
        print(f"  [{status}] {dat.name}: {msg}")

    verb = "verificados" if check_only else "convertidos y verificados"
    stats = f"{len(dats) - failed}/{len(dats)} archivos {verb} (config + data)."
    print(f"\n{stats}")
    return 1 if failed else 0


def main():
    args = sys.argv[1:]
    check_only = "--check-only" in args
    args = [a for a in args if a != "--check-only"]
    data_dir = Path(args[0]) if args else DEFAULT_DATA_DIR
    sys.exit(convert_all(data_dir, check_only=check_only))


if __name__ == "__main__":
    main()
