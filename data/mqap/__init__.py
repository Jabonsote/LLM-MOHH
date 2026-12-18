"""Suite **mQAP** (Multiobjective Quadratic Assignment Problem), formato KC.

Contrato del registry (plugin):
    - `name`         -> "mQAP"
    - `load(path)`   -> instancia cruda (A, B, n, k) vía read_kc
    - `make_problem(instance, ...)` -> problema pymoo KCMQAP

El formato se resuelve con el parser de `mQAP/KC` (Knowles-Corne); agregar más
formatos (p.ej. uno propio) implica añadir un parser y parametrizar `format`.

`load` acepta tanto el `.dat/.txt` KC como un manifiesto `.instance.json`
(esquema del estándar único, `instances/templates/instance.template.json`):
CONFIGURACIÓN + `<stem>.data.json` con el contenedor `matrices` (A/B), el
formato que escriben el generador y el conversor. En cualquier caso `load`
devuelve la instancia cruda A/B/n/k. Generadores:
`mQAP/kc/generator.py` y `mQAP/kc/convert_dat_to_json.py`.

Referencias y cita: `kc/reference.md`, generador oficial en instances/examples.md.
Config: `configuration.md`.
"""

from pathlib import Path

from instances.build.artifacts import load_manifest
from instances.build.registry import register_suite
from instances.mqap.kc.parser import read_kc, read_kc_header_fields, read_kc_json
from instances.mqap.kc.problem import KCMQAP

_SOURCE = {
    "kind": "paper/benchmark",
    "paper": "Knowles & Corne 2003 (EMO), test suite KC",
    "url": "https://staff.cs.manchester.ac.uk/~jknowles/mQAP/",
}


@register_suite
class mQAP:
    name = "mQAP"
    formats = ("KC",)
    # raíz del data/ de la suite, relativa al paquete `instances` (modularidad:
    # run.py/registry la usan para listar hosts sin conocer la suite)
    data_dir = Path("mqap/kc/data")

    @staticmethod
    def load(path, **kwargs):
        path = Path(path)
        if path.suffix == ".json":
            return read_kc_json(path, **kwargs)
        return read_kc(path, **kwargs)

    @staticmethod
    def make_problem(instance, **kwargs):
        return KCMQAP(
            n=instance["n"],
            k=instance["k"],
            A=instance["A"],
            B=instance["B"],
            **kwargs,
        )

    @staticmethod
    def to_manifest(instance, path):
        """Manifiesto de la instancia: variables del generador + fuente.

        Si `path` es ya un manifiesto `.instance.json` (o existe un `.json`
        hermano del `.dat` generado por el generador KC), se usa como base:
        conserva los params EXACTOS del generador.
        """
        path = Path(path)
        if path.suffix == ".json":
            try:
                return load_manifest(path)
            except Exception:
                pass
        return mQAP._manifest_from_header(instance, path)

    @staticmethod
    def _manifest_from_header(instance, path):
        sibling = path.with_name(path.stem + ".instance.json")
        if sibling.exists():
            try:
                return load_manifest(sibling)
            except Exception:
                pass
        header = {}
        try:
            header = read_kc_header_fields(path)
        except Exception:
            pass
        return {
            "name": instance.get("name") or path.stem,
            "format": instance.get("format") or "KC",
            "problem": {
                "n_var": instance["n"],
                "n_obj": instance["k"],
                "type": "permutation",
            },
            "generator": {
                "engine": "KC (Knowles-Corne)",
                "params": header,
            },
            "source": _SOURCE,
        }
