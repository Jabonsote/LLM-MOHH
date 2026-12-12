"""Persistent model storage, automatic download and server readiness checks.

Weights live on persistent storage (never ``$HOME``, which is wiped on
clusters), inside the project itself: ``MOHH_MODELS_DIR`` overrides the root,
otherwise it is ``<project>/models`` detected from the package location.
The root (and the model folder) is created and verified before every use.

Downloading and loading are optional: ``huggingface_hub`` and the server
binaries (``vllm``, ``ollama``, ``strata``) are imported or invoked lazily, so
the platform runs without them. Enabling ``MOHH_AUTO_MODELS=1`` makes the
provider factories prepare the declared model and server before a search.
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".gguf", ".npz")
NON_WEIGHT = (
    "training_args.bin",
    "optimizer.bin",
    "scheduler.bin",
    "pytorch_model.bin.index.json",
)
TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "tokenizer.model",
    "vocab.json",
)
AUTO_MODELS_ENV = "MOHH_AUTO_MODELS"


def auto_models_enabled() -> bool:
    """Whether automatic model preparation was requested."""
    return os.environ.get(AUTO_MODELS_ENV, "").strip() in {"1", "true", "yes"}


def project_root() -> Path:
    """Return the repository root that contains this installed package."""
    return Path(__file__).resolve().parents[3]


def models_root(explicit: str | None = None) -> Path:
    """Resolve the persistent directory that stores model weights."""
    if explicit:
        return Path(explicit).expanduser().resolve()
    if os.environ.get("MOHH_MODELS_DIR"):
        return Path(os.environ["MOHH_MODELS_DIR"]).expanduser().resolve()
    return project_root() / "models"


def configure_hf_env(root: str | None = None) -> Path:
    """Point Hugging Face caches at the persistent root before any download."""
    resolved = models_root(root)
    resolved.mkdir(parents=True, exist_ok=True)
    logs = project_root() / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(resolved)
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(resolved / "hub"))
    return resolved


def safe_name(model_id: str) -> str:
    """Return a filesystem-safe directory name for a model id."""
    return model_id.replace("/", "--").replace(":", "-").strip("-")


def model_dir(model_id: str, root: str | None = None) -> Path:
    """Return the local directory where ``model_id`` lives or should live."""
    if Path(model_id).is_dir() and (Path(model_id) / "config.json").is_file():
        return Path(model_id).resolve()
    resolved = models_root(root)
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved / safe_name(model_id)


def verify_model(path: Path) -> dict[str, object]:
    """Check that weights are complete enough to load the model."""
    problems: list[str] = []
    if not path.is_dir():
        return {"ok": False, "path": str(path), "problems": ["directory missing"]}
    names = {item.name for item in path.iterdir() if item.is_file()}
    if "config.json" not in names:
        problems.append("missing config.json")
    weights = [
        name
        for name in names
        if name.endswith(WEIGHT_SUFFIXES) and name not in NON_WEIGHT
    ]
    if not weights:
        problems.append("no weight files")
    if any((path / name).stat().st_size <= 0 for name in weights):
        problems.append("empty weight file")
    if not any(name in names for name in TOKENIZER_FILES):
        problems.append("missing tokenizer")
    for name in names:
        if name.endswith(".safetensors.index.json"):
            index = json.loads((path / name).read_text(encoding="utf-8"))
            for shard in sorted(set(index.get("weight_map", {}).values())):
                if shard not in names:
                    problems.append(f"missing shard {shard}")
    return {"ok": not problems, "path": str(path), "problems": problems}


def download_model(model_id: str, root: str | None = None) -> Path:
    """Download ``model_id`` once into the persistent root and verify it."""
    resolved = configure_hf_env(root)
    target = model_dir(model_id, str(resolved))
    if verify_model(target)["ok"]:
        return target
    try:
        from huggingface_hub import snapshot_download  # type: ignore[import-not-found]
    except ImportError as error:
        raise RuntimeError(
            "automatic download requires huggingface_hub; install the "
            "'llamea'/'models' extra (pip install -e '.[llamea]') or run "
            "bash deploy/slurm/llama-all.sh, which prepares everything"
        ) from error
    target.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        model_id,
        local_dir=str(target),
        cache_dir=str(resolved / ".hf-cache"),
        max_workers=int(os.environ.get("HF_DOWNLOAD_WORKERS", "8")),
    )
    verification = verify_model(target)
    if not verification["ok"]:
        raise RuntimeError(f"incomplete model at {target}: {verification['problems']}")
    return target


def ensure_model(model_id: str, root: str | None = None) -> Path:
    """Return a verified local model path, downloading it when absent."""
    path = model_dir(model_id, root)
    check = verify_model(path)
    if check["ok"]:
        return path
    downloaded = download_model(model_id, root)
    final = verify_model(downloaded)
    if not final["ok"]:
        raise RuntimeError(
            f"incomplete model at {downloaded}: {final['problems']}"
        )
    return downloaded


def port_open(host: str, port: int, timeout: float = 0.5) -> bool:
    """Whether a TCP server accepts connections at ``host:port``."""
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def http_ready(url: str, timeout: float = 2.0) -> bool:
    """Whether an HTTP endpoint answers."""
    try:
        with urlopen(url, timeout=timeout):  # noqa: S310 - explicit local endpoint
            return True
    except (URLError, OSError, ValueError):
        return False


def wait_for(
    predicate: Callable[[], bool], seconds: float = 120.0, interval: float = 2.0
) -> bool:
    """Poll ``predicate`` until it holds or the deadline expires."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return False


def ollama_models(endpoint: str) -> set[str]:
    """Return the model names served by an Ollama endpoint."""
    try:
        with urlopen(f"{endpoint.rstrip('/')}/api/tags", timeout=5) as response:  # noqa: S310
            payload = json.loads(response.read())
    except (URLError, OSError, ValueError):
        return set()
    return {item["name"] for item in payload.get("models", []) if "name" in item}


def ensure_ollama_model(model: str, endpoint: str) -> bool:
    """Pull an Ollama model when it is not already served locally."""
    if model in ollama_models(endpoint):
        return True
    if shutil.which("ollama") is None:
        return False
    subprocess.run(["ollama", "pull", model], check=False)  # noqa: S603, S607
    return wait_for(lambda: model in ollama_models(endpoint), seconds=600)


def ensure_openai_server(endpoint: str, model_path: Path, server: str = "vllm") -> bool:
    """Start a local OpenAI-compatible server when its endpoint is down."""
    if http_ready(f"{endpoint.rstrip('/')}/models"):
        return True
    binary = shutil.which(server)
    if binary is None:
        return False
    port = endpoint.rstrip("/").rsplit(":", 1)[-1].split("/")[0]
    command = (
        [binary, "serve", str(model_path), "--port", port]
        if server == "vllm"
        else [binary, str(model_path), "--port", port]
    )
    subprocess.Popen(  # noqa: S603
        command,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    return wait_for(lambda: http_ready(f"{endpoint.rstrip('/')}/models"), seconds=600)
