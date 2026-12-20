#!/usr/bin/env bash
set -Eeuo pipefail

# Generic local LLaMEA launcher. It overlays only the LLM transport on the
# selected experiment configuration; search, MOEA, instances and priors stay
# in the source configuration.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

BASE_CONFIG="${CONFIG:-configs/llamea/cluster-50-experiment.json}"
OUTPUT_DIR="${OUTPUT:-results/llm-local/seed-42}"
PROVIDER="${PROVIDER:-openai-compatible}"
MODEL="${MODEL:-unsloth/gpt-oss-20b-GGUF:Q4_K_M}"
ENDPOINT="${ENDPOINT:-http://127.0.0.1:8080/v1}"
SERVER="${SERVER:-llama.cpp}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8080}"
CTX_SIZE="${CTX_SIZE:-4096}"
THREADS="${THREADS:-8}"
N_CPU_MOE="${N_CPU_MOE:-8}"
MAX_TOKENS="${MAX_TOKENS:-4096}"
REASONING="${REASONING:-off}"
REASONING_BUDGET="${REASONING_BUDGET:-0}"
MAX_REQUESTS="${MAX_REQUESTS:-}"
INSTANCE_LIMIT="${INSTANCE_LIMIT:-}"
INSTANCE_IDS="${INSTANCE_IDS:-}"
PROFILE="${PROFILE:-}"
MOEA_GENERATIONS="${MOEA_GENERATIONS:-}"
MOEA_POPULATION_SIZE="${MOEA_POPULATION_SIZE:-}"
SERVER_LOG="${SERVER_LOG:-logs/local/llm-server.log}"
RUNTIME_DIR="${RUNTIME_DIR:-.runtime/local-llamea}"
RUNTIME_CONFIG="$RUNTIME_DIR/config.json"
HEALTH_URL="${HEALTH_URL:-http://${HOST}:${PORT}/health}"
export MOHH_SANDBOX_BACKEND="${MOHH_SANDBOX_BACKEND:-docker}"

die() {
  printf 'error: %s\n' "$1" >&2
  exit 1
}

command -v uv >/dev/null || die "uv is required"
command -v curl >/dev/null || die "curl is required"
[[ -f "$BASE_CONFIG" ]] || die "configuration not found: $BASE_CONFIG"

if [[ "$SERVER" == "llama.cpp" ]]; then
  command -v llama-server >/dev/null || die "llama-server is required"
fi

mkdir -p "$RUNTIME_DIR" "$(dirname "$OUTPUT_DIR")" "$(dirname "$SERVER_LOG")"

BASE_CONFIG="$BASE_CONFIG" \
RUNTIME_CONFIG="$RUNTIME_CONFIG" \
ROOT_DIR="$ROOT_DIR" \
PROVIDER="$PROVIDER" \
MODEL="$MODEL" \
ENDPOINT="$ENDPOINT" \
MAX_TOKENS="$MAX_TOKENS" \
MAX_REQUESTS="$MAX_REQUESTS" \
INSTANCE_LIMIT="$INSTANCE_LIMIT" \
INSTANCE_IDS="$INSTANCE_IDS" \
PROFILE="$PROFILE" \
PARAMETERS_JSON="${PARAMETERS_JSON:-}" \
CONTEXT_WINDOW="$CTX_SIZE" \
ITERATIONS="${ITERATIONS:-}" \
MOEA_GENERATIONS="$MOEA_GENERATIONS" \
MOEA_POPULATION_SIZE="$MOEA_POPULATION_SIZE" \
python - <<'PY'
import json
import os
import shutil
from pathlib import Path

source = Path(os.environ["BASE_CONFIG"])
target = Path(os.environ["RUNTIME_CONFIG"])
repo = Path(os.environ["ROOT_DIR"])
config = json.loads(source.read_text(encoding="utf-8"))
generation = config.setdefault("generation", {})
generation["provider"] = os.environ["PROVIDER"]
generation["model"] = os.environ["MODEL"]
generation["endpoint"] = os.environ["ENDPOINT"]
parameters = dict(generation.get("parameters", {}))
parameters.pop("num_predict", None)
parameters.setdefault("temperature", 0)
parameters["max_tokens"] = int(os.environ["MAX_TOKENS"])
if os.environ.get("PARAMETERS_JSON"):
    extra = json.loads(os.environ["PARAMETERS_JSON"])
    if not isinstance(extra, dict):
        raise SystemExit("PARAMETERS_JSON must contain a JSON object")
    parameters.update(extra)
generation["parameters"] = parameters
generation["context_window"] = int(os.environ["CONTEXT_WINDOW"])
if os.environ.get("ITERATIONS"):
    config.setdefault("search", {})["iterations"] = int(os.environ["ITERATIONS"])
if os.environ.get("MAX_REQUESTS"):
    config["generation"]["max_requests"] = int(os.environ["MAX_REQUESTS"])
if os.environ.get("INSTANCE_LIMIT"):
    limit = int(os.environ["INSTANCE_LIMIT"])
    if limit < 1:
        raise SystemExit("INSTANCE_LIMIT must be positive")
    config["instances"] = config["instances"][:limit]
if os.environ.get("INSTANCE_IDS"):
    wanted = tuple(item for item in os.environ["INSTANCE_IDS"].split(",") if item)
    by_id = {item["id"]: item for item in config["instances"]}
    missing_ids = [item for item in wanted if item not in by_id]
    if missing_ids:
        raise SystemExit("unknown instance IDs: " + ",".join(missing_ids))
    config["instances"] = [by_id[item] for item in wanted]
if os.environ.get("PROFILE"):
    config["profile"] = os.environ["PROFILE"]
if os.environ.get("PROFILE") == "smoke":
    moea_parameters = config.setdefault("moea", {}).setdefault("parameters", {})
    moea_parameters["generations"] = int(os.environ.get("MOEA_GENERATIONS") or 2)
    moea_parameters["population_size"] = int(
        os.environ.get("MOEA_POPULATION_SIZE") or 10
    )
if os.environ.get("MOEA_GENERATIONS"):
    config.setdefault("moea", {}).setdefault("parameters", {})["generations"] = int(
        os.environ["MOEA_GENERATIONS"]
    )
if os.environ.get("MOEA_POPULATION_SIZE"):
    config.setdefault("moea", {}).setdefault("parameters", {})["population_size"] = int(
        os.environ["MOEA_POPULATION_SIZE"]
    )

missing = []
for item in config.get("instances", []):
    path = item.get("problem", {}).get("parameters", {}).get("path")
    if isinstance(path, str) and not (repo / path).is_file():
        missing.append(path)
if missing:
    raise SystemExit("missing configured instance files:\n" + "\n".join(missing))

# The canonical cluster configuration historically refers to operator sources
# under a deployment-only relative layout. Materialize those sources beside
# the transient config so local execution has the same operators without
# changing the canonical JSON or weakening its path-safety checks.
source_root = source.resolve().parent
initial = source_root / config["initial_source"]
target_initial = target.parent / Path(config["initial_source"]).name
if not initial.is_file() or initial.resolve() != target_initial.resolve():
    candidates = (
        initial,
        repo / "configs/validation/llamea-local/initial.py",
        repo / "configs/validation/a10/initial.py",
    )
    fallback = next((item for item in candidates if item.is_file()), None)
    if fallback is None:
        raise SystemExit("unable to locate the initial LLaMEA operator source")
    shutil.copyfile(fallback, target_initial)
    config["initial_source"] = target_initial.name

priors = []
for relative in config.get("strong_priors", []):
    prior = source_root / relative
    if not prior.is_file():
        prior = repo / "configs/validation/llamea-cluster" / Path(relative).name
    if not prior.is_file():
        raise SystemExit(f"unable to locate strong prior source: {relative}")
    # The runtime configuration lives outside the repository. Always copy
    # priors beside it and store a basename so validation and execution use
    # the same self-contained layout.
    target_prior = target.parent / Path(relative).name
    if prior.resolve() != target_prior.resolve():
        shutil.copyfile(prior, target_prior)
    priors.append(target_prior.name)
config["strong_priors"] = priors
target.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
PY

SERVER_PID=""
cleanup() {
  if [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

if [[ "$SERVER" == "llama.cpp" ]]; then
  if ! curl -fsS --max-time 2 "$HEALTH_URL" >/dev/null 2>&1; then
    printf 'starting llama.cpp: model=%s port=%s ctx=%s threads=%s cpu_moe_layers=%s\n' \
      "$MODEL" "$PORT" "$CTX_SIZE" "$THREADS" "$N_CPU_MOE"
    llama-server \
      --hf-repo "$MODEL" \
      --host "$HOST" \
      --port "$PORT" \
      --ctx-size "$CTX_SIZE" \
      --parallel 1 \
      --flash-attn on \
      --threads "$THREADS" \
      --threads-batch "$THREADS" \
      --n-cpu-moe "$N_CPU_MOE" \
      --reasoning "$REASONING" \
      --reasoning-budget "$REASONING_BUDGET" \
      >"$SERVER_LOG" 2>&1 &
    SERVER_PID=$!
  else
    printf 'reusing healthy local endpoint: %s\n' "$ENDPOINT"
  fi
fi

if [[ "$SERVER" != "none" ]]; then
  for _ in $(seq 1 900); do
    if curl -fsS --max-time 2 "$HEALTH_URL" >/dev/null 2>&1; then
      break
    fi
    if [[ -n "$SERVER_PID" ]] && ! kill -0 "$SERVER_PID" 2>/dev/null; then
      tail -n 80 "$SERVER_LOG" >&2 || true
      die "LLM server stopped before becoming ready"
    fi
    sleep 2
  done
  curl -fsS --max-time 2 "$HEALTH_URL" >/dev/null \
    || { tail -n 80 "$SERVER_LOG" >&2 || true; die "LLM endpoint did not become ready"; }
fi

printf 'validating LLaMEA configuration: provider=%s model=%s endpoint=%s\n' \
  "$PROVIDER" "$MODEL" "$ENDPOINT"
uv run --no-sync mohh search llamea validate "$RUNTIME_CONFIG"

printf 'starting local LLaMEA search: output=%s\n' "$OUTPUT_DIR"
exec uv run --no-sync mohh search llamea run "$RUNTIME_CONFIG" \
  --output-dir "$OUTPUT_DIR"
