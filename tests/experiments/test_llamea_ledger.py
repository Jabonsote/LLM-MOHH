from pathlib import Path

from mohh.experiments.llamea_persistence import persist_llm_ledger
from mohh.experiments.store import ExperimentStore


def test_persist_llm_ledger_reindexes_appended_resume_ledger(tmp_path: Path) -> None:
    run = ExperimentStore(tmp_path / "experiments").create_run({}, {}, seed=42)
    ledger = run.directory / "llm/events.jsonl"
    ledger.parent.mkdir()
    ledger.write_text('{"event":1}\n', encoding="utf-8")
    persist_llm_ledger(run, ledger)

    ledger.write_text('{"event":1}\n{"event":2}\n', encoding="utf-8")
    persist_llm_ledger(run, ledger)

    run.verify()
