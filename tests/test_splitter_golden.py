import json
from pathlib import Path

from rag_service.ingestion.splitters import build_splitter

GOLDEN_PATH = Path(__file__).parent / "fixtures" / "golden_chunks.json"
GOLDEN = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))


def test_all_splitter_golden_snapshots():
    failures = []
    for name, case in GOLDEN.items():
        params = case["params"]
        splitter = build_splitter(name, chunk_size=params["chunk_size"], overlap=params["overlap"])
        drafts = splitter.split(case["input"], {"file_name": "golden.txt"})
        actual = [{"text": draft.text, "metadata": draft.metadata} for draft in drafts]
        if actual != case["expected"]:
            failures.append((name, actual, case["expected"]))
    assert not failures, [name for name, _, _ in failures]


def test_splitter_outputs_are_deterministic():
    case = GOLDEN["recursive"]
    params = case["params"]
    splitter = build_splitter("recursive", chunk_size=params["chunk_size"], overlap=params["overlap"])
    first = [draft.text for draft in splitter.split(case["input"])]
    second = [draft.text for draft in splitter.split(case["input"])]
    assert first == second
