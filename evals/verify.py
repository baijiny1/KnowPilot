"""Audit completeness, provenance and arithmetic before declaring evaluation finished."""
from __future__ import annotations
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    summary = load(ROOT / "results" / "summary.json")
    retrieval = load(ROOT / "data" / "miracl_subset.json")
    qa = load(ROOT / "data" / "hotpot_subset.json")
    corpus = {row["docid"]: row for row in retrieval["corpus"]}
    assert len(corpus) == 2000
    assert len(retrieval["queries"]) == 50
    assert len(qa["samples"]) == 50
    for sample in qa["samples"]:
        source = load(ROOT / "data" / f"hotpot_{sample['row_index']:04}.json")
        assert not source["rows"][0]["truncated_cells"], "Public candidate context was truncated by dataset viewer"
    environment = load(ROOT / "results" / "environment.json")
    for source_file, digest in environment["source_sha256"].items():
        assert hashlib.sha256((ROOT.parent / source_file).read_bytes()).hexdigest() == digest, "Application code changed during evaluation"
    positives = {docid for query in retrieval["queries"] for docid, rel in query["qrels"].items() if rel > 0}
    assert positives <= corpus.keys(), "Positive references were dropped from corpus"
    miracl_files = list((ROOT / "results" / "miracl").glob("*.json"))
    hotpot_files = list((ROOT / "results" / "hotpot").glob("*.json"))
    assert len(miracl_files) == len(hotpot_files) == 50
    assert {load(path)["id"] for path in miracl_files} == {query["id"] for query in retrieval["queries"]}
    assert {load(path)["id"] for path in hotpot_files} == {sample["id"] for sample in qa["samples"]}
    for path in miracl_files:
        record = load(path)
        assert record["completed"] and record["http_status"] == 200
        assert all(row["metadata_json"]["original_id"] in corpus for row in record["response"]["results"])
    fixtures = load(ROOT / "results" / "hotpot_fixtures.json")["workspaces"]
    for path in hotpot_files:
        record = load(path)
        assert record["completed"] and record["http_status"] == 200
        allowed = set(fixtures[record["id"]]["document_ids"].values())
        assert all(source["document_id"] in allowed for source in record["response"]["sources"])
        judged = load(ROOT / "results" / "ragas" / (record["id"] + ".json"))
        for name in ("faithfulness", "answer_relevancy", "answer_accuracy"):
            metric = judged["metrics"][name]
            assert metric["status"] == "ok" and metric["value"] is not None and math.isfinite(metric["value"])
        assert judged["citation_support"]["status"] in ("ok", "no_citations")
    assert summary["retrieval"]["status"] == "complete"
    assert summary["qa"]["usage_covered_questions"] == 50
    details = load(ROOT / "results" / "miracl-details.json")
    expected_hit = sum(row["hit_at_5"] for row in details) / 50
    expected_recall = sum(row["recall_at_10"] for row in details) / 50
    assert math.isclose(expected_hit, summary["retrieval"]["scores"]["Success@5"])
    assert math.isclose(expected_recall, summary["retrieval"]["scores"]["R@10"])
    assert summary["existing_tests"]["passed"]
    functional = load(ROOT / "results" / "functional.json")
    assert "fatal_error" not in functional["context"] and len(functional["checks"]) == 18
    assert all(check["passed"] for check in functional["checks"])
    for key in ("physical_file",):
        assert Path(functional["context"][key]).resolve().is_relative_to(ROOT.parent.resolve())
    published = load(ROOT / "results" / "langsmith-published.json")
    assert published["published_cases"] == 100 and published["sample_run_verified"]
    readback = load(ROOT / "results" / "langsmith-readback.json")
    assert readback["all_case_runs_verified"] and readback["visible_case_roots"] == 100
    live = load(ROOT / "results" / "langsmith-live-verification.json")
    assert live["live_root_runs_observed"] > 0
    from dotenv import dotenv_values
    credentials = dotenv_values(ROOT.parent / ".env")
    secrets = [credentials[key].encode() for key in ("DEEPSEEK_API_KEY", "LANGSMITH_API_KEY") if credentials.get(key)]
    checked = 0
    for path in (ROOT / "results").rglob("*"):
        if path.is_file() and path.suffix in (".json", ".jsonl", ".log", ".md", ".html", ".csv", ".txt"):
            body = path.read_bytes()
            assert not any(secret in body for secret in secrets), f"Credential detected in result artifact: {path.name}"
            checked += 1
    manifest = []
    for path in sorted((ROOT / "data" / "miracl-corpus-raw").glob("*.jsonl.gz")):
        source = load(path.with_name(path.name + ".source.json"))
        digest = hashlib.file_digest(path.open("rb"), "sha256").hexdigest()
        assert digest == source["sha256"] == source["official_lfs_sha256"]
        manifest.append({"file": str(path.relative_to(ROOT)), "sha256": digest, "bytes": path.stat().st_size})
    result = {"passed": True, "public_retrieval_cases": 50, "public_qa_cases": 50,
              "ragas_scored_cases": 50, "live_functional_checks": 18, "existing_tests": 9,
              "langsmith_imported_cases": 100, "live_langsmith_trace_verified": True,
              "result_files_checked_for_credentials": checked,
              "official_corpus_files_verified": manifest}
    (ROOT / "results" / "completion-audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
