"""Import the actual saved HTTP/model/tool observations and scores into LangSmith."""
from __future__ import annotations
import concurrent.futures
import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from dotenv import dotenv_values
from langsmith import Client

ROOT = Path(__file__).resolve().parent
CONFIG = dotenv_values(ROOT.parent / ".env")
for key, value in CONFIG.items():
    if key.startswith("LANGSMITH_") and value:
        os.environ[key] = value
PROJECT = CONFIG.get("LANGSMITH_PROJECT", "KnowPilot-evaluation")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def dt(timestamp):
    return datetime.fromtimestamp(timestamp, timezone.utc)


def order(timestamp, run_id):
    return dt(timestamp).strftime("%Y%m%dT%H%M%S%fZ") + str(run_id)


def publish_case(detail):
    checkpoint = ROOT / "results" / "published" / (detail["id"] + ".json")
    if checkpoint.exists():
        return load(checkpoint)
    record = load(ROOT / "results" / "hotpot" / (detail["id"] + ".json"))
    root_id = uuid.uuid5(uuid.NAMESPACE_URL, f"nodagent:hotpot:{detail['id']}:{record['started_unix']}")
    root_order = order(record["started_unix"], root_id)
    client = Client(auto_batch_tracing=False, timeout_ms=30000)
    client.create_run(name="KnowPilot HotpotQA · recorded HTTP request", run_type="chain", id=root_id,
        trace_id=root_id, dotted_order=root_order, project_name=PROJECT,
        start_time=dt(record["started_unix"]), end_time=dt(record["started_unix"]+record["latency_s"]),
        inputs={"question": record["question"], "request_message": record["request_message"], "top_k": record["top_k"]},
        outputs=record.get("response", {}), tags=["knowpilot-evaluation", "hotpotqa", "imported-from-local"],
        extra={"metadata": {"case_id": detail["id"], "thread_id": record["thread_id"],
               "workspace_id": record["workspace_id"], "recorded_observation": True,
               "note": "Imported actual saved observations; original execution was not rerun. Child layout is simplified."}})
    events = [json.loads(line) for path in (ROOT / "results" / "traces").glob("*"+record["thread_id"]+".jsonl")
              for line in path.read_text(encoding="utf-8").splitlines()]
    starts = {event["run_id"]: event for event in events if event["event"] in ("model_start", "tool_start")}
    imported = 0
    for event in events:
        if event["event"] not in ("model_end", "tool_end", "model_error", "tool_error"):
            continue
        start = starts.get(event["run_id"])
        if not start:
            continue
        model = event["event"].startswith("model_")
        child_id = uuid.UUID(event["run_id"])
        inputs = {"messages": start.get("messages", [])} if model else {"input": start.get("input")}
        outputs = {"generations": [[{"message": message, "text": message.get("content", "")} for message in event.get("messages", [])]],
                   "llm_output": event.get("llm_output")} if model else {"output": event.get("output")}
        client.create_run(name="DeepSeek model call" if model else start.get("name", "tool"),
            run_type="llm" if model else "tool", id=child_id, parent_run_id=root_id,
            trace_id=root_id, dotted_order=root_order+"."+order(start["time"], child_id), project_name=PROJECT,
            start_time=dt(start["time"]), end_time=dt(event["time"]), inputs=inputs, outputs=outputs,
            error=str(event.get("error")) if event.get("error") else None,
            extra={"metadata": {"ls_provider": "deepseek" if model else "knowpilot", "ls_model_name": CONFIG.get("DEEPSEEK_MODEL"),
                                "recorded_observation": True}})
        imported += 1
    feedback = {"answer_em": detail["answer_em"], "answer_f1": detail["answer_f1"],
                "support_article_recall": detail["support_article_recall"]}
    for name, metric in detail.get("ragas", {}).items():
        if metric.get("status") == "ok":
            feedback["ragas_"+name] = metric["value"]
    if detail.get("citation_support") is not None:
        feedback["citation_support"] = detail["citation_support"]
    for name, value in feedback.items():
        client.create_feedback(root_id, key=name, score=value,
            feedback_source_type="model" if name.startswith("ragas_") or name == "citation_support" else "api",
            comment="Public adapted subset; official answer scorer for EM/F1; model judge scores are not human judgments.")
    result = {"case_id": detail["id"], "root_run_id": str(root_id), "imported_child_runs": imported,
              "feedback_keys": list(feedback)}
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    checkpoint.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Published", detail["id"], imported, "actual model/tool calls", flush=True)
    return result


def publish_retrieval(detail):
    case_id = "miracl-" + detail["id"]
    checkpoint = ROOT / "results" / "published" / (case_id + ".json")
    if checkpoint.exists():
        return load(checkpoint)
    record = load(ROOT / "results" / "miracl" / (detail["id"] + ".json"))
    root_id = uuid.uuid5(uuid.NAMESPACE_URL, f"nodagent:miracl:{detail['id']}:{record['started_unix']}")
    client = Client(auto_batch_tracing=False, timeout_ms=30000)
    client.create_run(name="KnowPilot MIRACL · recorded HTTP search", run_type="chain", id=root_id,
        trace_id=root_id, dotted_order=order(record["started_unix"], root_id), project_name=PROJECT,
        start_time=dt(record["started_unix"]), end_time=dt(record["started_unix"]+record["latency_s"]),
        inputs={"question": record["question"], "top_k": record["top_k"]}, outputs=record["response"],
        tags=["knowpilot-evaluation", "miracl-zh", "imported-from-local"],
        extra={"metadata": {"case_id": case_id, "workspace_id": record["workspace_id"], "recorded_observation": True,
               "setting": "50 seeded dev queries, reduced 2000-passage corpus; not official full-corpus leaderboard"}})
    feedback = {"hit_at_5": float(detail["hit_at_5"]), "recall_at_10": detail["recall_at_10"],
                "ndcg_at_10": detail["ndcg_at_10"]}
    for name, value in feedback.items():
        client.create_feedback(root_id, key=name, score=value, feedback_source_type="api",
                               comment="Official MIRACL relevance judgments; adapted reduced-corpus subset.")
    result = {"case_id": case_id, "root_run_id": str(root_id), "imported_child_runs": 0, "feedback_keys": list(feedback)}
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    checkpoint.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Published", case_id, flush=True)
    return result


if __name__ == "__main__":
    details = load(ROOT / "results" / "hotpot-details.json")
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(publish_case, details))
    retrieval_details = load(ROOT / "results" / "miracl-details.json")
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        retrieval_results = list(pool.map(publish_retrieval, retrieval_details))
    results += retrieval_results
    client = Client()
    first = client.read_run(results[0]["root_run_id"], load_child_runs=True)
    url = client.get_run_url(run=first, project_name=PROJECT)
    observed = {"project": PROJECT, "published_cases": len(results),
        "qa_cases": len(details), "retrieval_cases": len(retrieval_results),
        "child_runs_imported": sum(row["imported_child_runs"] for row in results),
        "sample_run_url": url, "sample_run_verified": first.outputs is not None,
        "sample_child_runs_verified": len(first.child_runs or []),
        "import_method": "Actual locally recorded requests, original timestamps, simplified model/tool child layout"}
    (ROOT / "results" / "langsmith-published.json").write_text(json.dumps(observed, ensure_ascii=False, indent=2), encoding="utf-8")
    expected = {row["root_run_id"]: set(row["feedback_keys"]) for row in results}
    visible = {str(run.id) for run in client.list_runs(project_name=PROJECT, is_root=True,
                                                     run_ids=list(expected), limit=100)}
    from collections import defaultdict
    actual = defaultdict(set)
    feedback_records = list(client.list_feedback(run_ids=list(expected)))
    for item in feedback_records:
        actual[str(item.run_id)].add(item.key)
    missing = {run_id: sorted(keys-actual[run_id]) for run_id, keys in expected.items() if keys-actual[run_id]}
    readback = {"expected_cases": len(expected), "visible_case_roots": len(set(expected)&visible),
        "feedback_records": len(feedback_records), "missing_feedback": missing,
        "all_case_runs_verified": set(expected) <= visible and not missing}
    (ROOT / "results" / "langsmith-readback.json").write_text(json.dumps(readback, ensure_ascii=False, indent=2), encoding="utf-8")
    if not readback["all_case_runs_verified"]:
        raise RuntimeError("LangSmith readback did not verify every case and feedback key")
    print(json.dumps(observed, ensure_ascii=False), flush=True)
