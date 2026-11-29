"""Exercise real HTTP endpoints; checkpoint every completed benchmark request."""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent
BASE = "http://127.0.0.1:18000/api"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def extract_answer(answer):
    marker = re.search(r"(?im)^\s*(?:\*\*)?FINAL_ANSWER(?:\*\*)?\s*:\s*(.+)$", answer)
    if marker:
        return re.sub(r"\[\d+\]", "", marker.group(1)).strip().strip("*` "), True
    return answer.strip(), False


def evaluate_hotpot(sample, fixture):
    path = ROOT / "results" / "hotpot" / (sample["id"] + ".json")
    if path.exists():
        return load(path)
    workspace_id = fixture["workspace_id"]
    thread_id = "eval-hp-" + sample["id"]
    user_id = "eval-20261018"
    prompt = (
        "请根据当前 Workspace 中的知识库文档回答下面的问题，必须检索文档并保留来源引用。\n"
        "Answer in English. Briefly explain the answer with source citations. "
        "On the last line, write FINAL_ANSWER: followed only by the short answer "
        "(a name, number, date, or yes/no), without a citation on that last line.\n\n"
        + sample["question"]
    )
    record = {"id": sample["id"], "row_index": sample["row_index"], "question": sample["question"],
              "reference_answer": sample["answer"], "supporting_facts": sample["supporting_facts"],
              "workspace_id": workspace_id, "thread_id": thread_id, "user_id": user_id,
              "request_message": prompt, "top_k": 10, "started_unix": time.time()}
    started = time.perf_counter()
    try:
        with httpx.Client(trust_env=False, timeout=240) as client:
            created = client.post(f"{BASE}/workspaces/{workspace_id}/threads", json={
                "user_id": user_id, "thread_id": thread_id, "title": "HotpotQA evaluation"})
            if created.status_code not in (201, 409):
                created.raise_for_status()
            response = client.post(f"{BASE}/workspaces/{workspace_id}/chat", json={
                "user_id": user_id, "thread_id": thread_id, "message": prompt, "top_k": 10})
            record["http_status"] = response.status_code
            response.raise_for_status()
            result = response.json()
            record["response"] = result
            record["completed"] = result.get("status") == "completed"
            record["predicted_answer"], record["answer_format_ok"] = extract_answer(result.get("answer", ""))
    except Exception as error:
        record.update(completed=False, error_type=type(error).__name__, error=str(error)[:1000])
    record["latency_s"] = time.perf_counter() - started
    save(path, record)
    print(f"HotpotQA {sample['id']}: completed={record['completed']}, {record['latency_s']:.1f}s", flush=True)
    return record


def evaluate_miracl(query, workspace_id):
    path = ROOT / "results" / "miracl" / (query["id"] + ".json")
    if path.exists():
        return load(path)
    record = {"id": query["id"], "question": query["question"], "qrels": query["qrels"],
              "workspace_id": workspace_id, "top_k": 10, "started_unix": time.time()}
    start = time.perf_counter()
    try:
        with httpx.Client(trust_env=False, timeout=120) as client:
            response = client.post(f"{BASE}/workspaces/{workspace_id}/search", json={"query": query["question"], "top_k": 10})
            record["http_status"] = response.status_code
            response.raise_for_status()
            record.update(response=response.json(), completed=True)
    except Exception as error:
        record.update(completed=False, error_type=type(error).__name__, error=str(error)[:1000])
    record["latency_s"] = time.perf_counter() - start
    save(path, record)
    print(f"MIRACL {query['id']}: completed={record['completed']}, {record['latency_s']:.2f}s", flush=True)
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("suite", choices=["miracl", "hotpot"])
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.suite == "hotpot":
        data = load(ROOT / "data" / "hotpot_subset.json")["samples"][:args.limit]
        fixtures = load(ROOT / "results" / "hotpot_fixtures.json")["workspaces"]
        jobs = [(sample, fixtures[sample["id"]]) for sample in data if sample["id"] in fixtures]
        if len(jobs) != len(data):
            raise RuntimeError("Fixtures are not all ready; finish ingest before running this batch")
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            results = list(pool.map(lambda pair: evaluate_hotpot(*pair), jobs))
    else:
        data = load(ROOT / "data" / "miracl_subset.json")["queries"][:args.limit]
        fixture = load(ROOT / "results" / "miracl_fixtures.json")
        if len(fixture["document_ids"]) != 2000:
            raise RuntimeError("MIRACL import is incomplete")
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            results = list(pool.map(lambda query: evaluate_miracl(query, fixture["workspace_id"]), data))
    print(f"Finished {len(results)} requests; completed {sum(bool(row['completed']) for row in results)}", flush=True)


if __name__ == "__main__":
    main()
