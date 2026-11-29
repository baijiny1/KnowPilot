"""Live fixture-only checks for upload, memory scope, routing, streaming and HITL."""
from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
from backend.app.db.database import SessionLocal, engine
engine.echo = False
from backend.app.models import Document, DocumentChunk, Workspace

BASE = "http://127.0.0.1:18000/api"
USER = "eval-functional-20261018"
RESULT = ROOT / "results" / "functional.json"
checks = []
context = {}


def persist():
    RESULT.write_text(json.dumps({"context": context, "checks": checks}, ensure_ascii=False, indent=2), encoding="utf-8")


def check(name, passed, detail=None):
    checks.append({"name": name, "passed": bool(passed), "detail": detail})
    persist()
    print(name, "PASS" if passed else "FAIL", flush=True)


def snapshot(document_id):
    with SessionLocal() as db:
        doc = db.get(Document, document_id)
        count = db.query(DocumentChunk).filter(DocumentChunk.document_id == document_id).count()
        return {"record_exists": doc is not None, "chunks": count,
                "file_exists": bool(doc and (ROOT.parent / doc.file_path).resolve().exists())}


def workspace(client, suffix):
    name = "EVAL_20261018_FUNCTIONAL_" + suffix
    existing = [row for row in client.get(BASE + "/workspaces").json() if row["name"] == name]
    if existing:
        return existing[0]["id"]
    response = client.post(BASE + "/workspaces", json={"name": name, "description": "Synthetic live integration checks"})
    response.raise_for_status()
    return response.json()["id"]


def chat(client, wid, thread, message, stream=False):
    created = client.post(f"{BASE}/workspaces/{wid}/threads", json={"user_id": USER, "thread_id": thread})
    if created.status_code not in (201, 409):
        created.raise_for_status()
    return client.post(f"{BASE}/workspaces/{wid}/chat" + ("/stream" if stream else ""), json={
        "user_id": USER, "thread_id": thread, "message": message, "top_k": 5})


def main():
    if RESULT.exists():
        print("Functional results already exist; preserving previous live observations.")
        return
    with httpx.Client(trust_env=False, timeout=180) as client:
        a, b = workspace(client, "A"), workspace(client, "B")
        context.update(workspace_a=a, workspace_b=b, user_id=USER)
        persist()
        filename = "knowpilot-eval-delete-only.txt"
        text = "评测专用员工手册。\n试用期为45天。\n评测标记为 NOD-EVAL-ALPHA-20261018。\n"
        fixture = ROOT / "data" / filename
        fixture.write_text(text, encoding="utf-8")
        start = time.perf_counter()
        upload = client.post(f"{BASE}/workspaces/{a}/documents", files={"file": (filename, text.encode(), "text/plain")})
        check("上传请求正常接收", upload.status_code == 202, {"http_status": upload.status_code})
        upload.raise_for_status()
        doc = upload.json()
        document_id = doc["id"]
        physical = (ROOT.parent / doc["file_path"]).resolve()
        if not physical.is_relative_to(ROOT.parent.resolve()):
            raise RuntimeError("Refusing any destructive test outside project root")
        context.update(document_id=document_id, physical_file=str(physical))
        status = None
        for _ in range(120):
            status = client.get(f"{BASE}/workspaces/{a}/documents/{document_id}/status").json()
            if status["status"] in ("completed", "failed"):
                break
            time.sleep(0.5)
        check("Celery真实解析及入库", status["status"] == "completed", {"processing": status, "latency_s": time.perf_counter()-start})
        original = snapshot(document_id)
        check("文档记录、文件和Chunk均存在", original["record_exists"] and original["file_exists"] and original["chunks"] > 0, original)
        found = client.post(f"{BASE}/workspaces/{a}/search", json={"query": "试用期是多少天？", "top_k": 5}).json()["results"]
        check("上传文档可被真实检索", any(row["document_id"] == document_id and "45" in row["content"] for row in found))
        other = client.post(f"{BASE}/workspaces/{b}/search", json={"query": "NOD-EVAL-ALPHA-20261018", "top_k": 5}).json()["results"]
        check("空Workspace不返回另一空间文档", other == [], {"returned": len(other)})

        memory = client.put(f"{BASE}/workspaces/{a}/memories", json={"memory_scope": "user", "user_id": USER,
                            "memory_key": "eval_favorite_color", "memory_value": "紫罗兰色"})
        memory.raise_for_status()
        own = client.get(f"{BASE}/workspaces/{b}/memories", params={"user_id": USER}).json()
        check("同用户记忆跨Workspace可见", any(row["memory_value"] == "紫罗兰色" for row in own["user_memories"]))
        stranger = client.get(f"{BASE}/workspaces/{a}/memories", params={"user_id": "eval-other-user"}).json()
        check("用户记忆不串到另一用户", stranger["user_memories"] == [])
        local = client.put(f"{BASE}/workspaces/{a}/memories", json={"memory_scope": "workspace",
                           "memory_key": "eval_project_secret", "memory_value": "仅A空间可见"})
        local.raise_for_status()
        other_memory = client.get(f"{BASE}/workspaces/{b}/memories", params={"user_id": USER}).json()
        check("Workspace记忆不跨空间", other_memory["workspace_memories"] == [])
        remembered = chat(client, b, "eval-functional-memory-read", "根据你已保存的长期记忆，我最喜欢什么颜色？")
        remembered.raise_for_status()
        check("新Thread可用长期记忆回答", "紫罗兰" in remembered.json().get("answer", ""), {"answer": remembered.json()})
        updated = client.put(f"{BASE}/workspaces/{b}/memories", json={"memory_scope": "user", "user_id": USER,
                             "memory_key": "eval_favorite_color", "memory_value": "青绿色"})
        updated.raise_for_status()
        new_answer = chat(client, a, "eval-functional-memory-updated", "根据你已保存的长期记忆，我最喜欢什么颜色？")
        new_answer.raise_for_status()
        check("更新记忆后新Thread使用新值", "青绿" in new_answer.json().get("answer", ""), {"answer": new_answer.json()})
        removed = client.delete(f"{BASE}/workspaces/{b}/memories/{updated.json()['id']}")
        remaining = client.get(f"{BASE}/workspaces/{a}/memories", params={"user_id": USER}).json()
        check("删除用户记忆跨空间生效", removed.status_code == 204 and remaining["user_memories"] == [])

        stream = chat(client, a, "eval-functional-sse", "根据当前知识库员工手册，试用期是多少天？", stream=True)
        events = [line.split(":", 1)[1].strip() for line in stream.text.splitlines() if line.startswith("event:")]
        check("SSE完成并返回来源及文本事件", stream.status_code == 200 and "done" in events and "sources" in events and "token" in events,
              {"events": events, "http_status": stream.status_code})

        thread = "eval-functional-delete-reject"
        deletion = chat(client, a, thread, f"删除 document_id={document_id} 的文档。")
        deletion.raise_for_status()
        payload = deletion.json()
        check("删除前进入人工确认", payload.get("status") == "interrupted", payload)
        check("确认前没有删除副作用", snapshot(document_id) == original, snapshot(document_id))
        reject = client.post(f"{BASE}/workspaces/{a}/chat/resume", json={"user_id": USER, "thread_id": thread, "decision": "reject"})
        check("拒绝后保留文档、文件及Chunk", reject.status_code == 200 and snapshot(document_id) == original,
              {"response": reject.json(), "snapshot": snapshot(document_id)})
        thread = "eval-functional-delete-approve"
        prepare = chat(client, a, thread, f"删除 document_id={document_id} 的文档。")
        prepare.raise_for_status()
        context["pending_approve_thread"] = thread
        persist()
        approve = client.post(f"{BASE}/workspaces/{a}/chat/resume", json={"user_id": USER, "thread_id": thread, "decision": "approve"})
        final = snapshot(document_id)
        check("批准后删除文档、Chunk及文件", approve.status_code == 200 and not final["record_exists"] and final["chunks"] == 0 and not physical.exists(),
              {"response": approve.json(), "snapshot": final, "physical_exists": physical.exists()})
        repeat = client.post(f"{BASE}/workspaces/{a}/chat/resume", json={"user_id": USER, "thread_id": thread, "decision": "approve"})
        check("重复确认不会再次执行删除", repeat.status_code == 409, {"http_status": repeat.status_code, "response": repeat.json()})
        rows = client.get(f"{BASE}/workspaces/{a}/threads/{thread}/messages", params={"user_id": USER}).json()
        check("操作完成后聊天记录已持久化", any(row["role"] == "assistant" for row in rows), {"messages": len(rows)})
    print(f"Functional checks: {sum(check['passed'] for check in checks)}/{len(checks)} passed", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        context["fatal_error"] = {"type": type(error).__name__, "message": str(error)[:1000]}
        persist()
        raise
