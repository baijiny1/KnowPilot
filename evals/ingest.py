"""Import benchmark fixtures using the project's embedding, parser and DB schema."""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

from langchain_core.documents import Document as LCDocument
from backend.app.db.database import SessionLocal, engine
engine.echo = False
from backend.app.models import Document, DocumentChunk, Workspace
from backend.app.services.document_parser import split_documents
from backend.app.services.embedding_service import embedding_model


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def embedding_key(text):
    from backend.app.core.config import EMBEDDING_MODEL_NAME, EMBEDDING_DIMENSION
    return hashlib.sha256((EMBEDDING_MODEL_NAME + str(EMBEDDING_DIMENSION) + text).encode()).hexdigest()


def embeddings_for(texts):
    cache = ROOT / "cache" / "embeddings"
    cache.mkdir(parents=True, exist_ok=True)
    missing = list(dict.fromkeys(text for text in texts if not (cache / (embedding_key(text) + ".json")).exists()))
    for start in range(0, len(missing), 8):
        batch = missing[start:start + 8]
        t = time.perf_counter()
        vectors = embedding_model.embed_documents(batch)
        if len(vectors) != len(batch) or any(len(vector) != 1024 for vector in vectors):
            raise RuntimeError("Embedding length/dimension mismatch")
        for text, vector in zip(batch, vectors):
            write_json(cache / (embedding_key(text) + ".json"), vector)
        print(f"  embedded {start + len(batch)}/{len(missing)} new chunks ({time.perf_counter()-t:.1f}s)", flush=True)
    return [json.loads((cache / (embedding_key(text) + ".json")).read_text(encoding="utf-8")) for text in texts]


def ensure_workspace(name):
    if not name.startswith("EVAL_20261018_"):
        raise ValueError("Only evaluation workspace names are permitted")
    with SessionLocal() as db:
        workspace = db.query(Workspace).filter(Workspace.name == name).first()
        if workspace is None:
            workspace = Workspace(name=name, description="Public benchmark evaluation fixtures; no user data")
            db.add(workspace)
            db.commit()
            db.refresh(workspace)
        return workspace.id


def ingest_documents(workspace_id, articles, preserve_passage):
    output = {}
    for article in articles:
        original_id = article["original_id"]
        file_key = hashlib.sha256(original_id.encode()).hexdigest()[:20]
        filename = re.sub(r'[<>:"/\\|?*]', "_", article["title"])[:160] + "_" + file_key + ".txt"
        path = ROOT / "data" / "fixtures" / str(workspace_id) / filename
        content = article["title"] + "\n" + article["text"]
        with SessionLocal() as db:
            existing = db.query(Document).filter(Document.workspace_id == workspace_id, Document.filename == filename).first()
            if existing is not None:
                if existing.processing_status != "completed":
                    raise RuntimeError("Incomplete fixture exists; inspect before changing it")
                output[original_id] = existing.id
                continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        metadata = {"benchmark": article["benchmark"], "original_id": original_id,
                    "title": article["title"], "fixture_sha256": hashlib.sha256(content.encode()).hexdigest()}
        base = LCDocument(page_content=content, metadata=metadata)
        chunks = [base] if preserve_passage else split_documents([base])
        vectors = embeddings_for([chunk.page_content for chunk in chunks])
        with SessionLocal() as db:
            doc = Document(workspace_id=workspace_id, filename=filename, file_path=str(path),
                           content_type="text/plain", processing_status="completed")
            db.add(doc)
            db.flush()
            for index, (chunk, vector) in enumerate(zip(chunks, vectors)):
                db.add(DocumentChunk(workspace_id=workspace_id, document_id=doc.id, chunk_index=index,
                                     content=chunk.page_content, metadata_json=dict(chunk.metadata), embedding=vector))
            db.commit()
            output[original_id] = doc.id
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("suite", choices=["miracl", "hotpot"])
    args = parser.parse_args()
    manifest_path = ROOT / "results" / (args.suite + "_fixtures.json")
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        manifest = {"suite": args.suite, "workspaces": {}}
    if args.suite == "miracl":
        data = json.loads((ROOT / "data" / "miracl_subset.json").read_text(encoding="utf-8"))
        workspace_id = ensure_workspace("EVAL_20261018_MIRACL")
        manifest["workspace_id"] = workspace_id
        manifest["document_ids"] = manifest.get("document_ids", {})
        write_json(manifest_path, manifest)
        # Grouping checkpoints limits repeat work if the process is interrupted.
        for start in range(0, len(data["corpus"]), 20):
            articles = [{"original_id": row["docid"], "title": row["title"], "text": row["text"], "benchmark": "MIRACL"}
                        for row in data["corpus"][start:start + 20]]
            embeddings_for([article["title"] + "\n" + article["text"] for article in articles])
            manifest["document_ids"].update(ingest_documents(workspace_id, articles, preserve_passage=True))
            write_json(manifest_path, manifest)
            print(f"MIRACL imported {len(manifest['document_ids'])}/{len(data['corpus'])}", flush=True)
    else:
        data = json.loads((ROOT / "data" / "hotpot_subset.json").read_text(encoding="utf-8"))
        for index, sample in enumerate(data["samples"]):
            workspace_id = ensure_workspace("EVAL_20261018_HP_" + sample["id"])
            articles = [{"original_id": title, "title": title, "text": "".join(sentences), "benchmark": "HotpotQA"}
                        for title, sentences in zip(sample["context"]["title"], sample["context"]["sentences"])]
            doc_ids = ingest_documents(workspace_id, articles, preserve_passage=False)
            manifest["workspaces"][sample["id"]] = {"workspace_id": workspace_id, "document_ids": doc_ids}
            write_json(manifest_path, manifest)
            print(f"HotpotQA imported {index+1}/{len(data['samples'])}, workspace {workspace_id}", flush=True)
    print("Fixture import complete", flush=True)


if __name__ == "__main__":
    main()
