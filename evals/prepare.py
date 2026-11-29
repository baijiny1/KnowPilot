"""Download public, frozen evaluation subsets. No remote dataset code is executed."""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import random
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
SEED = 20261018


def dump(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def download(name, url, params=None):
    path = DATA / name
    if path.exists():
        return path.read_bytes()
    for attempt in range(4):
        try:
            with httpx.Client(timeout=120, follow_redirects=True) as client:
                response = client.get(url, params=params)
                if response.status_code >= 400:
                    path.with_name(path.name + ".error.json").write_bytes(response.content)
                    if response.status_code < 500 and response.status_code != 429:
                        response.raise_for_status()
                response.raise_for_status()
            path.write_bytes(response.content)
            dump(path.with_name(path.name + ".source.json"), {
                "url": str(response.url), "sha256": hashlib.sha256(response.content).hexdigest(),
                "downloaded_unix": time.time(), "bytes": len(response.content),
            })
            return response.content
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def fetch_json(name, url, params=None):
    return json.loads(download(name, url, params))


def prepare_hotpot():
    indices = sorted(random.Random(SEED + 2).sample(range(7405), 50))

    def fetch_hotpot(index):
        result = fetch_json(f"hotpot_{index:04}.json", "https://datasets-server.huggingface.co/rows", {
            "dataset": "hotpotqa/hotpot_qa", "config": "distractor", "split": "validation",
            "offset": index, "length": 1,
        })
        return {"row_index": index, **result["rows"][0]["row"]}

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(fetch_hotpot, indices))
    dump(DATA / "hotpot_subset.json", {
        "seed": SEED + 2, "split": "validation", "setting": "distractor, original candidate articles per question",
        "samples": rows,
    })
    fetch_json("hotpotqa_hotpot_qa_revision.json", "https://huggingface.co/api/datasets/hotpotqa/hotpot_qa")
    print("HotpotQA ready: 50 questions", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=["all", "miracl", "hotpot"], default="all")
    args = parser.parse_args()
    DATA.mkdir(parents=True, exist_ok=True)
    if args.suite == "hotpot":
        prepare_hotpot()
        return
    base = "https://huggingface.co/datasets/miracl/miracl/resolve/main/miracl-v1.0-zh/"
    topics_bytes = download("topics.tsv", base + "topics/topics.miracl-v1.0-zh-dev.tsv")
    qrels_bytes = download("qrels.tsv", base + "qrels/qrels.miracl-v1.0-zh-dev.tsv")
    topics = dict(line.split("\t", 1) for line in topics_bytes.decode().splitlines())
    qrels = {}
    for line in qrels_bytes.decode().splitlines():
        qid, _, docid, rel = line.split()
        qrels.setdefault(qid, {})[docid] = int(rel)
    qids = sorted(random.Random(SEED).sample(sorted(topics), 50))
    selected_ids = sorted({docid for qid in qids for docid in qrels[qid]})
    print(f"MIRACL: 50 queries, fetching {len(selected_ids)} judged passages", flush=True)

    def fetch_selected(batch_start):
        ids = selected_ids[batch_start:batch_start + 30]
        where = " OR ".join('"docid" = ' + "'" + docid + "'" for docid in ids)
        result = fetch_json(f"miracl_judged_{batch_start:04}.json", "https://datasets-server.huggingface.co/filter", {
            "dataset": "miracl/miracl-corpus", "config": "zh", "split": "train",
            "where": where, "length": 100,
        })
        return [entry["row"] for entry in result["rows"]]

    corpus = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        for rows in pool.map(fetch_selected, range(0, len(selected_ids), 30)):
            corpus.update({row["docid"]: row for row in rows})
    missing = set(selected_ids) - corpus.keys()
    if missing:
        raise RuntimeError(f"Missing {len(missing)} judged passages: {sorted(missing)[:5]}")
    print(f"MIRACL judged passages complete: {len(corpus)}", flush=True)
    offsets = random.Random(SEED + 1).sample(range(0, 4934368 - 100, 100), 25)

    def fetch_background(offset):
        result = fetch_json(f"miracl_background_{offset:07}.json", "https://datasets-server.huggingface.co/rows", {
            "dataset": "miracl/miracl-corpus", "config": "zh", "split": "train",
            "offset": offset, "length": 100,
        })
        return [entry["row"] for entry in result["rows"]]

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for rows in pool.map(fetch_background, offsets):
            for row in rows:
                if len(corpus) < 2000:
                    corpus.setdefault(row["docid"], row)
    dump(DATA / "miracl_subset.json", {
        "seed": SEED, "split": "dev", "language": "zh", "setting": "reduced-corpus adapted subset",
        "queries": [{"id": qid, "question": topics[qid], "qrels": qrels[qid]} for qid in qids],
        "corpus": sorted(corpus.values(), key=lambda row: row["docid"]),
        "selection": "50 seeded dev queries; all their positive AND negative judgments, plus seeded corpus pages to 2000 passages",
    })
    print(f"MIRACL ready: {len(corpus)} passages", flush=True)

    for dataset in ("miracl/miracl", "miracl/miracl-corpus"):
        fetch_json(dataset.replace("/", "_") + "_revision.json", "https://huggingface.co/api/datasets/" + dataset)
    if args.suite == "all":
        prepare_hotpot()


if __name__ == "__main__":
    main()
