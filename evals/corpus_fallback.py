"""Download official MIRACL corpus shards locally if its online filter is unavailable."""
from __future__ import annotations
import argparse
import concurrent.futures
import gzip
import hashlib
import json
import random
import time
from pathlib import Path
import httpx
from prepare import DATA, SEED, dump


def download_shard(entry):
    path = DATA / "miracl-corpus-raw" / Path(entry["path"]).name
    path.parent.mkdir(parents=True, exist_ok=True)
    expected = entry["size"]
    if path.exists() and path.stat().st_size == expected:
        return path
    partial = path.with_suffix(path.suffix + ".part")
    url = "https://huggingface.co/datasets/miracl/miracl-corpus/resolve/main/" + entry["path"]
    failures = 0
    for attempt in range(128):
        offset = partial.stat().st_size if partial.exists() else 0
        if offset == expected:
            digest = hashlib.sha256(partial.read_bytes()).hexdigest()
            expected_hash = entry.get("lfs", {}).get("oid")
            if not expected_hash or digest != expected_hash:
                raise RuntimeError("Official LFS SHA256 mismatch or missing checksum")
            partial.replace(path)
            dump(path.with_name(path.name + ".source.json"), {"url": url, "bytes": expected, "sha256": digest,
                 "official_lfs_sha256": expected_hash, "downloaded_unix": time.time()})
            print(f"Downloaded {path.name}: {expected/1e6:.1f} MB, SHA256 checked", flush=True)
            return path
        try:
            with httpx.Client(timeout=120, follow_redirects=True) as client:
                # Small bounded requests avoid proxy connections stalling during large downloads.
                end = min(expected - 1, offset + 4 * 1024 * 1024 - 1)
                with client.stream("GET", url, headers={"Range": f"bytes={offset}-{end}"}) as response:
                    response.raise_for_status()
                    if offset and response.status_code != 206:
                        raise RuntimeError("Server did not honor resume range")
                    if response.status_code == 206 and not response.headers.get("content-range", "").startswith(f"bytes {offset}-"):
                        raise RuntimeError("Unexpected content range")
                    with partial.open("ab" if offset else "wb") as output:
                        for chunk in response.iter_bytes(1024 * 1024):
                            output.write(chunk)
            if partial.stat().st_size == expected:
                digest = hashlib.sha256(partial.read_bytes()).hexdigest()
                expected_hash = entry.get("lfs", {}).get("oid")
                if expected_hash and digest != expected_hash:
                    raise RuntimeError("Official LFS SHA256 mismatch")
                partial.replace(path)
                dump(path.with_name(path.name + ".source.json"), {"url": url, "bytes": expected, "sha256": digest,
                     "official_lfs_sha256": expected_hash, "downloaded_unix": time.time()})
                print(f"Downloaded {path.name}: {expected/1e6:.1f} MB, SHA256 checked", flush=True)
                return path
        except Exception as error:
            failures += 1
            print(f"Retry {path.name}: {type(error).__name__}", flush=True)
            if failures >= 12:
                raise
            time.sleep(2)
    raise RuntimeError("Incomplete shard download")


def build_subset(files):
    topics = dict(line.split("\t", 1) for line in (DATA / "topics.tsv").read_text(encoding="utf-8").splitlines())
    qrels = {}
    for line in (DATA / "qrels.tsv").read_text(encoding="utf-8").splitlines():
        qid, _, docid, rel = line.split()
        qrels.setdefault(qid, {})[docid] = int(rel)
    qids = sorted(random.Random(SEED).sample(sorted(topics), 50))
    wanted = {docid for qid in qids for docid in qrels[qid]}
    background_indices = random.Random(SEED + 1).sample(range(4934368), 2000)
    background_set = set(background_indices)
    background, judged = {}, {}
    index = 0
    for file in sorted(files, key=lambda path: int(path.name.split("-")[1].split(".")[0])):
        with gzip.open(file, "rt", encoding="utf-8") as source:
            for line in source:
                row = json.loads(line)
                if row["docid"] in wanted:
                    judged[row["docid"]] = row
                if index in background_set:
                    background[index] = row
                index += 1
        print(f"Scanned {file.name}: {len(judged)}/{len(wanted)} judged passages found", flush=True)
    if wanted != judged.keys() or index != 4934368:
        raise RuntimeError(f"Incomplete corpus: {index} rows, {len(wanted-judged.keys())} judgments missing")
    corpus = dict(judged)
    for index in background_indices:
        if len(corpus) < 2000:
            row = background[index]
            corpus.setdefault(row["docid"], row)
    dump(DATA / "miracl_subset.json", {
        "seed": SEED, "split": "dev", "language": "zh", "setting": "reduced-corpus adapted subset",
        "queries": [{"id": qid, "question": topics[qid], "qrels": qrels[qid]} for qid in qids],
        "corpus": sorted(corpus.values(), key=lambda row: row["docid"]),
        "selection": "50 seeded dev queries; all their positive AND negative judgments; seeded uniform corpus rows to 2000 passages",
        "corpus_rows_verified": 4934368, "source": "official gzip corpus shards, checked against official LFS SHA256",
    })
    print("MIRACL subset ready: 50 questions, 2000 passages", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--download-only", action="store_true")
    args = parser.parse_args()
    entries = json.loads((DATA / "zh_corpus_files.json").read_text(encoding="utf-8"))
    entries = [entry for entry in entries if entry["path"].endswith(".jsonl.gz")]
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        files = list(pool.map(download_shard, entries))
    if not args.download_only:
        build_subset(files)
