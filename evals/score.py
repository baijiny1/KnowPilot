"""Aggregate official retrieval/QA scores and publish a plain-language local report."""
from __future__ import annotations

import ast
import csv
import hashlib
import html
import importlib.metadata
import json
import re
import statistics
import string
import subprocess
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

import ir_measures
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def official_answer_scorer():
    source_path = ROOT / "data" / "hotpot_evaluate_v1.py"
    source = ast.parse(source_path.read_text(encoding="utf-8"))
    selected = [node for node in source.body if isinstance(node, ast.FunctionDef) and
                node.name in ("normalize_answer", "f1_score", "exact_match_score")]
    if len(selected) != 3:
        raise RuntimeError("Official scorer structure changed; review before executing")
    namespace = {"re": re, "string": string, "Counter": Counter}
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(source_path), "exec"), namespace)
    return namespace["exact_match_score"], namespace["f1_score"]


def latency(records):
    values = [record["latency_s"] for record in records if record.get("completed")]
    return {"mean_s": statistics.mean(values) if values else None,
            "p50_s": float(np.percentile(values, 50)) if values else None,
            "p95_s": float(np.percentile(values, 95)) if values else None,
            "completed_requests": len(values), "attempted_requests": len(records)}


def read_trace(thread_id):
    matches = list((OUT / "traces").glob("*" + thread_id + ".jsonl"))
    events = [json.loads(line) for path in matches for line in path.read_text(encoding="utf-8").splitlines()]
    ends = [event for event in events if event["event"] == "model_end"]
    usage = []
    model_names = []
    for event in ends:
        for message in event.get("messages", []):
            if message.get("usage_metadata"):
                usage.append(message["usage_metadata"])
            name = message.get("response_metadata", {}).get("model_name")
            if name:
                model_names.append(name)
    graph = next((event["result"] for event in reversed(events) if event["event"] == "graph_end"), {})
    return {"model_calls": sum(event["event"] == "model_start" for event in events),
            "model_completions": len(ends), "usage_records": len(usage),
            "input_tokens": sum(item.get("input_tokens", 0) for item in usage) if usage else None,
            "output_tokens": sum(item.get("output_tokens", 0) for item in usage) if usage else None,
            "actual_model_names": sorted(set(model_names)), "route": graph.get("route"),
            "specialist_answer": graph.get("specialist_answer"),
            "search_calls": sum(event["event"] == "tool_start" and event.get("name") == "search_knowledge_base" for event in events)}


def retrieval_summary():
    subset_path = ROOT / "data" / "miracl_subset.json"
    if not subset_path.exists():
        return {"status": "incomplete"}, []
    subset = load(subset_path)
    qrels = {query["id"]: query["qrels"] for query in subset["queries"]}
    runs, records, details = {}, [], []
    for query in subset["queries"]:
        path = OUT / "miracl" / (query["id"] + ".json")
        if not path.exists():
            continue
        record = load(path)
        records.append(record)
        results = record.get("response", {}).get("results", [])
        ranked = [row["metadata_json"]["original_id"] for row in results]
        if len(set(ranked)) != len(ranked):
            raise RuntimeError("Duplicate original passage IDs in MIRACL result")
        runs[query["id"]] = {docid: float(len(ranked)-rank) for rank, docid in enumerate(ranked)}
        gold = {docid for docid, rel in query["qrels"].items() if rel > 0}
        details.append({"id": query["id"], "question": query["question"], "completed": record["completed"],
                        "hit_at_5": bool(gold.intersection(ranked[:5])),
                        "recall_at_10": len(gold.intersection(ranked[:10]))/len(gold),
                        "latency_s": record["latency_s"], "relevant_ids": sorted(gold), "retrieved_ids": ranked})
    measures = [ir_measures.Success@5, ir_measures.R@10, ir_measures.nDCG@10, ir_measures.RR@10]
    aggregate = ir_measures.calc_aggregate(measures, qrels, runs)
    by_id = {row["id"]: row for row in details}
    for metric in ir_measures.iter_calc(measures, qrels, runs):
        if metric.query_id in by_id and str(metric.measure) == "nDCG@10":
            by_id[metric.query_id]["ndcg_at_10"] = float(metric.value)
    summary = {"status": "complete" if len(records) == 50 else "incomplete", "questions": 50,
               "requests_attempted": len(records), "requests_completed": sum(record["completed"] for record in records),
               "corpus_passages": len(subset["corpus"]), "scores": {str(key): float(value) for key, value in aggregate.items()},
               "latency": latency(records), "selection": subset["selection"],
               "subset_sha256": hashlib.sha256(subset_path.read_bytes()).hexdigest()}
    return summary, details


def qa_summary():
    exact, f1 = official_answer_scorer()
    details = []
    records = [load(path) for path in sorted((OUT / "hotpot").glob("*.json"))]
    cited_count = valid_count = groups_total = groups_supported = 0
    for record in records:
        ok = record.get("completed", False)
        response = record.get("response", {})
        answer = record.get("predicted_answer", "")
        em = float(exact(answer, record["reference_answer"])) if ok else 0.0
        answer_f1 = float(f1(answer, record["reference_answer"])[0]) if ok else 0.0
        sources = response.get("sources", [])
        source_numbers = Counter(source["source_number"] for source in sources)
        citations = [int(number) for number in re.findall(r"\[(\d+)\]", response.get("answer", ""))]
        valid = sum(source_numbers[number] == 1 for number in citations)
        cited_count += len(citations)
        valid_count += valid
        supporting_titles = set(record["supporting_facts"]["title"])
        retrieved_titles = {source["metadata_json"].get("title") for source in sources}
        trace = read_trace(record["thread_id"])
        judge_path = OUT / "ragas" / (record["id"] + ".json")
        judged = load(judge_path) if judge_path.exists() else {}
        support = judged.get("citation_support", {})
        if support.get("status") == "ok":
            groups_total += support["total"]
            groups_supported += support["supported"]
        row = {"id": record["id"], "question": record["question"], "reference_answer": record["reference_answer"],
               "predicted_answer": answer, "completed": ok, "answer_em": em, "answer_f1": answer_f1,
               "answer_format_ok": record.get("answer_format_ok", False), "citations": len(citations), "valid_citations": valid,
               "support_article_recall": len(supporting_titles.intersection(retrieved_titles))/len(supporting_titles),
               "latency_s": record["latency_s"], "trace": trace, "ragas": judged.get("metrics", {}),
               "citation_support": support.get("value"), "citation_support_status": support.get("status"),
               "result_file": str((OUT / "hotpot" / (record["id"] + ".json")).relative_to(ROOT.parent))}
        details.append(row)
    ragas = {}
    for name in ("faithfulness", "answer_relevancy", "answer_accuracy"):
        valid = [row["ragas"][name]["value"] for row in details if row["ragas"].get(name, {}).get("status") == "ok"]
        errors = [row["id"] for row in details if row["ragas"].get(name, {}).get("status") in ("error", "undefined")]
        ragas[name] = {"mean": statistics.mean(valid) if valid else None, "scored": len(valid), "errors_or_undefined": errors}
    model_calls = [row["trace"]["model_calls"] for row in details]
    usage_present = [row for row in details if row["trace"]["input_tokens"] is not None]
    api_files = list((OUT / "judge-api").glob("*.json"))
    judge_usage = [load(path).get("response", {}).get("usage", {}) for path in api_files]
    summary = {"questions": 50, "requests_attempted": len(records), "requests_completed": sum(record["completed"] for record in records),
               "answer_em": sum(row["answer_em"] for row in details)/50,
               "answer_f1": sum(row["answer_f1"] for row in details)/50,
               "exact_matches": sum(row["answer_em"] for row in details),
               "short_answer_format_valid": sum(row["answer_format_ok"] for row in details),
               "citation_occurrences": cited_count, "valid_citation_occurrences": valid_count,
               "citation_id_validity": valid_count/cited_count if cited_count else None,
               "answers_with_citations": sum(row["citations"] > 0 for row in details),
               "citation_support": {"supported_groups": groups_supported, "evaluated_groups": groups_total,
                                    "rate": groups_supported/groups_total if groups_total else None},
               "support_article_recall_mean": statistics.mean(row["support_article_recall"] for row in details) if details else None,
               "latency": latency(records), "ragas": ragas,
               "logical_model_calls_total": sum(model_calls), "logical_model_calls_mean": statistics.mean(model_calls) if model_calls else None,
               "search_calls_total": sum(row["trace"]["search_calls"] for row in details),
               "routes": dict(Counter(row["trace"]["route"] for row in details)),
               "input_tokens": sum(row["trace"]["input_tokens"] for row in usage_present),
               "output_tokens": sum(row["trace"]["output_tokens"] for row in usage_present),
               "usage_covered_questions": len(usage_present),
               "actual_model_names": sorted({name for row in details for name in row["trace"]["actual_model_names"]}),
               "judge_http_requests": len(api_files), "judge_input_tokens": sum(usage.get("prompt_tokens", 0) for usage in judge_usage),
               "judge_output_tokens": sum(usage.get("completion_tokens", 0) for usage in judge_usage)}
    return summary, details


def pct(value):
    return "未测得" if value is None else f"{value*100:.2f}%"


def number(value, suffix="", precision=2):
    return "未测得" if value is None else f"{value:.{precision}f}{suffix}"


def main():
    retrieval, retrieval_rows = retrieval_summary()
    qa, qa_rows = qa_summary()
    functional = load(OUT / "functional.json") if (OUT / "functional.json").exists() else {"checks": []}
    tests = (OUT / "existing-tests.txt").read_text(encoding="utf-16") if (OUT / "existing-tests.txt").read_bytes().startswith(b"\xff\xfe") else (OUT / "existing-tests.txt").read_text(encoding="utf-8-sig")
    tests_ok = "Ran 9 tests" in tests and "\nOK" in tests
    versions = {}
    for name in ("ragas", "ir_measures", "langchain-community", "langchain-openai", "instructor", "openai"):
        versions[name] = importlib.metadata.version(name)
    summary = {"generated_at": datetime.now(timezone(timedelta(hours=8))).isoformat(),
               "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT.parent, text=True).strip(),
               "retrieval": retrieval, "qa": qa, "functional": functional, "existing_tests": {"passed": tests_ok, "count": 9},
               "scoring_versions": versions, "langsmith": load(OUT / "langsmith-connection.json") if (OUT / "langsmith-connection.json").exists() else {},
               "execution_conditions": {"retrieval_workers": 1, "qa_workers": "first 3 requests serial; remaining requests max 3 concurrent", "judge_workers": 3},
               "limitations": ["适配公开子集，不能与官方全量榜单直接比较", "HotpotQA为英文，使用固定知识库提问包装及短答案输出格式",
                   "MIRACL保持原始段落；HotpotQA使用项目原有1000字符切块和200字符重叠",
                   "问答证据覆盖是文章级指标，不是HotpotQA官方句子级Supporting Facts F1",
                   "文章被检索到不代表所需句子已经找到；严格匹配失败也不一定代表语义错误，需结合F1和逐题记录判断",
                   "Ragas与引用支持评分使用同一配置模型作为裁判，存在模型判断误差和同模型偏差",
                   "每题运行一次；问答前3题串行，其余最多并发3；中文检索串行。未测首字延迟或生产负载性能",
                   "公开数据通过专用导入器入库；上传与Celery另由真实流程检查覆盖",
                   "本次不评测外部MCP工具；未读取账单，因此不报告实付金额"]}
    for filename, key in [("langsmith-published.json", "publication"), ("langsmith-readback.json", "readback"),
                          ("langsmith-live-verification.json", "live_verification")]:
        if (OUT / filename).exists():
            summary["langsmith"][key] = load(OUT / filename)
    save(OUT / "summary.json", summary)
    save(OUT / "miracl-details.json", retrieval_rows)
    save(OUT / "hotpot-details.json", qa_rows)
    with (OUT / "hotpot-details.csv").open("w", encoding="utf-8-sig", newline="") as output:
        columns = ["id", "question", "reference_answer", "predicted_answer", "answer_em", "answer_f1", "latency_s", "citations", "valid_citations"]
        writer = csv.DictWriter(output, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(qa_rows)
    rs = retrieval.get("scores", {})
    metric_rows = [
        ("中文检索：前五条命中率", pct(rs.get("Success@5")), "前五条中至少找到一条已标注相关资料"),
        ("中文检索：前十条证据覆盖率", pct(rs.get("R@10")), "已标注相关段落有多少进入前十条"),
        ("中文检索：排序得分", number(rs.get("nDCG@10"), precision=3), "nDCG@10，越接近1越好"),
        ("中文检索平均耗时", number(retrieval.get("latency", {}).get("mean_s"), " 秒"), "含问题Embedding与数据库搜索"),
        ("中文检索P95耗时", number(retrieval.get("latency", {}).get("p95_s"), " 秒"), "95%的已完成搜索在此时间内返回"),
        ("问答：严格匹配率", pct(qa["answer_em"]), f"官方答案评分算法，{int(qa['exact_matches'])}/50题"),
        ("问答：答案F1", pct(qa["answer_f1"]), "官方答案内容重合评分，允许部分得分"),
        ("问答：检索证据文章覆盖率", pct(qa["support_article_recall_mean"]), "文章级覆盖；不是官方句子级证据F1"),
        ("Ragas：证据忠实度", number(qa["ragas"]["faithfulness"]["mean"], precision=3), f"评分成功 {qa['ragas']['faithfulness']['scored']}/50题；高分不代表答案正确"),
        ("Ragas：回答相关性", number(qa["ragas"]["answer_relevancy"]["mean"], precision=3), f"评分成功 {qa['ragas']['answer_relevancy']['scored']}/50题"),
        ("Ragas：语义答案得分", number(qa["ragas"]["answer_accuracy"]["mean"], precision=3), f"模型判断；评分成功 {qa['ragas']['answer_accuracy']['scored']}/50题"),
        ("引用编号有效率", pct(qa["citation_id_validity"]), f"{qa['valid_citation_occurrences']}/{qa['citation_occurrences']}次引用对应唯一实际来源"),
        ("有引用的回答", f"{qa['answers_with_citations']}/50", "没有引用的回答单独计数，不算引用通过"),
        ("引用段落支持率（模型判断）", pct(qa["citation_support"]["rate"]), f"{qa['citation_support']['supported_groups']}/{qa['citation_support']['evaluated_groups']}组引用文字被对应来源完整支持"),
        ("中文检索请求完成", f"{retrieval.get('requests_completed',0)}/50", "接口错误和超时不隐藏"),
        ("问答请求完成", f"{qa['requests_completed']}/50", "正常返回不代表答对"),
        ("问答平均耗时", number(qa["latency"]["mean_s"], " 秒"), "含创建独立会话和完整聊天请求"),
        ("问答P95耗时", number(qa["latency"]["p95_s"], " 秒"), "95%的已完成请求在此时间内返回"),
        ("每题平均模型调用", number(qa["logical_model_calls_mean"]), f"共{qa['logical_model_calls_total']}次逻辑调用；评分调用另计"),
        ("问答输入 / 输出Token", f"{qa['input_tokens']:,} / {qa['output_tokens']:,}", f"覆盖{qa['usage_covered_questions']}/50题；不含裁判用量"),
        ("项目原有测试", "9/9 通过" if tests_ok else "存在失败或未完成", "记忆服务及删除目标解析"),
        ("真实流程检查", f"{sum(item['passed'] for item in functional['checks'])}/{len(functional['checks'])} 通过", "上传、记忆范围、SSE、人工删除确认等固定检查"),
    ]
    md = ["# KnowPilot 评测实测报告", "", f"生成时间：{summary['generated_at']}。代码版本：`{summary['git_head'][:12]}`。", "",
          "本报告评测现有项目，没有修改业务模型、提示词或检索策略。公开子集结果不能直接对比官方全量榜单。", "",
          "| 指标 | 实测结果 | 怎么理解 |", "|---|---|---|"]
    md += [f"| {name} | {value} | {description} |" for name, value, description in metric_rows]
    md += ["", "## 失败与限制", ""] + ["- " + item for item in summary["limitations"]]
    md += ["", f"评分裁判另有 {qa['judge_http_requests']} 次HTTP请求，输入 {qa['judge_input_tokens']:,} Token、输出 {qa['judge_output_tokens']:,} Token；未计入上表的问答调用次数。"]
    if (OUT / "langsmith-published.json").exists():
        md += ["", "LangSmith：公开问答执行记录及评分已导入，并保留原始时间；导入记录的子调用层级经过简化。",
               "[查看LangSmith中的一次实际评测记录](" + load(OUT / "langsmith-published.json")["sample_run_url"] + ")。"]
    if (OUT / "manual-audit.json").exists():
        audit = load(OUT / "manual-audit.json")
        md += ["", "## 三个失败案例的人工抽查", "", audit["method"], ""]
        for case in audit["cases"]:
            md += ["- **"+case["failure_stage"]+"**："+case["finding"]]
    md += ["", "## 未严格匹配参考答案的题目", "", "| 问题 | 参考答案 | 实际短答案 | F1 |", "|---|---|---|---|"]
    for row in qa_rows:
        if row["answer_em"] < 1:
            cells = [row["question"], row["reference_answer"], row["predicted_answer"], pct(row["answer_f1"])]
            md.append("| " + " | ".join(str(value).replace("|", "\\|").replace("\n", " ") for value in cells) + " |")
    md += ["", "## 文件", "", "- `summary.json`：所有汇总指标与版本。", "- `hotpot-details.csv`：逐题答案成绩。",
           "- `hotpot/`、`miracl/`：接口原始返回。", "- `ragas/`、`judge-api/`：评分结果与裁判实际返回。",
           "- `traces/`：本地模型、工具和执行过程。", "- `functional.json`：真实流程逐项结果。", "",
           "数据来源：[MIRACL](https://github.com/project-miracl/miracl)、[HotpotQA](https://hotpotqa.github.io/)。"]
    (OUT / "report.md").write_text("\n".join(md), encoding="utf-8")
    tr = "".join(f"<tr><td>{html.escape(name)}</td><td><strong>{html.escape(value)}</strong></td><td>{html.escape(desc)}</td></tr>" for name, value, desc in metric_rows)
    cases = "".join(f"<tr><td>{html.escape(row['question'])}</td><td>{html.escape(row['reference_answer'])}</td><td>{html.escape(row['predicted_answer'])}</td><td>{pct(row['answer_f1'])}</td><td><a href='hotpot/{row['id']}.json'>原始结果</a></td></tr>" for row in qa_rows)
    limits = "".join("<li>"+html.escape(item)+"</li>" for item in summary["limitations"])
    extra = ""
    if (OUT / "langsmith-published.json").exists():
        url = html.escape(load(OUT / "langsmith-published.json")["sample_run_url"], quote=True)
        publication = load(OUT / "langsmith-published.json")
        extra += f'<p><a href="{url}">在LangSmith查看一次实际评测记录与评分</a>。已导入{publication["published_cases"]}道公开评测记录，保留原始时间；问答子调用层级经过简化。</p>'
    if (OUT / "manual-audit.json").exists():
        audit = load(OUT / "manual-audit.json")
        extra += "<h2>三个失败案例的人工抽查</h2><p>" + html.escape(audit["method"]) + "</p><ul>"
        extra += "".join("<li><strong>"+html.escape(case["failure_stage"])+"</strong>："+html.escape(case["finding"])+"</li>" for case in audit["cases"]) + "</ul>"
    page = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>KnowPilot 评测报告</title>
<style>body{{font:16px/1.65 system-ui,'Microsoft YaHei',sans-serif;background:#f5f7fa;color:#18212f;margin:0;padding:32px}}main{{max-width:1250px;margin:auto}}table{{border-collapse:collapse;width:100%;background:white;margin:20px 0}}th,td{{padding:12px;text-align:left;border-bottom:1px solid #dfe5ed;vertical-align:top}}th{{background:#eaf0f8}}strong{{color:#124c82}}h1{{font-size:30px}}a{{color:#1260a0}}.note{{padding:16px;background:#e8f0fa;border-radius:8px}}details{{margin:20px 0}}</style>
<main><h1>KnowPilot 评测实测报告</h1><p>{html.escape(summary['generated_at'])} · 代码 {summary['git_head'][:12]}</p>
<p class="note">实测现有项目。公开适配子集：50道中文检索题、50道英文多证据问答题。正常返回、答案正确、有证据支持是不同的结果。</p>
<table><tr><th>指标</th><th>实测结果</th><th>怎么理解</th></tr>{tr}</table>
<details open><summary>评测范围和限制</summary><ul>{limits}</ul></details>
{extra}
<h2>全部问答结果</h2><table><tr><th>问题</th><th>参考答案</th><th>实际短答案</th><th>F1</th><th>证据</th></tr>{cases}</table>
<p><a href="summary.json">完整指标JSON</a> · <a href="hotpot-details.csv">逐题CSV</a> · <a href="functional.json">真实流程检查</a></p></main></html>"""
    (OUT / "report.html").write_text(page, encoding="utf-8")
    print(json.dumps({"retrieval": retrieval, "qa": qa}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
