import argparse
import hashlib
import json
import re
from pathlib import Path
from statistics import mean, median
from time import perf_counter

from risk import investigate as graph

STEP_SAMPLE = (35, 37, 39, 41, 43, 45, 47, 49)
K = 5


def freeze_cases(db):
    cases = []
    for step in STEP_SAMPLE:
        anchor = db.execute("""
            SELECT tx FROM transaction_node WHERE step=? AND incoming BETWEEN 1 AND 4 ORDER BY tx LIMIT 1
        """, (step,)).fetchone()[0]
        sources = [row[0] for row in db.execute("""
            SELECT source FROM money_flow JOIN transaction_node ON tx=source
            WHERE target=? AND step<=? ORDER BY source
        """, (anchor, step))]
        cases += [
            {"intent": "incoming", "anchor": anchor, "query": f"Which transactions fund {anchor}?",
             "gold": [anchor, *sources]},
            {"intent": "comparison", "anchor": anchor,
             "query": f"Is there a connection from {sources[0]} to {anchor}?",
             "gold": [anchor, sources[0]]},
        ]
    return cases


def lexical(db, query, cutoff):
    # Each anonymized transaction is keyed by its ID. Query-independent prose is shared.
    identifiers = list(dict.fromkeys(map(int, re.findall(r"\b\d+\b", query))))
    return [key for key in identifiers if graph.transaction(db, key, cutoff)][:K]


def expansion(db, query, root):
    seeds = lexical(db, query, root["step"])
    ranked = [root["tx"], *seeds]
    # Prefer inbound money flow for these prospectively defined tasks.
    ranked.extend(row["tx"] for row in graph.neighbors(db, root["tx"], root["step"], K))
    return list(dict.fromkeys(ranked))[:K]


def resolves(db, sources, cutoff):
    for source in sources:
        parts = source.split(":")
        if parts[0] == "tx":
            if graph.transaction(db, int(parts[1]), cutoff) is None:
                return False
        elif parts[0] == "flow":
            args = tuple(map(int, parts[1:]))
            endpoints_visible = all(graph.transaction(db, tx, cutoff) for tx in args)
            if not endpoints_visible or not db.execute(
                "SELECT 1 FROM money_flow WHERE source=? AND target=?", args
            ).fetchone():
                return False
        else:
            return False
    return bool(sources)


def evaluate(db, cases, llm_cases):
    rows = []
    for index, case in enumerate(cases):
        root = graph.transaction(db, case["anchor"])
        gold = set(case["gold"])
        started = perf_counter()
        lexical_ids = lexical(db, case["query"], root["step"])
        lexical_ms = (perf_counter() - started) * 1000
        started = perf_counter()
        expanded = expansion(db, case["query"], root)
        graph_ms = (perf_counter() - started) * 1000
        row = {
            "intent": case["intent"], "step": root["step"],
            "lexical_recall": len(gold.intersection(lexical_ids)) / len(gold),
            "graph_recall": len(gold.intersection(expanded)) / len(gold),
            "lexical_ms": lexical_ms, "graph_ms": graph_ms,
        }
        if index < llm_cases:
            facts = graph.collect_facts(db, root, case["intent"])
            allowed_sources = {f"tx:{tx}" for tx in gold}
            allowed_sources |= {f"flow:{src}:{root['tx']}" for src in gold - {root["tx"]}}
            answer = graph.infer(case["intent"], facts)
            actual = answer["facts"]
            returned = {source for fact in actual for source in fact["sources"]}
            required_edges = {source for source in allowed_sources if source.startswith("flow:")}
            row["answer"] = {
                "mode": answer["mode"], "elapsed_ms": answer.get("elapsed_ms"),
                "input_tokens": answer.get("input_tokens"), "output_tokens": answer.get("output_tokens"),
                "facts": len(actual), "resolving_facts": sum(
                    resolves(db, fact["sources"], root["step"]) for fact in actual
                ),
                "reference_edge_recall": len(returned & required_edges) / len(required_edges),
            }
        rows.append(row)
        print(f"case {index + 1:02} step={root['step']} lex={row['lexical_recall']:.3f} "
              f"graph={row['graph_recall']:.3f} mode={row.get('answer', {}).get('mode', '—')}",
              flush=True)
    return {
        "k": K, "cases": len(rows),
        "lexical_recall": mean(row["lexical_recall"] for row in rows),
        "graph_recall": mean(row["graph_recall"] for row in rows),
        "lexical_median_ms": median(row["lexical_ms"] for row in rows),
        "graph_median_ms": median(row["graph_ms"] for row in rows),
        "rows": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, default=Path("runs/elliptic"))
    parser.add_argument("--llm-cases", type=int, default=0)
    args = parser.parse_args()
    frozen = args.run / "retrieval_cases.json"
    with graph.connect(args.run / "graph.sqlite") as db:
        if not frozen.exists():
            frozen.write_text(json.dumps(freeze_cases(db), indent=2))
        result = evaluate(db, json.loads(frozen.read_text()), args.llm_cases)
    result["cases_sha256"] = hashlib.sha256(frozen.read_bytes()).hexdigest()
    (args.run / "retrieval_metrics.json").write_text(json.dumps(result, indent=2))
