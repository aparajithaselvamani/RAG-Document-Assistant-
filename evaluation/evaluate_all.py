"""Unified evaluation suite: one consolidated report covering retrieval
precision/recall, answer faithfulness, and latency.

This combines the machinery already built in the other evaluation scripts
rather than re-implementing it:
  - evaluate_rag.py       dataset loading, source-name normalization, keyword
                          coverage matching (reused directly)
  - evaluate_retrieval.py precision / recall(hit-rate) / noise methodology
  - evaluate_faithfulness.py  the check_faithfulness diagnostic
  - reranking is exercised implicitly: app.retrieve_context() already applies
    the cross-encoder reranker by default (see reranker.ENABLE_RERANKING), so
    every row in this report reflects the full hybrid -> rerank -> expand
    pipeline exactly as the app uses it.

The other scripts stay as deeper, single-purpose tools (e.g.
evaluate_reranking.py's before/after rerank comparison, or
evaluate_faithfulness.py's deterministic checker self-test) -- this script is
the one-command "how is the whole pipeline doing right now" report.

Metrics per question (answerable cases only, computed on the final
hybrid -> rerank -> context-expansion result -- what the LLM actually sees):
  recall              expected source was retrieved (single relevant source
                      per case, so recall and hit-rate coincide here)
  precision           share of retrieved passages from the expected source
  noisy               any other source was also retrieved
  answer_in_context   expected answer keywords present in the retrieved text
  faithfulness        SUPPORTED / PARTIALLY_SUPPORTED / UNSUPPORTED verdict on
                      the actually generated answer vs. the retrieved context
                      (skipped, marked N/A, for unsupported/no-info questions
                      and for any row where generation fell back -- see
                      generation_failed below)
  retrieval_ms        wall time for routing + hybrid search + rerank + expand
  generation_ms       wall time for the Ollama call (only with --with-generation)

Unsupported ("no information") questions are reported separately as a
rejection rate, same as evaluate_retrieval.py.

Retrieval always bypasses the query classifier (calls app.retrieve_context
directly), matching evaluate_retrieval.py/evaluate_reranking.py: the
classifier's own recall problem is a routing concern, tracked separately by
evaluate_rag.py's classification cases, and folding it in here would make
precision/recall swing on an unrelated failure mode.

Usage:
  python evaluation/evaluate_all.py                     retrieval-only metrics (fast, no Ollama needed)
  python evaluation/evaluate_all.py --with-generation    also generate real answers and score faithfulness (needs Ollama running)
  python evaluation/evaluate_all.py --with-generation --details
  python evaluation/evaluate_all.py --with-generation --json results.json
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter, deque
from pathlib import Path
from typing import Any, Dict, List

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import app  # noqa: E402
from evaluation import evaluate_rag as ev  # noqa: E402
from faithfulness import check_faithfulness  # noqa: E402

PROBE_PATH = Path(__file__).with_name("retrieval_probe_questions.json")


def _source(document: Any) -> str:
    return ev.normalize_source_name((document.metadata or {}).get("source"))


def evaluate_case(vector_store: Any, case: Dict[str, Any], with_generation: bool) -> Dict[str, Any]:
    history: deque = deque(maxlen=app.MAX_CONVERSATION_TURNS)
    for prior_question in case.get("history", []):
        app.update_conversation_history(history, prior_question, "")

    retrieval_started = time.perf_counter()
    _, _, _, final_results = app.retrieve_context(vector_store, case["question"], conversation_history=history)
    retrieval_ms = (time.perf_counter() - retrieval_started) * 1000

    sources = [_source(document) for document, _ in final_results]
    context_text = "\n".join(document.page_content for document, _ in final_results)

    row: Dict[str, Any] = {
        "id": case["id"],
        "question": case["question"],
        "retrieval_ms": retrieval_ms,
        "context_chars": len(context_text),
        "retrieved_sources": sources,
    }

    expected = ev.normalize_source_name(case["expected_source"]) if case.get("expected_source") else None
    if expected:
        hit = expected in sources
        row.update(
            answerable=True,
            recall=1.0 if hit else 0.0,
            precision=(sum(source == expected for source in sources) / len(sources)) if sources else 0.0,
            noisy=any(source != expected for source in sources),
            answer_in_context=ev.keyword_coverage(context_text, case.get("expected_answer_keywords", [])),
        )
    else:
        row.update(answerable=False, rejected=not final_results)

    if with_generation:
        answer_context = [document for document, _ in final_results]
        generation_started = time.perf_counter()
        answer = app.generate_answer(case["question"], answer_context, conversation_history=history)
        row["generation_ms"] = (time.perf_counter() - generation_started) * 1000
        row["answer"] = answer

        is_fallback = ev.is_no_information_answer(answer)
        # A context was retrieved but the model still fell back -- most often
        # Ollama is unreachable (generate_answer swallows that exception).
        row["generation_failed"] = bool(final_results) and is_fallback and expected is not None
        if final_results and not is_fallback:
            result = check_faithfulness(answer, [document.page_content for document in answer_context], vector_store.embeddings)
            row["faithfulness"] = result.verdict
        else:
            row["faithfulness"] = "N/A"

    return row


def summarize(rows: List[Dict[str, Any]], with_generation: bool) -> Dict[str, Any]:
    answerable = [row for row in rows if row["answerable"]]
    unsupported = [row for row in rows if not row["answerable"]]

    def mean(values: List[float]) -> float:
        return round(sum(values) / len(values), 3) if values else 0.0

    summary: Dict[str, Any] = {
        "answerable_cases": len(answerable),
        "recall": mean([row["recall"] for row in answerable]),
        "precision": mean([row["precision"] for row in answerable]),
        "noisy_cases": sum(row["noisy"] for row in answerable),
        "answer_in_context": mean([row["answer_in_context"] for row in answerable]),
        "mean_context_chars": round(mean([row["context_chars"] for row in rows])),
        "mean_retrieval_ms": round(mean([row["retrieval_ms"] for row in rows]), 1),
    }
    if unsupported:
        summary["no_info_rejected"] = f"{sum(row['rejected'] for row in unsupported)}/{len(unsupported)}"
    if with_generation:
        summary["mean_generation_ms"] = round(mean([row["generation_ms"] for row in rows]), 1)
        failures = sum(row.get("generation_failed", False) for row in rows)
        if failures:
            summary["generation_failed"] = f"{failures}/{len(rows)} (Ollama may be unreachable)"
        checked = [row["faithfulness"] for row in rows if row.get("faithfulness", "N/A") != "N/A"]
        counts = Counter(checked)
        summary["faithfulness_checked"] = len(checked)
        summary["faithful_rate (SUPPORTED)"] = mean([1.0 if verdict == "SUPPORTED" else 0.0 for verdict in checked]) if checked else "N/A"
        summary["faithfulness_breakdown"] = dict(counts) if checked else {}
    return summary


def _print_rows(rows: List[Dict[str, Any]], with_generation: bool) -> None:
    for row in rows:
        clean = (row["recall"] == 1.0 and not row["noisy"] and row["answer_in_context"]) if row["answerable"] else row["rejected"]
        print(f"\n[{'OK ' if clean else 'CHECK'}] {row['id']}: {row['question']}")
        print(f"    sources: {', '.join(row['retrieved_sources']) or '(nothing retrieved)'}")
        print(f"    retrieval: {row['retrieval_ms']:.1f} ms, context: {row['context_chars']} chars")
        if with_generation:
            flag = "  [generation fell back -- check Ollama]" if row.get("generation_failed") else ""
            print(f"    generation: {row['generation_ms']:.1f} ms, faithfulness: {row['faithfulness']}{flag}")
            print(f"    answer: {row['answer'][:160]}")


def main() -> int:
    with_generation = "--with-generation" in sys.argv
    if not with_generation:
        app.ollama.generate = lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("retrieval-only run: pass --with-generation to call Ollama"))

    vector_store = app.load_vector_store(app.VECTOR_DB_DIR)
    cases = [case for case in ev.load_evaluation_cases() if case["type"] in {"direct", "follow_up", "no_relevant_information"}]
    sets: Dict[str, List[Dict[str, Any]]] = {"evaluation cases": cases}
    if PROBE_PATH.exists():
        sets["probe questions"] = json.loads(PROBE_PATH.read_text(encoding="utf-8"))

    results = {name: [evaluate_case(vector_store, case, with_generation) for case in question_set] for name, question_set in sets.items()}

    print("\n========================================")
    print("UNIFIED EVALUATION REPORT")
    print(f"(retrieval only{' + generation/faithfulness' if with_generation else ''})")
    print("========================================")
    for name, rows in results.items():
        print(f"\n{name}:")
        for key, value in summarize(rows, with_generation).items():
            print(f"  {key:30} {value}")

    if "--details" in sys.argv:
        for name, rows in results.items():
            print(f"\n---------------- {name}: details ----------------")
            _print_rows(rows, with_generation)

    if "--json" in sys.argv:
        output = Path(sys.argv[sys.argv.index("--json") + 1])
        output.write_text(
            json.dumps({name: {"summary": summarize(rows, with_generation), "rows": rows} for name, rows in results.items()}, indent=2),
            encoding="utf-8",
        )
        print(f"\nWrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
