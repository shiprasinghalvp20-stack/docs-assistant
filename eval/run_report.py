"""One report per document: right-chunk hit rate, answer correctness, not-found accuracy.

Indexes the dataset's documents with the CURRENT ingestion pipeline into a throw-away store
(never data/chroma), so running it before and after a pipeline change gives a fair comparison.

    python -m eval.run_report --save eval/results/baseline.json          # retrieval + LLM
    python -m eval.run_report --no-llm                                    # retrieval only (free)
    python -m eval.run_report --compare eval/results/baseline.json eval/results/headers.json

The LLM part uses your API quota: one call per answer case per --repeat.
"""
import argparse
import json
import logging
import tempfile
import time
from datetime import date
from pathlib import Path

from app.core.config import get_settings
from app.evaluation import (
    answer_metrics, build_index, check_answer, chunk_metrics, load_answer_cases, load_dataset,
    run_chunk_questions,
)

EVAL_DIR = Path(__file__).resolve().parent
RETRIEVAL_SET = EVAL_DIR / "retrieval_questions.json"
ANSWER_SET = EVAL_DIR / "answer_questions.json"


def _answers(cases, store, model, repeat, pause):
    from app.services.llm import LLMError, get_chat_model
    from eval.run_answer_eval import _ask

    llm = get_chat_model(model)
    results, details = [], []
    for case in cases:
        for _ in range(repeat):
            try:
                result = _ask(case.question, store, model, llm)
                problems, text, called = check_answer(case, result), result.answer, result.model is not None
            except LLMError as exc:
                problems, text, called = [f"LLM error: {exc}"], "", True
            results.append((case, problems))
            details.append({"id": case.id, "group": case.group, "answer": text, "problems": problems})
            print(f"  {'PASS' if not problems else 'FAIL'}  {case.id}  {case.question}  -> {text[:90]}")
            if called:
                time.sleep(pause)
    return results, details


def run(args) -> dict:
    settings = get_settings()
    from app.services.embeddings import get_embeddings

    documents, questions = load_dataset(RETRIEVAL_SET)
    k, min_score = settings.top_k, settings.min_score
    report = {
        "label": args.label, "date": date.today().isoformat(),
        "settings": {"chunk_size": settings.chunk_size, "chunk_overlap": settings.chunk_overlap,
                     "top_k": k, "min_score": min_score, "embedding_model": settings.embedding_model,
                     "index_version": _index_version(), "llm": None if args.no_llm else args.model,
                     "repeat": args.repeat},
        "retrieval": {}, "answers": {}, "questions": [], "answer_details": [],
    }
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        store = build_index(documents, get_embeddings(), settings.embedding_model,
                            settings.chunk_size, settings.chunk_overlap, Path(tmp) / "chroma")
        runs = run_chunk_questions(questions, store, max_k=max(k, 10))
        for group in sorted({q.group for q in questions}):
            report["retrieval"][group] = chunk_metrics([r for r in runs if r.question.group == group], k, min_score)
        report["questions"] = [
            {"id": r.question.id, "group": r.question.group, "category": r.question.category,
             "question": r.question.question, "rank": r.evidence_rank(k, min_score),
             "evidence_score": r.evidence_score(), "top_score": r.top_score()}
            for r in runs
        ]
        if not args.no_llm:
            _, cases = load_answer_cases(ANSWER_SET)
            print(f"Answer checks with {args.model} (x{args.repeat}):")
            results, report["answer_details"] = _answers(cases, store, args.model, args.repeat, args.pause)
            for group in sorted({c.group for c in cases}):
                report["answers"][group] = answer_metrics([(c, p) for c, p in results if c.group == group])
        store = None  # release Chroma's files before the temp dir is deleted (Windows)
    return report


def _index_version():
    try:
        from app.services.ingestion import INDEX_VERSION
        return INDEX_VERSION
    except ImportError:
        return 1   # before step 12 there was no version: plain chunk text was embedded


def _pct(v):
    return "-" if v is None else f"{v * 100:.0f}%"


def _num(v):
    return "-" if v is None else f"{v:.3f}"


ROWS = [("Right-chunk hit rate", "retrieval", "hit_rate", _pct),
        ("Right-chunk MRR", "retrieval", "mrr", _num),
        ("Off-topic rejected by retrieval", "retrieval", "off_topic_rejected", _pct),
        ("Unanswerable rejected by retrieval", "retrieval", "unanswerable_rejected", _pct),
        ("Weakest right-chunk score", "retrieval", "weakest_evidence", _num),
        ("Strongest off-topic score", "retrieval", "strongest_off_topic", _num),
        ("Answer correctness (LLM)", "answers", "answer_correct", _pct),
        ("Not-found accuracy (LLM)", "answers", "not_found_correct", _pct)]


def print_report(report: dict) -> None:
    print(f"\n{report['label']}  ({report['settings']})")
    groups = sorted(report["retrieval"])
    print(f"{'metric':36}" + "".join(f"{g:>12}" for g in groups))
    for name, section, key, fmt in ROWS:
        print(f"{name:36}" + "".join(f"{fmt(report[section].get(g, {}).get(key)):>12}" for g in groups))


def compare(before: dict, after: dict) -> str:
    """Markdown before/after table, one row per metric and document."""
    lines = [f"| Metric | Document | {before['label']} | {after['label']} |", "|---|---|---|---|"]
    for name, section, key, fmt in ROWS:
        for g in sorted(before["retrieval"]):
            b, a = before[section].get(g, {}).get(key), after[section].get(g, {}).get(key)
            lines.append(f"| {name} | {g} | {fmt(b)} | {fmt(a)} |")
    by_id = {q["id"]: q for q in before["questions"]}
    lines += ["", "| Question | before: rank / right-chunk score | after: rank / right-chunk score |",
              "|---|---|---|"]
    for q in after["questions"]:
        b = by_id.get(q["id"])
        if q["category"] == "answerable" and b:
            lines.append(f"| {q['id']} {q['question']} | {b['rank'] or 'miss'} / {_num(b['evidence_score'])} "
                         f"| {q['rank'] or 'miss'} / {_num(q['evidence_score'])} |")
    return "\n".join(lines)


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--label", default="current")
    parser.add_argument("--save", help="write the report as JSON to this path")
    parser.add_argument("--no-llm", action="store_true", help="retrieval metrics only (free)")
    parser.add_argument("--model", default=settings.llm_fallback_model or settings.llm_model)
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument("--pause", type=float, default=4.0)
    parser.add_argument("--compare", nargs=2, metavar=("BEFORE", "AFTER"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.ERROR)

    if args.compare:
        before, after = (json.loads(Path(p).read_text(encoding="utf-8")) for p in args.compare)
        print(compare(before, after))
        return
    report = run(args)
    print_report(report)
    if args.save:
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        Path(args.save).write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"\nSaved {args.save}")


if __name__ == "__main__":
    main()
