"""Answer-level evaluation: ask the REAL LLM each question and check the final answer.

Uses your API key and free-tier quota (one call per question that retrieves something),
so it is opt-in - unlike eval/run_eval.py (retrieval only, free). It indexes the sample
documents into a throw-away store, never your data/chroma.

Usage:
    python -m eval.run_answer_eval                          # main model (LLM_MODEL)
    python -m eval.run_answer_eval --model gemini-3.5-flash-lite --repeat 2
    python -m eval.run_answer_eval --ids s01,n01
Exit code 1 if any check fails.
"""
import argparse
import logging
import sys
import tempfile
import time
from pathlib import Path

from app.core.config import get_settings
from app.evaluation import build_index, check_answer, load_answer_cases
from app.services.generation import answer_question
from app.services.llm import LLMError, LLMRateLimitError, get_chat_model

DEFAULT_DATASET = Path(__file__).resolve().parent / "answer_questions.json"
RATE_LIMIT_WAIT = 60  # free-tier limits are per minute


def _ask(question, store, model, llm):
    """One answer; a per-minute rate limit is quota, not quality - wait once and retry."""
    try:
        return answer_question(question, store=store, llms=[(model, llm)])
    except LLMRateLimitError:
        print(f"      (rate-limited - waiting {RATE_LIMIT_WAIT} s and retrying once)")
        time.sleep(RATE_LIMIT_WAIT)
        return answer_question(question, store=store, llms=[(model, llm)])


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    parser.add_argument("--model", default=settings.llm_model, help="one model, no fallback")
    parser.add_argument("--repeat", type=int, default=1, help="ask each question N times (LLMs vary)")
    parser.add_argument("--ids", help="only these case ids, e.g. s01,n01")
    parser.add_argument("--pause", type=float, default=4.0, help="seconds between calls (free-tier RPM)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.ERROR)

    from app.services.embeddings import get_embeddings  # local model, free

    documents, cases = load_answer_cases(args.dataset)
    if args.ids:
        cases = [c for c in cases if c.id in args.ids.split(",")]
    llm = get_chat_model(args.model)
    print(f"{len(cases)} cases x {args.repeat} | model: {args.model} (no fallback) | "
          f"chunks {settings.chunk_size}/{settings.chunk_overlap}, k={settings.top_k}, "
          f"min_score={settings.min_score}\n")

    failures = 0
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        store = build_index(documents, get_embeddings(), settings.embedding_model,
                            settings.chunk_size, settings.chunk_overlap, Path(tmp) / "chroma")
        for case in cases:
            for _ in range(args.repeat):
                called_llm = True
                try:
                    result = _ask(case.question, store, args.model, llm)
                    problems, shown = check_answer(case, result), result.answer
                    called_llm = result.model is not None   # None = nothing retrieved, no call
                except LLMError as exc:
                    problems, shown = [f"LLM error: {exc}"], ""
                failures += bool(problems)
                print(f"{'FAIL' if problems else 'PASS'}  {case.id}  {case.question}\n      -> {shown}")
                for p in problems:
                    print(f"      !! {p}")
                if called_llm:
                    time.sleep(args.pause)
        store = None  # release Chroma's files before the temp dir is deleted (Windows)

    total = len(cases) * args.repeat
    print(f"\n{total - failures}/{total} passed")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
