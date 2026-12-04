from pathlib import Path

import pytest

from app.evaluation import (
    AnswerCase, ChunkRun, EvalQuestion, QuestionRun, answer_metrics, check_answer, chunk_metrics,
    evaluate_chunk_configs, format_table, hit_rate, load_answer_cases, load_dataset, mrr, rejection_rate,
    score, score_gap,
)
from app.services.generation import NOT_FOUND_MESSAGE, Answer, Citation
from app.services.pdf_loader import load_pdf
from tests.fakes import BagOfWordsEmbeddings

DATASET = Path(__file__).resolve().parent.parent / "eval" / "retrieval_questions.json"
ANSWER_DATASET = DATASET.with_name("answer_questions.json")


def q(id, category="answerable", page=None):
    expected = frozenset({("hb.pdf", page)}) if page else frozenset()
    return EvalQuestion(id, f"question {id}", category, expected)


def run(question, *pages_scores):
    return QuestionRun(question, [("hb.pdf", p, s) for p, s in pages_scores])


# The worked example from the explanation: correct page at rank 1, 2, 3, and missed.
EXAMPLE = [
    run(q("q1", page=1), (1, 0.6), (4, 0.3), (2, 0.1)),
    run(q("q2", page=2), (4, 0.5), (2, 0.4), (1, 0.2)),
    run(q("q3", page=4), (1, 0.5), (2, 0.4), (4, 0.3)),
    run(q("q4", page=4), (1, 0.5), (2, 0.4)),
]


# ---------- metrics ----------

def test_hit_rate_worked_example():
    assert hit_rate(EXAMPLE, k=1) == 0.25
    assert hit_rate(EXAMPLE, k=3) == 0.75


def test_mrr_worked_example():
    assert mrr(EXAMPLE, k=3) == pytest.approx((1 + 1 / 2 + 1 / 3 + 0) / 4)


def test_k_cuts_off_lower_ranks():
    assert mrr(EXAMPLE, k=2) == pytest.approx((1 + 1 / 2) / 4)


def test_threshold_turns_low_scoring_hit_into_miss():
    # q3's correct page is at rank 3 with score 0.3; a 0.35 threshold drops it.
    assert hit_rate(EXAMPLE, k=3, min_score=0.35) == 0.5


def test_only_answerable_questions_count_for_hit_rate():
    runs = EXAMPLE[:1] + [run(q("o1", "off_topic"), (1, 0.9))]
    assert hit_rate(runs, k=1) == 1.0


def test_rejection_rate():
    runs = [run(q("o1", "off_topic"), (1, 0.10)), run(q("o2", "off_topic"), (2, 0.30)),
            run(q("u1", "unanswerable"), (1, 0.40))]
    assert rejection_rate(runs, "off_topic", min_score=0.25) == 0.5
    assert rejection_rate(runs, "unanswerable", min_score=0.25) == 0.0
    assert rejection_rate(runs, "off_topic", min_score=0.5) == 1.0


def test_score_gap_and_margin():
    runs = [run(q("a1", page=1), (1, 0.40)), run(q("a2", page=2), (1, 0.5), (2, 0.30)),
            run(q("o1", "off_topic"), (1, 0.10))]
    assert score_gap(runs) == (0.30, 0.10)       # weakest correct, strongest off-topic
    s = score(runs, k=2, min_score=0.20)
    assert s["margin"] == pytest.approx(0.10)    # 0.20 sits 0.10 from both sides
    assert s["balanced"] == 1.0
    assert score(runs, k=2, min_score=0.35)["margin"] < 0   # threshold already loses a2


def test_format_table():
    table = format_table([{"name": "x", "hit@1": 0.5, "mrr": 0.25, "margin": -0.03}],
                         ["name", "hit@1", "mrr", "margin"])
    header, sep, row = table.splitlines()
    assert header.split() == ["name", "hit@1", "mrr", "margin"]
    assert row.split() == ["x", "50%", "0.250", "-0.030"]


# ---------- the dataset itself (bad labels would silently corrupt every score) ----------

def test_dataset_is_well_formed():
    documents, questions = load_dataset(DATASET)
    assert all(d.exists() for d in documents)
    assert len({x.id for x in questions}) == len(questions)          # unique ids
    assert len({x.question for x in questions}) == len(questions)    # no duplicate questions
    for x in questions:
        assert x.category in ("answerable", "off_topic", "unanswerable")
        assert bool(x.expected) == (x.category == "answerable")


def test_every_expected_page_exists_and_has_text():
    documents, questions = load_dataset(DATASET)
    real_pages = {(d.metadata["source"], d.metadata["page"]) for doc in documents for d in load_pdf(doc)}
    for x in questions:
        assert x.expected <= real_pages, f"{x.id} points at a page with no text: {x.expected}"


def test_dataset_covers_every_page_and_category():
    documents, questions = load_dataset(DATASET)
    real_pages = {(d.metadata["source"], d.metadata["page"]) for doc in documents for d in load_pdf(doc)}
    labelled = set().union(*(x.expected for x in questions))
    assert labelled == real_pages
    assert sum(x.category == "off_topic" for x in questions) >= 5
    assert sum(x.category == "unanswerable" for x in questions) >= 3


def test_synonym_and_off_topic_questions_are_in_the_retrieval_set():
    _, questions = load_dataset(DATASET)
    by_question = {x.question: x for x in questions}
    holidays = by_question["How many holidays do I get?"]
    assert (holidays.category, holidays.expected) == ("answerable", {("company_handbook.pdf", 1)})
    assert by_question["Who won the cricket world cup?"].category == "off_topic"


# ---------- answer-level checks (eval/run_answer_eval.py) ----------

HOLIDAYS = AnswerCase("s01", "How many holidays do I get?", True,
                      frozenset({("company_handbook.pdf", 1)}), ("24",))
CRICKET = AnswerCase("n01", "Who won the cricket world cup?", False, frozenset())


def answer(text, *cites, found=True):
    return Answer("q", text, found, [Citation(src, page) for src, page in cites])


def test_answer_with_fact_and_expected_page_passes():
    good = answer("You get 24 days of paid annual leave [company_handbook.pdf, p.1].", ("company_handbook.pdf", 1))
    assert check_answer(HOLIDAYS, good) == []


def test_not_found_for_an_answerable_synonym_question_fails():
    """The bug this check exists for: right excerpts retrieved, model still says 'not found'."""
    assert check_answer(HOLIDAYS, answer(NOT_FOUND_MESSAGE, found=False)) == [
        "said 'not found' although the documents answer it"]


def test_wrong_page_or_missing_fact_fails():
    wrong = answer("Remote work is 3 days a week [company_handbook.pdf, p.2].", ("company_handbook.pdf", 2))
    problems = check_answer(HOLIDAYS, wrong)
    assert any("expected one of" in p for p in problems)
    assert "missing '24'" in problems


def test_off_topic_must_be_not_found():
    assert check_answer(CRICKET, answer(NOT_FOUND_MESSAGE, found=False)) == []
    stretched = answer("India won [company_handbook.pdf, p.1].", ("company_handbook.pdf", 1))
    assert check_answer(CRICKET, stretched)[0].startswith("should be 'not found'")


def test_answer_dataset_has_both_questions_and_is_well_formed():
    documents, cases = load_answer_cases(ANSWER_DATASET)
    assert all(d.exists() for d in documents)
    assert len({c.id for c in cases}) == len(cases)
    by_question = {c.question: c for c in cases}
    assert by_question["How many holidays do I get?"].expect_found is True
    assert by_question["How many holidays do I get?"].pages == {("company_handbook.pdf", 1)}
    assert by_question["Who won the cricket world cup?"].expect_found is False
    for c in cases:  # answerable cases name a page; "not found" cases must not
        assert bool(c.pages) == c.expect_found
    assert sum(not c.expect_found for c in cases) >= 2   # guards against over-stretched synonyms


# ---------- end to end with a fake model ----------

def test_evaluate_chunk_configs_runs_every_question_per_setting():
    documents, questions = load_dataset(DATASET)
    results = evaluate_chunk_configs(documents, questions, BagOfWordsEmbeddings(), "bow-model",
                                     chunk_configs=[(200, 40), (800, 120)], max_k=2)
    assert [(r.chunk_size, r.num_chunks) for r in results] == [(200, 6 + 11), (800, 3 + 4)]  # handbook + resume
    for r in results:
        assert len(r.runs) == len(questions)
        assert all(len(x.results) <= 2 for x in r.runs)
        scores = [s for x in r.runs for _, _, s in x.results]
        assert all(-1.0 <= s <= 1.0001 for s in scores)


# ---------- chunk-level metrics + resume questions (step 12) ----------

from app.services.chunker import chunk_documents  # noqa: E402


def crun(category="answerable", evidence=("24 days",), *results, group="hb"):
    return ChunkRun(EvalQuestion("x", "q", category, frozenset(), group, tuple(evidence)), list(results))


def test_evidence_match_ignores_line_wraps_and_case():
    run_ = crun("answerable", ["24 days of paid"], ("Sick leave", 0.5), ("receives 24 DAYS\nof paid leave", 0.4))
    assert run_.evidence_rank(k=4, min_score=0.25) == 2
    assert run_.evidence_score() == 0.4
    assert run_.evidence_rank(k=1, min_score=0.25) is None     # outside top-k
    assert run_.evidence_rank(k=4, min_score=0.45) is None     # below the threshold


def test_chunk_metrics():
    runs = [crun("answerable", ["a"], ("a", 0.6)),                 # rank 1
            crun("answerable", ["b"], ("x", 0.5), ("b", 0.3)),     # rank 2
            crun("answerable", ["c"], ("c", 0.1)),                 # below threshold -> miss
            crun("off_topic", [], ("x", 0.2)),                     # rejected
            crun("unanswerable", [], ("x", 0.3))]                  # gets through
    m = chunk_metrics(runs, k=4, min_score=0.25)
    assert m["hit_rate"] == 2 / 3
    assert m["mrr"] == (1 + 1 / 2) / 3
    assert (m["off_topic_rejected"], m["unanswerable_rejected"]) == (1.0, 0.0)
    assert (m["weakest_evidence"], m["strongest_off_topic"]) == (0.1, 0.2)


def test_answer_metrics():
    yes = AnswerCase("a", "q", True, frozenset())
    no = AnswerCase("n", "q", False, frozenset())
    m = answer_metrics([(yes, []), (yes, ["missing '24'"]), (no, [])])
    assert m == {"answer_runs": 2, "answer_correct": 0.5, "not_found_runs": 1, "not_found_correct": 1.0}


def test_every_evidence_phrase_exists_in_a_real_chunk():
    """A typo in an evidence phrase would show up as a retrieval 'miss' - catch it here."""
    documents, questions = load_dataset(DATASET)
    chunks = [" ".join(c.page_content.split()).lower()
              for doc in documents for c in chunk_documents(load_pdf(doc), 200, 40)]
    for x in questions:
        assert bool(x.evidence) == (x.category == "answerable"), x.id
        for phrase in x.evidence:
            assert any(phrase.lower() in c for c in chunks), f"{x.id}: {phrase!r} is in no chunk"


def test_both_documents_have_their_own_questions():
    documents, questions = load_dataset(DATASET)
    assert {d.name for d in documents} == {"company_handbook.pdf", "kavya_raman_resume.pdf"}
    by_group = {g: [x for x in questions if x.group == g] for g in ("handbook", "resume")}
    assert {x.group for x in questions} == {"handbook", "resume"}
    for group in by_group.values():
        assert {x.category for x in group} == {"answerable", "off_topic", "unanswerable"}
    texts = {x.question for x in by_group["handbook"]}
    assert {"How many holidays do I get?", "Who won the cricket world cup?"} <= texts
    assert "whats the role of kavya" in {x.question for x in by_group["resume"]}


def test_answer_set_covers_the_resume():
    _, cases = load_answer_cases(ANSWER_DATASET)
    resume = [c for c in cases if c.group == "resume"]
    assert sum(c.expect_found for c in resume) >= 5 and sum(not c.expect_found for c in resume) >= 1
    assert all(c.pages == {("kavya_raman_resume.pdf", 1)} for c in resume if c.expect_found)
