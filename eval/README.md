# Evaluation

Measures **retrieval** quality on a labelled question set. No LLM calls, so it is free
and gives the same result every run. To check the LLM's final answers, see
[Answer evaluation](#answer-evaluation-real-llm) below.

```bash
python -m eval.run_eval
python -m eval.run_eval --chunks 200:40,400:80 --thresholds 0.2,0.25,0.3 -k 4
python -m eval.run_eval --dataset eval/my_questions.json
```

## Metrics

| Metric | Meaning |
|---|---|
| **Hit Rate@k** | % of answerable questions whose expected page is in the top-k results (after `MIN_SCORE`) |
| **MRR** | Mean of 1/rank of the first correct chunk (1.0 = always first, 0 if missed) |
| **Off-topic rejected** | % of off-topic questions for which retrieval returns nothing |
| **Unanswerable rejected** | Same, for questions on a related topic that the documents don't answer. Informational only: no threshold can reliably reject these, so the LLM's "not found" rule handles them |
| **Balanced** | (Hit Rate@k + off-topic rejected) / 2 |
| **Margin** | Distance from `MIN_SCORE` to the nearest mistake. Larger is more robust to new wording; negative means the threshold already causes errors |

## Dataset format

`retrieval_questions.json` has 34 answerable, 9 off-topic and 7 unanswerable questions across the handbook and the fictional resume (the results below, from 2026-11-24, used the first 38 handbook questions).
They were written fresh, not reused from the step 6 calibration questions, to avoid overfitting.

```json
{"documents": ["samples/company_handbook.pdf"],
 "questions": [{"id": "a01", "category": "answerable", "question": "...",
                "expected": [{"source": "company_handbook.pdf", "page": 1}]}]}
```

To evaluate your own PDFs, copy the format, list your PDFs under `documents`, and write
30 or more questions phrased the way real users would ask them.

## Results: 2026-11-24, all-MiniLM-L6-v2, k=4

| Chunks (count) | Weakest correct | Strongest off-topic | Gap | Ideal MIN_SCORE |
|---|---|---|---|---|
| 100/20 (12) | 0.394 | 0.133 | **0.261** | 0.263 |
| 200/40 (6) | 0.309 | 0.171 | 0.138 | 0.240 |
| 800/120 (3) | 0.220 | 0.139 | 0.081 | 0.179 |

| Chunks | MIN_SCORE | Hit@1 | Hit@4 | MRR | Off-topic rejected | Unanswerable rejected | Margin |
|---|---|---|---|---|---|---|---|
| 100/20 | **0.25** | 100% | 100% | 1.000 | 100% | 33% | **0.117** |
| 200/40 | 0.25 | 100% | 100% | 1.000 | 100% | 50% | 0.059 |
| 800/120 | 0.20 | 100% | 100% | 1.000 | 100% | 50% | 0.020 |
| 800/120 | 0.25 | 96% | 96% | 0.958 | 100% | 50% | −0.030 |

### Findings
- **Ranking is perfect for every chunk size.** Without a threshold the right page is always ranked first.
  The handbook has three very distinct topics, so ranking is easy. Real documents will be harder.
- **Smaller chunks separate scores far better.** The gap grows from 0.081 to 0.261 as chunks shrink from 800 to 100.
  Focused chunks match focused questions more strongly, while off-topic scores stay low.
- **The old default (800/120, 0.25) misses one question.** "When is a medical certificate required?" scores 0.220
  because the sentence is diluted by the rest of the leave page.
- **MIN_SCORE=0.25 holds up on held-out questions** for 100/20 and 200/40.
- **Unanswerable questions often get past retrieval** (50–67%), as expected. They are the LLM's job.

### Caveat
The sample has only three short pages and 38 questions, and each question carries 2.6 percentage points.
Re-run this evaluation on your real documents before trusting any setting.

### Decision (2026-11-25)
The defaults were changed to **CHUNK_SIZE=200, CHUNK_OVERLAP=40** (MIN_SCORE stays 0.25).
After re-indexing, the evaluation reports **0 mistakes** with these settings: 100% Hit@4 and 100% off-topic rejection.
100/20 scored best on the numbers, but 100-character chunks are single sentences that lose context, and that hurts
answer quality, which this retrieval-only evaluation doesn't measure. 200/40 keeps one or two full sentences per chunk.

## Answer evaluation (real LLM)

Retrieval metrics can't catch a model that is **given the right excerpts but still answers badly**.
`answer_questions.json` checks the final answer instead. An answerable case passes only if it is found,
cites the expected page and states the key fact. A "not found" case passes only if the model declines.

```bash
python -m eval.run_answer_eval                                  # LLM_MODEL, no fallback
python -m eval.run_answer_eval --model gemini-3.5-flash-lite
python -m eval.run_answer_eval --ids s01 --repeat 6             # one question, several times
```

It uses your API key and free-tier quota (one call per question that retrieves something), so it is
opt-in and not part of `pytest`. Answers vary from run to run, so use `--repeat` before drawing conclusions.
A per-minute rate limit is waited out and retried once. A daily limit is reported as a failure.

### Synonyms: "holidays" vs "annual leave" (2026-12-04)
gemini-3.6-flash answered "How many holidays do I get?" with "not found" about half the time, while
"How many days of annual leave do I get?" always worked. Retrieval was fine: the annual-leave chunk
ranked #1 (0.347). The model read "holidays" literally (public holidays). The system prompt now says
to match by meaning, gives everyday synonyms (holidays / vacation / time off / PTO = annual leave), and
says that a different topic is not a synonym, so related-but-uncovered questions still get "not found".

| Prompt | `s01` holidays, gemini-3.6-flash ×6 | Full set, gemini-3.5-flash-lite |
|---|---|---|
| Before | 3/6 | – |
| After | 5/5 answered (1 call rate-limited) | 8/8 (incl. cricket, maternity leave, health insurance → not found) |

On gemini-3.6-flash, the full set after the change gave 6/6 answered cases correct. `s03` and `n03`
couldn't run because the free-tier daily quota ran out.

**Caveat:** the prompt names the holidays question as its example, so `s01` partly tests the prompt
against itself. `s04` ("paid days away from work") uses wording that isn't in the prompt, so it checks
that the rule generalises.

## Step 12: contextual chunk headers (2026-12-04)

**Problem.** Resume questions failed: the person's name appears only once at the top, and a
bullet like "Leads a team of 4 engineers" contains neither the name, nor the employer, nor
the section. So "whats the role of kavya" scored −0.007 against the right chunk.

**Change.** Each chunk is embedded as `document name › section heading(s)` + its text.
Sources still show the original text. `INDEX_VERSION = 2`, and files indexed before this
change are re-indexed automatically at API startup.

**Eval set.** `retrieval_questions.json` (renamed from `handbook_questions.json`) now covers the
handbook and the fictional `samples/kavya_raman_resume.pdf`. Each question has a `group`, and
answerable questions have `evidence` phrases (the right *chunk*, not just the right page, because
the resume is a single page). `answer_questions.json` has resume cases too. Run it with:

```bash
python -m eval.run_report --label baseline --save eval/results/baseline.json   # before the change
python -m eval.run_report --label headers  --save eval/results/headers.json    # after
python -m eval.run_report --compare eval/results/baseline.json eval/results/headers.json
```

The baseline was measured on the unchanged pipeline before any code changed. Both runs use the
same questions and model (gemini-3.5-flash-lite, ×2 per case) and the same settings
(200/40, `TOP_K=4`, `MIN_SCORE=0.25`).

| Metric | Document | Before | After |
|---|---|---|---|
| Right-chunk hit rate | handbook | 100% | 100% |
| Right-chunk hit rate | resume | 33% | **78%** |
| Right-chunk MRR | handbook | 1.000 | 0.960 |
| Right-chunk MRR | resume | 0.278 | 0.648 |
| Off-topic rejected by retrieval | handbook / resume | 100% / 100% | 100% / 100% |
| Unanswerable rejected by retrieval | handbook / resume | 50% / 0% | 50% / 0% |
| Weakest right-chunk score | handbook / resume | 0.309 / −0.007 | 0.283 / 0.298 |
| Strongest off-topic score | handbook / resume | 0.208 / 0.159 | 0.189 / 0.114 |
| Answer correctness (LLM) | handbook | 100% | 100% |
| Answer correctness (LLM) | resume | 43% | **71%** |
| Not-found accuracy (LLM) | handbook / resume | 100% / 100% | 100% / 100% |

Per-question resume results (rank of the right chunk / its score):

| Question | Before | After |
|---|---|---|
| r01 What is Kavya Raman's current role? | miss / 0.174 | 2 / 0.604 |
| r02 whats the role of kavya | miss / −0.007 | 3 / 0.374 |
| r03 Which company does Kavya work for now? | miss / 0.239 | 1 / 0.537 |
| r04 How many years of experience does Kavya have? | miss / 0.172 | miss / 0.334 |
| r05 What is the HelpDesk Copilot project? | 1 / 0.638 | 1 / 0.663 |
| r06 Which of Kavya's projects used OCR? | 2 / 0.368 | 1 / 0.497 |
| r07 What programming languages does Kavya know? | 1 / 0.519 | 1 / 0.586 |
| r08 What did Kavya achieve at Contoso? | miss / 0.088 | miss / 0.303 |
| r09 How big is the team Kavya leads? | miss / 0.090 | 1 / 0.298 |

### Findings
- **Resume retrieval improved a lot, and handbook retrieval didn't suffer.** The handbook still
  gets 100% hits. Its MRR fell slightly (two questions now find the right chunk at rank 2
  instead of 1), and its answers are still 100% correct.
- **Wrong answers, not just misses, were fixed.** Before, "current role" was answered
  "Machine Learning Engineer" from the headline. After, it is "Senior Machine Learning Engineer
  at Northwind Analytics", because the job chunk now carries the job heading.
- **Off-topic scores went down.** The strongest off-topic score is now 0.189 (was 0.208) and the
  weakest right chunk is 0.283, so the gap widened at the bottom.
- **New side effect: crowding.** Every resume chunk now shares "kavya raman resume" in its header,
  so a question naming Kavya scores all 11 resume chunks fairly high, and `TOP_K=4` cuts some
  right chunks off. r04 and r08 are *above* `MIN_SCORE`, but ranked 5th or lower.
- **Headers can mislead.** r04 ("years of experience") is answered in PROFESSIONAL SUMMARY, but
  "experience" matches the `WORK EXPERIENCE` header on four other chunks. It stays a miss even
  at `TOP_K=8`.
- **The LLM still declines correctly.** Not-found accuracy is 100% before and after, so better
  context didn't make it over-answer (salary, marathon, maternity leave, cricket).

### Recommendation (not applied, needs your decision)
- **`TOP_K` 4 → 6.** Retrieval-only check: resume hit rate 78% → 89% (r08 found at rank 5),
  handbook unchanged at 100%, off-topic rejection unchanged at 100%. The cost is two more short
  excerpts (about 400 characters) per prompt. `TOP_K=8` gave nothing more.
- **Keep `MIN_SCORE=0.25`.** It still sits inside the gap between the strongest off-topic score
  (0.189) and the weakest right chunk (0.283). The midpoint would be about 0.24, which isn't
  worth changing.
- **Keep chunk size 200/40.** The remaining misses are about ranking and crowding, not chunk
  boundaries. Re-run `run_eval` before changing it.
- **Next idea:** for single-person documents like resumes, put the person's name into the header
  once and drop the generic document name, or add a small re-ranker over the top 10 chunks.

**Caveat:** the resume is one small fictional document with 9 answerable questions, so each
question is worth 11 points. Measure on your own documents before trusting these numbers.
