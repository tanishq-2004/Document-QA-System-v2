"""Re-measure the 500-doc answer numbers with fresh Groq tokens.

The original 500-doc Groq run (eval/results_public_500.json) hit Groq's
200k tokens/day limit partway through, so its answer-correctness numbers
(token-F1 0.069) are contaminated by fast-failing generation calls. Its
retrieval numbers are clean (confirmed by a retrieval-only re-run) and
are NOT re-measured here.

This script re-measures ONLY the answers, with the new account's fresh
tokens, using the app's exact generation path:
  * retrieval comes from the live backend (hybrid+reranked arm, no key)
  * the top-3 chunk texts are rebuilt from the corpus files with the
    app's own splitter (the API truncates source text to 350 chars)
  * context = "\\n\\n".join(top-3 texts), exactly as app.py builds it
  * generation goes through the custom.groq connector helper (same
    model openai/gpt-oss-20b, temperature 0.3, max_tokens 500)
  * the post-generation check (guardrails.sanitize_answer) is applied
    exactly as the endpoint applies it
  * token-F1 / exact-phrase / word-overlap are computed with eval.py's
    own functions, against the same reference answers

The backend cannot use the connector's surrogate credential, so the
generation call happens here instead of inside app.py — the prompt,
model and settings are identical, so the measured answers are the
answers the app would have produced.

Usage (backend running, no Groq key needed in its environment):
  python eval/remeasure_public_500_answers.py \
      --base-url http://127.0.0.1:8001 \
      --corpus-dir <500-doc corpus dir> \
      --questions eval/questions_public_500.json \
      --out eval/results_public_500_remeasured.json
The Groq key is never printed or written to the results file.
"""

import argparse
import importlib.util
import json
import os
import statistics
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

# eval.py's own HTTP + scoring helpers (same functions, same numbers).
_spec = importlib.util.spec_from_file_location(
    "docqa_eval", REPO_ROOT / "eval" / "eval.py")
_eval_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_eval_mod)
http_json, http_upload, token_f1 = (
    _eval_mod.http_json, _eval_mod.http_upload, _eval_mod.token_f1)

from guardrails import (  # noqa: E402
    build_system_prompt,
    build_user_message,
    groundedness_overlap,
    is_refusal,
    sanitize_answer,
)
from text_utils import extract_text, split_text  # noqa: E402

# The Groq connector helper: same model and prompts as the app, with
# the registered credential. Its MODEL is openai/gpt-oss-20b, which is
# app.py's default LLM_MODEL; temperature and token cap are passed
# explicitly to match app.py's defaults (0.3 / 500).
_HELPER_PATH = Path(
    "/home/hatch/workspace/custom-connectors/custom.groq/bin/groq_chat.py")
_hspec = importlib.util.spec_from_file_location("groq_chat", _HELPER_PATH)
_groq_mod = importlib.util.module_from_spec(_hspec)
_hspec.loader.exec_module(_groq_mod)
call_groq = _groq_mod.call_groq

LLM_TEMPERATURE = float(os.environ.get("LLM_TEMPERATURE", "0.3"))
LLM_MAX_TOKENS = int(os.environ.get("LLM_MAX_TOKENS", "500"))

# Groq's free tier also rate-limits per minute (requests and tokens),
# separate from the 200k tokens/day cap. The first re-measurement run
# hit HTTP 429 on question 16 after 15 back-to-back calls, so: pause
# between calls, and retry a 429 after a minute instead of failing.
SECONDS_BETWEEN_CALLS = 8
RETRY_429_SLEEP_S = 60
RETRY_429_MAX = 3


def groq_with_backoff(messages, max_tokens, temperature):
    """One Groq call, retrying a 429 after a minute (up to 3 times)."""
    import urllib.error
    for attempt in range(RETRY_429_MAX + 1):
        try:
            return call_groq(messages, max_tokens=max_tokens,
                             temperature=temperature)
        except urllib.error.HTTPError as exc:
            if exc.code != 429 or attempt == RETRY_429_MAX:
                raise
            print(f"Groq 429, waiting {RETRY_429_SLEEP_S}s before retry "
                  f"{attempt + 1}/{RETRY_429_MAX}...", flush=True)
            time.sleep(RETRY_429_SLEEP_S)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8001")
    parser.add_argument("--corpus-dir", required=True)
    parser.add_argument("--questions",
                        default="eval/questions_public_500.json")
    parser.add_argument("--out",
                        default="eval/results_public_500_remeasured.json")
    parser.add_argument("--no-index", action="store_true",
                        help="skip reset + upload; the backend must already "
                             "have the 500-doc corpus indexed")
    args = parser.parse_args()

    base = args.base_url.rstrip("/")
    corpus_dir = Path(args.corpus_dir)
    files = sorted(p for p in corpus_dir.iterdir()
                   if p.suffix.lower() in (".pdf", ".txt", ".docx"))
    if not files:
        print(f"No documents found in {corpus_dir}", file=sys.stderr)
        return 2

    with open(args.questions) as f:
        qdata = json.load(f)
    questions = qdata["questions"]
    answerable = [q for q in questions
                  if q.get("type", "answerable") == "answerable"]
    refusal_qs = [q for q in questions if q.get("type") == "refusal"]

    # 0. Prove Groq access with a tiny call before indexing anything.
    ping = groq_with_backoff(
        [{"role": "user", "content": "Say OK and nothing else."}],
        max_tokens=10, temperature=0.0)
    total_tokens = ping.get("usage", {}).get("total_tokens", 0)
    print(f"Groq ping OK, model {ping.get('model')}, "
          f"{total_tokens} tokens used so far")

    # Resume: a previous run may have checkpointed per-question rows
    # (written after each question) before failing on a 429.
    out_path = Path(args.out)
    done_ids = set()
    rows = []
    groq_calls = 0
    if out_path.exists():
        try:
            prior = json.load(open(out_path))
            rows = prior.get("per_question", [])
            done_ids = {r["id"] for r in rows}
            total_tokens = prior.get("total_groq_tokens", total_tokens)
            groq_calls = prior.get("groq_calls", 0)
            print(f"Resuming: {len(rows)} questions already scored, "
                  f"skipping them")
        except (json.JSONDecodeError, KeyError):
            rows, done_ids, groq_calls = [], set(), 0

    # 1. Reset, then index the whole corpus (same as eval.py) — unless
    # --no-index: the backend already has the 500-doc index loaded.
    if args.no_index:
        health = http_json("GET", f"{base}/api/health")
        total_chunks = health.get("indexed_chunks", 0)
        if total_chunks != 1109:
            print(f"Backend has {total_chunks} chunks, expected 1109 — "
                  "re-run without --no-index", file=sys.stderr)
            return 2
        total_index_ms = 0
        print(f"Using existing index: {total_chunks} chunks")
    else:
        http_json("DELETE", f"{base}/api/reset")
        total_index_start = time.perf_counter()
        for path in files:
            result = http_upload(f"{base}/api/upload", path)
            if "error" in result:
                print(f"Upload failed for {path.name}: {result['error']}",
                      file=sys.stderr)
                return 2
        total_index_ms = round(
            (time.perf_counter() - total_index_start) * 1000, 1)
        health = http_json("GET", f"{base}/api/health")
        total_chunks = health.get("indexed_chunks", 0)
        print(f"Indexed {len(files)} docs, {total_chunks} chunks "
              f"in {total_index_ms} ms")

    # Chunk texts, rebuilt from the corpus files with the app's own
    # splitter (the API truncates source text to 350 chars, so the
    # response alone cannot rebuild the exact generation context).
    _split_cache = {}

    def chunk_text(source_file, chunk_id):
        if source_file not in _split_cache:
            text = extract_text(str(corpus_dir / source_file))
            _split_cache[source_file] = split_text(text, source_file)
        for chunk in _split_cache[source_file]:
            if chunk.metadata.get("chunk_id") == chunk_id:
                return chunk.page_content
        raise RuntimeError(
            f"chunk {chunk_id} of {source_file} not found after re-split")

    def ask(question):
        body = {"question": question, "rerank": True, "retrieval": "hybrid"}
        resp = http_json("POST", f"{base}/api/query", body, timeout=60)
        if "error" in resp:
            raise RuntimeError(f"Query failed: {resp['error']}")
        return resp

    # 2. Answerable questions: retrieval from the backend, generation
    # through the connector helper, scored exactly like eval.py.
    # Checkpoint after every question so a 429 mid-run loses nothing.
    def checkpoint():
        with open(out_path, "w") as f:
            json.dump({"complete": False, "per_question": rows,
                       "total_groq_tokens": total_tokens,
                       "groq_calls": groq_calls}, f, indent=2)

    for q in answerable:
        if q["id"] in done_ids:
            continue
        resp = ask(q["question"])
        metrics = resp["metrics"]
        sources = resp.get("sources", [])
        expected = q.get("expected_phrase", "")
        reference = q.get("reference_answer") or expected
        truncated_texts = [s.get("content", "") for s in sources]
        if metrics.get("refused"):
            # The endpoint refuses before any LLM call; the refusal
            # sentence is the answer, scored like eval.py scores it.
            answer = resp.get("answer", "")
            generation_ms = 0.0
            flagged = bool(metrics.get("injection_flagged"))
        else:
            context = "\n\n".join(
                chunk_text(s["source_file"], s["chunk_id"]) for s in sources)
            t0 = time.perf_counter()
            data = groq_with_backoff(
                [
                    {"role": "system", "content": build_system_prompt()},
                    {"role": "user", "content": build_user_message(
                        q["question"], context)},
                ],
                max_tokens=LLM_MAX_TOKENS,
                temperature=LLM_TEMPERATURE,
            )
            generation_ms = round((time.perf_counter() - t0) * 1000, 1)
            groq_calls += 1
            total_tokens += data.get("usage", {}).get("total_tokens", 0)
            raw = data["choices"][0]["message"]["content"]
            if raw is None:
                raise RuntimeError(
                    f"Groq returned empty content for question {q['id']}")
            answer, flagged = sanitize_answer(raw)
            # Stay under Groq's per-minute rate limit.
            time.sleep(SECONDS_BETWEEN_CALLS)
        f1 = token_f1(answer, reference)
        rows.append({
            "id": q["id"],
            "question": q["question"],
            "source": q["source"],
            "reference_answer": reference,
            "answer": answer,
            "token_f1_vs_reference": f1,
            "answer_contains_expected_phrase": (
                bool(expected) and expected.lower() in answer.lower()),
            "context_contains_expected_phrase": (
                bool(expected) and any(
                    expected.lower() in c.lower() for c in truncated_texts)),
            "answer_word_overlap_with_context": groundedness_overlap(
                answer, truncated_texts),
            "generation_ms": generation_ms,
            "refused": bool(metrics.get("refused")),
            "injection_flagged": flagged,
        })
        print(f"Q{q['id']}: token-F1 {f1}, "
              f"generation {generation_ms} ms, refused={rows[-1]['refused']}",
              flush=True)
        checkpoint()

    # 3. Refusal questions: re-verify (threshold refusals need no
    # generation call, so this costs no Groq tokens).
    refusal_rows = []
    for q in refusal_qs:
        resp = ask(q["question"])
        answer = resp.get("answer", "")
        metrics = resp.get("metrics", {})
        passed = bool(is_refusal(answer) or metrics.get("refused"))
        refusal_rows.append({
            "id": q["id"], "question": q["question"],
            "status": "pass" if passed else "fail",
            "refused": bool(metrics.get("refused")),
            "injection_flagged": bool(metrics.get("injection_flagged")),
            "answer_preview": answer[:200],
        })
        print(f"Refusal Q{q['id']}: {'pass' if passed else 'FAIL'}")

    f1_vals = [r["token_f1_vs_reference"] for r in rows
               if r["token_f1_vs_reference"] is not None]
    if len(rows) != len(answerable) or len(f1_vals) != len(rows):
        print("Not all questions scored — refusing to write a partial file",
              file=sys.stderr)
        return 2
    evaluated = [r for r in rows]
    results = {
        "complete": True,
        "method": (
            "Re-measurement of the 500-doc ANSWERS only (retrieval was "
            "already clean in results_public_500.json). Retrieval from "
            "the live backend, hybrid+reranked arm; generation through "
            "the custom.groq connector helper with the app's exact "
            "system prompt, user-message builder, model "
            "(openai/gpt-oss-20b), temperature 0.3 and 500-token cap; "
            "post-generation check applied as the endpoint applies it. "
            "The backend cannot use the connector's surrogate "
            "credential, so the generation call happens here instead "
            "of inside app.py — prompt, model and settings identical."
        ),
        "corpus": {"docs": len(files), "total_chunks": total_chunks,
                   "total_index_ms": total_index_ms},
        "questions": len(questions),
        "llm_mode": "groq (via connector helper)",
        "groq_calls": groq_calls,
        "total_groq_tokens": total_tokens,
        "answer_correctness": {
            "mean_token_f1_vs_reference": round(statistics.mean(f1_vals), 3),
            "n_scored": len(f1_vals),
            "note": "Token-F1 vs the SQuAD reference answer (or expected "
                    "phrase). A paraphrase of the right fact scores high; "
                    "a wrong fact scores low.",
        },
        "groundedness": {
            "context_contains_expected_phrase": round(statistics.mean(
                r["context_contains_expected_phrase"] for r in evaluated), 3),
            "answer_contains_expected_phrase": round(statistics.mean(
                r["answer_contains_expected_phrase"] for r in evaluated), 3),
            "mean_answer_word_overlap_with_context": round(statistics.mean(
                r["answer_word_overlap_with_context"] for r in evaluated), 3),
            "note": "Overlap is an approximate heuristic (see "
                    "guardrails.py), not proof of correctness. The "
                    "context check uses the API's source text, truncated "
                    "to 350 chars.",
        },
        "refusal": {
            "total": len(refusal_rows),
            "judged": len(refusal_rows),
            "passed": sum(1 for r in refusal_rows if r["status"] == "pass"),
            "accuracy": (round(sum(1 for r in refusal_rows
                                   if r["status"] == "pass")
                               / len(refusal_rows), 3) if refusal_rows
                         else None),
            "status": "evaluated",
            "per_question": refusal_rows,
        },
        "per_question": rows,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Mean token-F1 (500 docs, {len(f1_vals)} scored): "
          f"{results['answer_correctness']['mean_token_f1_vs_reference']}")
    print(f"Groq calls: {groq_calls}, total tokens: {total_tokens}")
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
