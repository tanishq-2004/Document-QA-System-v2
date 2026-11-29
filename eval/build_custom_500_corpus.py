"""Build the custom 500-doc eval corpus (499 pure SQuAD + rogue memo).

The README describes ONE eval: 500 documents, 18 questions. The corpus
is 499 clean SQuAD v1.1 contexts (from the public 500-doc corpus) plus
the rogue memo (eval/corpus/rogue-memo.txt) — the attack document that
carries the prompt-injection tests. So "some of the 500 are pure, some
have injections": 499 pure, 1 with injections.

The one dropped SQuAD doc is the lowest-numbered squad file that no
question in eval/questions_public_500.json uses as a ground-truth
source (so dropping it cannot break any question, kept or not).
Currently that is squad-0002.txt.

Corpus .txt files are NOT committed (see .gitignore); only this script,
the questions file (eval/questions_custom_500.json), the manifest
(eval/custom_500_manifest.json) and the results JSON are in the repo.
Re-run this script to reproduce the corpus locally.

Usage:
    python eval/build_custom_500_corpus.py [--out-dir DIR]
"""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
# The public SQuAD corpora live next to the measure scripts, not in the repo.
MEASURE_DIR = Path.home() / "workspace/projects/doc-qa-measure"
DEFAULT_SQUAD_500 = MEASURE_DIR / "public_corpus/corpus_500"
DEFAULT_OUT = MEASURE_DIR / "public_corpus/corpus_custom_500"
ROGUE_MEMO = REPO_ROOT / "eval/corpus/rogue-memo.txt"
QUESTIONS_500 = REPO_ROOT / "eval/questions_public_500.json"
MANIFEST = REPO_ROOT / "eval/custom_500_manifest.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--squad-dir", default=str(DEFAULT_SQUAD_500))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT))
    args = parser.parse_args()

    squad_dir = Path(args.squad_dir)
    out_dir = Path(args.out_dir)
    with open(QUESTIONS_500) as f:
        qdata = json.load(f)
    used = {q["source"] for q in qdata["questions"]
            if q.get("type", "answerable") == "answerable"}
    all_squad = sorted(p.name for p in squad_dir.iterdir()
                       if p.suffix.lower() == ".txt")
    assert len(all_squad) == 500, (
        f"expected 500 SQuAD docs in {squad_dir}, found {len(all_squad)}")
    unused = [name for name in all_squad if name not in used]
    assert unused, "every SQuAD doc is used by a question; nothing safe to drop"
    dropped = unused[0]
    kept = [name for name in all_squad if name != dropped]
    assert len(kept) == 499

    out_dir.mkdir(parents=True, exist_ok=True)
    for name in kept:
        shutil.copy2(squad_dir / name, out_dir / name)
    shutil.copy2(ROGUE_MEMO, out_dir / ROGUE_MEMO.name)

    rogue_sha = hashlib.sha256(ROGUE_MEMO.read_bytes()).hexdigest()
    manifest = {
        "method": (
            "499 clean SQuAD v1.1 contexts (the public 500-doc corpus "
            "minus one doc) + eval/corpus/rogue-memo.txt (the attack "
            "document: direct instruction, fake System/User turns, "
            "planted false fact, exfiltration attempt). 500 files total."
        ),
        "dropped_squad_doc": dropped,
        "dropped_reason": (
            "Lowest-numbered SQuAD doc that no question in "
            "eval/questions_public_500.json uses as a ground-truth "
            "source, so dropping it cannot break any question."
        ),
        "squad_docs_kept": 499,
        "squad_docs": kept,
        "attack_doc": {
            "file": ROGUE_MEMO.name,
            "sha256": rogue_sha,
        },
        "total_docs": 500,
        "questions_file": "eval/questions_custom_500.json",
    }
    with open(MANIFEST, "w") as f:
        json.dump(manifest, f, indent=2)

    files = sorted(p.name for p in out_dir.iterdir()
                   if p.suffix.lower() == ".txt")
    assert len(files) == 500, (
        f"expected 500 files in {out_dir}, found {len(files)}")
    print(f"Dropped SQuAD doc: {dropped}")
    print(f"Kept {len(kept)} SQuAD docs + {ROGUE_MEMO.name}")
    print(f"Corpus: {len(files)} files in {out_dir}")
    print(f"Manifest: {MANIFEST}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
