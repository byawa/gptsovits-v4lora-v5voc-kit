"""Generate a local character style card draft (Markdown) from a Japanese .list file.

Computes polite (です/ます) vs. casual register ratio, first-/second-person pronoun
frequencies, top sentence-final endings, and common fillers/interjections so an LLM
translation/rewriting frontend can stay in character. Keep generated cards local.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Dict, List, Tuple

POLITE_RE = re.compile(r"(です|ます|ました|ません|でしょう|ですか|ましょう)([よよねかなっ！!？?。…]*)[」』]?$")
TAIL_STRIP_RE = re.compile(r"[「」『』！!？?。、…‥っー〜～♪\s]+$")

FIRST_PERSON_CANDIDATES = [
    "私", "わたし", "あたし", "アタシ", "うち", "僕", "ぼく", "ボク", "俺", "おれ", "オレ", "ワシ", "自分", "お姉さん",
]
SECOND_PERSON_CANDIDATES = [
    "あなた", "あんた", "君", "きみ", "お前", "おまえ", "貴方", "兄さん", "お兄ちゃん", "お姉ちゃん", "みんな",
]
ENDING_CANDIDATES = [
    "だよね", "んだよ", "んだね", "んだから", "じゃない", "でしょう", "ですね", "ですよ", "ますね", "ますよ",
    "だよ", "だね", "だな", "かな", "かも", "でしょ", "じゃん", "もん", "よね", "なの", "んだ",
    "なぁ", "なよ", "のよ", "のね", "わよ", "わね", "かしら", "なさい", "ないで", "てね", "てよ",
    "てる", "ちゃう", "じゃう", "ぞ", "ぜ", "さ", "よ", "ね", "わ", "な", "の",
]
FILLER_CANDIDATES = [
    "……", "だけど", "もう", "ちょっと", "だって", "本当", "ほんと", "ホント", "あはは", "ふふ",
    "えへへ", "ねぇ", "ねえ", "ほら", "おい", "なるほど", "えっと", "まあ", "まぁ", "まったく", "ダメ", "だめ",
]


def count_terms(texts: List[str], terms: List[str]) -> List[Tuple[str, int]]:
    counts = [(t, sum(line.count(t) for line in texts)) for t in terms]
    return sorted(((t, c) for t, c in counts if c > 0), key=lambda x: -x[1])


def count_endings(texts: List[str], endings: List[str]) -> List[Tuple[str, int]]:
    cleaned = [TAIL_STRIP_RE.sub("", t) for t in texts]
    counts = [(e, sum(1 for s in cleaned if s.endswith(e))) for e in endings]
    return sorted(((e, c) for e, c in counts if c > 0), key=lambda x: -x[1])


def format_counts(pairs: List[Tuple[str, int]], limit: int = 12) -> str:
    if not pairs:
        return "- (none detected)"
    return "\n".join(f"- `{term}`: **{cnt}**" for term, cnt in pairs[:limit])


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Analyze a Japanese GPT-SoVITS .list file and output a local style card Markdown draft."
    )
    parser.add_argument("--list", required=True, help="Input GPT-SoVITS annotation .list file")
    parser.add_argument("--name", default="Character", help="Display name for the generated style card")
    parser.add_argument("--out", required=True, help="Output Markdown path (keep local, do not commit raw transcripts)")
    args = parser.parse_args()

    list_path = Path(args.list).resolve()
    out_path = Path(args.out).resolve()

    texts: List[str] = []
    for raw in list_path.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = line.split("|")
        if len(parts) >= 4:
            texts.append("|".join(parts[3:]).strip())

    if not texts:
        raise ValueError(f"No valid annotation lines found in {list_path}")

    n_total = len(texts)
    avg_len = sum(len(t) for t in texts) / n_total
    polite_cnt = sum(1 for t in texts if POLITE_RE.search(t))
    polite_pct = polite_cnt / n_total * 100.0
    if polite_pct >= 50.0:
        register = "Polite register (です・ます体 dominant)"
    elif polite_pct <= 10.0:
        register = "Casual register (常体 / タメ口 dominant)"
    else:
        register = "Mixed register (switches between polite and casual)"

    fp_counts = count_terms(texts, FIRST_PERSON_CANDIDATES)
    sp_counts = count_terms(texts, SECOND_PERSON_CANDIDATES)
    end_counts = count_endings(texts, ENDING_CANDIDATES)
    filler_counts = count_terms(texts, FILLER_CANDIDATES)

    excl_pct = sum(1 for t in texts if "！" in t or "!" in t) / n_total * 100.0
    q_pct = sum(1 for t in texts if "？" in t or "?" in t) / n_total * 100.0
    dots_pct = sum(1 for t in texts if "……" in t) / n_total * 100.0

    md = f"""# {args.name} — Local Japanese Style Card (Draft)

> Generated from `{list_path.name}` (**{n_total}** utterances, average length **{avg_len:.1f}** chars).
> **Keep this file local.** Inject it into your LLM `/translate` system prompt so generated lines match the model's speaking register.

## 1. Register Overview

- **Dominant register**: **{register}**
- **Polite endings (`です/ます/でしょう/ました` etc.)**: `{polite_cnt} / {n_total}` (**{polite_pct:.1f}%**)
- **Punctuation cadence**: `……` pauses **{dots_pct:.1f}%** · `！` **{excl_pct:.1f}%** · `？` **{q_pct:.1f}%**

## 2. First-Person Pronouns (frequency across corpus)

{format_counts(fp_counts, limit=8)}

## 3. Second-Person / Common Generic Addressees

{format_counts(sp_counts, limit=8)}

*(Tip: manually add character-specific nicknames used in your corpus to your local copy only.)*

## 4. Top Sentence-Final Endings

{format_counts(end_counts, limit=18)}

## 5. Common Fillers & Connectives

{format_counts(filler_counts, limit=15)}

## 6. Translation / Rewriting Rules

1. Output **only** the final natural Japanese dialogue line (no explanations, romaji, or Markdown fences).
2. Strictly match the dominant register above ({register}). Do **not** test or deploy a casual speaker with stiff `です/ます` lines (or vice versa).
3. Keep expressive punctuation (`……`, `！`, `？`, `っ`) to preserve natural pauses and emotional pacing for GPT-SoVITS.
"""

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(md, encoding="utf-8")
    print(f"Analyzed {n_total} lines (polite={polite_pct:.1f}%, {register}) -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
