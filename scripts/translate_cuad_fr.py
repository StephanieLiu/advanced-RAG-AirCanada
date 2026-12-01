#!/usr/bin/env python3
"""Translate the CUAD test split into French, keeping the gold labels valid.

CUAD's gold answers are character offsets into the English contract, so
translating the contract text breaks every label. This script keeps them by
translating *segment by segment* and carrying the alignment through:

1. Each contract is cut into contiguous segments (about ``--seg-chars`` long,
   on sentence boundaries). Segments tile the whole text, so nothing is lost.
2. Each segment is translated on its own. The French contract is the
   translated segments joined in order, and the French offset of every segment
   is recorded.
3. A gold span maps to the French text of every segment it overlaps. The French
   gold span therefore runs from the start of the first overlapping segment to
   the end of the last. It is a little wider than the English span (a segment
   is a sentence or two), which is the price of an exact, model-free mapping.
   A chunk is relevant iff it overlaps that span, as for English.
4. The 41 question templates are translated once each and reused for every
   contract. Null questions stay null.

The output is a SQuAD file of the same shape as CUAD's ``test.json`` (same
titles, same question ids, ``is_impossible`` unchanged), plus a ``segments``
table on each paragraph for auditing. It loads with
:func:`load_cuad_fr` below. The package's own ``load_cuad`` reads it too, but
reads every question's category as ``unknown`` because the French question
no longer carries the English ``related to "<Category>"`` wording; the
category here comes from the question id instead.

Translation goes through the Vector proxy with the package's cached, throttled
model wrapper, so an interrupted run resumes for free and a re-run costs
nothing. Run ``--dry-run`` first: it counts segments and estimates tokens
without calling a model.

Examples
--------
Estimate the work for the first 20 contracts (the slice the published
baselines use), then translate::

    $ python scripts/translate_cuad_fr.py --max-documents 20 --dry-run
    $ python scripts/translate_cuad_fr.py --max-documents 20 --family anthropic

Use the result::

    sys.path.insert(0, "scripts")
    from translate_cuad_fr import build_slice_fr
    slice_fr = build_slice_fr(path, max_documents=20)
"""

from __future__ import annotations

import argparse
import bisect
import json
import re
import sys
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from aieng.advanced_rag.corpora.chunking import (
    check_reachable,
    chunk_document,
    relevant_chunk_ids,
)
from aieng.advanced_rag.corpora.cuad import fetch_cuad_test
from aieng.advanced_rag.corpora.sources import cache_dir
from aieng.advanced_rag.retrieval.corpus import AnswerSpan, Chunk, Query, Slice


#: ``(system, prompt) -> reply``. Same signature as the package's ``Model``.
Complete = Callable[[str, str], str]

SYSTEM_PROMPT = (
    "You are a professional legal translator working from English into "
    "Canadian French. Translate faithfully and completely; never summarise, "
    "omit, explain, or add anything. Keep numbers, dates, currency amounts, "
    "section references, capitalised defined terms' meaning, party names, and "
    "blank placeholders (such as '____' or empty gaps) exactly as they appear. "
    "Keep list markers and punctuation structure. Text may start or end "
    "mid-sentence; translate it as given."
)

BATCH_PROMPT = (
    "Translate each element of this JSON array of English contract segments "
    "into French. Reply with ONLY a JSON array of strings, the same length and "
    "order as the input, with no commentary and no code fence.\n\n{payload}"
)

SINGLE_PROMPT = (
    "Translate this English contract segment into French. Reply with ONLY the "
    "French translation.\n\n{segment}"
)

QUESTION_PROMPT = (
    "Translate this contract-review question into French. Keep the structure "
    "(the question, the quoted clause category, and the 'Details' gloss). "
    "Reply with ONLY the French text.\n\n{question}"
)

_CUT_RE = re.compile(r"[.;:!?](?:\s+)|\n+")
_ID_CATEGORY_RE = re.compile(r"__(.+)$")


# --------------------------------------------------------------------------
# Segmentation
# --------------------------------------------------------------------------


def segment_spans(
    text: str, *, target_chars: int = 500, max_chars: int = 900
) -> list[tuple[int, int]]:
    """Cut ``text`` into contiguous ``(start, end)`` segments that tile it.

    Cuts fall after sentence-ending punctuation or at line breaks. Neighbouring
    sentences are merged until a segment reaches ``target_chars``; a run with no
    cut point for ``max_chars`` is split at the last whitespace, then hard-split.
    Smaller segments give a tighter French gold span but give the translator
    less context.

    Parameters
    ----------
    text : str
        The English contract.
    target_chars : int, optional
        Close a segment at the first cut point past this width.
    max_chars : int, optional
        Hard ceiling on a segment's width.

    Returns
    -------
    list of tuple of (int, int)
        Half-open spans, ``spans[0][0] == 0`` and ``spans[-1][1] == len(text)``,
        each starting where the previous one ends.
    """
    if not text:
        return []
    cuts = [m.end() for m in _CUT_RE.finditer(text)]
    spans: list[tuple[int, int]] = []
    start = 0
    while start < len(text):
        limit = min(start + max_chars, len(text))
        if limit == len(text):
            spans.append((start, limit))
            break
        # First cut at or beyond the target, if it fits under the ceiling.
        index = bisect.bisect_left(cuts, start + target_chars)
        end = cuts[index] if index < len(cuts) and cuts[index] <= limit else None
        if end is None:
            # No sentence boundary in reach: back off to the last whitespace.
            space = text.rfind(" ", start + 1, limit)
            end = space + 1 if space > start else limit
        spans.append((start, end))
        start = end
    return spans


def batch_segments(
    segments: list[str], *, max_chars: int = 5000, max_items: int = 12
) -> list[list[int]]:
    """Group segment indices into batches for one model call each."""
    batches: list[list[int]] = []
    current: list[int] = []
    size = 0
    for i, segment in enumerate(segments):
        if current and (size + len(segment) > max_chars or len(current) >= max_items):
            batches.append(current)
            current, size = [], 0
        current.append(i)
        size += len(segment)
    if current:
        batches.append(current)
    return batches


# --------------------------------------------------------------------------
# Translation
# --------------------------------------------------------------------------


def _parse_array(raw: str, expected: int) -> list[str] | None:
    """Return the JSON array in ``raw`` if it has ``expected`` strings."""
    text = raw.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("["), text.rfind("]")
        if start < 0 or end <= start:
            return None
        try:
            value = json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            return None
    if (
        isinstance(value, list)
        and len(value) == expected
        and all(isinstance(item, str) for item in value)
    ):
        return value
    return None


def translate_segments(
    segments: list[str],
    complete: Complete,
    *,
    workers: int = 6,
    stats: dict[str, int] | None = None,
) -> list[str]:
    """Translate ``segments`` and return a French list of the same length.

    Whitespace-only segments pass through. Segments go to the model in JSON
    batches; when a batch reply is malformed or the wrong length, each of its
    segments is retried alone, so a bad reply costs a retry and never shifts
    the alignment.
    """
    stats = stats if stats is not None else {}
    stats.setdefault("batches", 0)
    stats.setdefault("fallback_singles", 0)
    out = list(segments)
    todo = [i for i, s in enumerate(segments) if s.strip()]
    batches = [
        [todo[j] for j in batch]
        for batch in batch_segments([segments[i] for i in todo])
    ]

    def run(batch: list[int]) -> tuple[list[int], list[str], int]:
        payload = json.dumps([segments[i] for i in batch], ensure_ascii=False)
        reply = complete(SYSTEM_PROMPT, BATCH_PROMPT.format(payload=payload))
        parsed = _parse_array(reply, len(batch))
        if parsed is not None:
            return batch, parsed, 0
        singles = [
            complete(SYSTEM_PROMPT, SINGLE_PROMPT.format(segment=segments[i])).strip()
            for i in batch
        ]
        return batch, singles, len(batch)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for batch, french, fallbacks in pool.map(run, batches):
            stats["batches"] += 1
            stats["fallback_singles"] += fallbacks
            for i, text in zip(batch, french, strict=True):
                # Keep the original's edge whitespace so the join stays readable.
                lead = segments[i][: len(segments[i]) - len(segments[i].lstrip())]
                trail = segments[i][len(segments[i].rstrip()) :]
                out[i] = lead + text.strip() + trail
    return out


def translate_questions(questions: list[str], complete: Complete) -> dict[str, str]:
    """Translate each distinct question once."""
    unique = sorted(set(questions))
    return {
        q: complete(SYSTEM_PROMPT, QUESTION_PROMPT.format(question=q)).strip()
        for q in unique
    }


# --------------------------------------------------------------------------
# Alignment
# --------------------------------------------------------------------------


def translate_contract(
    text: str,
    complete: Complete,
    *,
    target_chars: int = 500,
    max_chars: int = 900,
    stats: dict[str, int] | None = None,
) -> tuple[str, list[dict[str, int]]]:
    """Translate one contract, returning the French text and the segment table.

    Each table row is ``{"en_start", "en_end", "fr_start", "fr_end"}``.
    """
    spans = segment_spans(text, target_chars=target_chars, max_chars=max_chars)
    french = translate_segments([text[a:b] for a, b in spans], complete, stats=stats)
    table: list[dict[str, int]] = []
    cursor = 0
    for (a, b), fr in zip(spans, french, strict=True):
        table.append(
            {"en_start": a, "en_end": b, "fr_start": cursor, "fr_end": cursor + len(fr)}
        )
        cursor += len(fr)
    return "".join(french), table


def map_span(
    start: int, end: int, table: list[dict[str, int]]
) -> tuple[int, int] | None:
    """Map an English ``[start, end)`` span to the French span of its segments.

    Returns ``None`` only when the span overlaps no segment, which means it lies
    outside the contract.
    """
    hit = [row for row in table if row["en_start"] < end and start < row["en_end"]]
    if not hit:
        return None
    return hit[0]["fr_start"], hit[-1]["fr_end"]


def translate_split(
    payload: dict[str, Any],
    complete: Complete,
    *,
    max_documents: int | None = None,
    target_chars: int = 500,
    max_chars: int = 900,
    progress: Callable[[str], None] = lambda _msg: None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Translate a CUAD SQuAD payload; return the French payload and a report."""
    documents = payload["data"][:max_documents]
    questions = [
        qa["question"]
        for doc in documents
        for para in doc["paragraphs"]
        for qa in para["qas"]
    ]
    fr_questions = translate_questions(questions, complete)
    progress(f"translated {len(fr_questions)} distinct questions")

    stats: dict[str, int] = {}
    ratios: list[float] = []
    widening: list[float] = []
    suspicious: list[dict[str, Any]] = []
    out_docs: list[dict[str, Any]] = []

    for n, doc in enumerate(documents, 1):
        paragraphs = []
        for para in doc["paragraphs"]:
            context = para["context"]
            fr_text, table = translate_contract(
                context,
                complete,
                target_chars=target_chars,
                max_chars=max_chars,
                stats=stats,
            )
            for row in table:
                en_len = row["en_end"] - row["en_start"]
                fr_len = row["fr_end"] - row["fr_start"]
                if en_len > 40:
                    ratio = fr_len / en_len
                    ratios.append(ratio)
                    if not 0.6 <= ratio <= 2.0:
                        suspicious.append(
                            {
                                "title": doc["title"],
                                "en_start": row["en_start"],
                                "ratio": round(ratio, 2),
                                "en": context[row["en_start"] : row["en_end"]][:160],
                                "fr": fr_text[row["fr_start"] : row["fr_end"]][:160],
                            }
                        )
            qas = []
            for qa in para["qas"]:
                answers = []
                for answer in qa["answers"]:
                    en_start = int(answer["answer_start"])
                    en_end = en_start + len(answer["text"])
                    mapped = map_span(en_start, en_end, table)
                    if mapped is None:
                        raise ValueError(
                            f"{qa['id']}: answer [{en_start}, {en_end}) is outside "
                            f"the contract ({len(context)} chars)"
                        )
                    fr_start, fr_end = mapped
                    widening.append((fr_end - fr_start) / max(en_end - en_start, 1))
                    answers.append(
                        {
                            "text": fr_text[fr_start:fr_end],
                            "answer_start": fr_start,
                            "en_text": answer["text"],
                            "en_start": en_start,
                        }
                    )
                qas.append(
                    {
                        "id": qa["id"],
                        "question": fr_questions[qa["question"]],
                        "answers": answers,
                        "is_impossible": qa["is_impossible"],
                    }
                )
            paragraphs.append({"context": fr_text, "qas": qas, "segments": table})
        out_docs.append({"title": doc["title"], "paragraphs": paragraphs})
        progress(f"[{n}/{len(documents)}] {doc['title'][:70]}")

    ratios.sort()
    widening.sort()
    report = {
        "documents": len(out_docs),
        "model_batches": stats.get("batches", 0),
        "fallback_singles": stats.get("fallback_singles", 0),
        "segment_length_ratio_fr_over_en": _quantiles(ratios),
        "answer_span_widening_fr_over_en": _quantiles(widening),
        "suspicious_segments": len(suspicious),
        "suspicious_examples": suspicious[:10],
    }
    return {"version": f"{payload.get('version', 'cuad')}-fr", "data": out_docs}, report


def _quantiles(values: list[float]) -> dict[str, float]:
    if not values:
        return {}
    pick = lambda q: round(values[min(int(q * len(values)), len(values) - 1)], 2)  # noqa: E731
    return {"p05": pick(0.05), "median": pick(0.5), "p95": pick(0.95)}


# --------------------------------------------------------------------------
# Loading the French file
# --------------------------------------------------------------------------


def category_from_id(query_id: str) -> str:
    """Return the clause category from a CUAD question id (``<title>__<Category>``)."""
    match = _ID_CATEGORY_RE.search(query_id)
    return match.group(1) if match else "unknown"


def load_cuad_fr(path: Path) -> Iterator[tuple[str, str, list[Query]]]:
    """Yield ``(doc_id, french_text, queries)`` from the translated file."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    for doc in payload["data"]:
        for para in doc["paragraphs"]:
            queries = [
                Query(
                    query_id=str(qa["id"]),
                    doc_id=doc["title"],
                    category=category_from_id(str(qa["id"])),
                    question=str(qa["question"]),
                    answers=tuple(
                        AnswerSpan(
                            text=str(a["text"]),
                            start=int(a["answer_start"]),
                            end=int(a["answer_start"]) + len(str(a["text"])),
                        )
                        for a in qa["answers"]
                    ),
                )
                for qa in para["qas"]
            ]
            yield doc["title"], para["context"], queries


def build_slice_fr(
    path: Path,
    *,
    max_documents: int | None = None,
    chunk_chars: int = 1200,
    overlap_chars: int = 200,
) -> Slice:
    """Chunk the French contracts and derive judgments, like ``cuad.build_slice``."""
    chunks: list[Chunk] = []
    queries: list[Query] = []
    qrels: dict[str, set[str]] = {}
    for count, (doc_id, text, doc_queries) in enumerate(load_cuad_fr(path)):
        if max_documents is not None and count >= max_documents:
            break
        doc_chunks = chunk_document(
            doc_id, text, chunk_chars=chunk_chars, overlap_chars=overlap_chars
        )
        chunks.extend(doc_chunks)
        for query in doc_queries:
            queries.append(query)
            qrels[query.query_id] = relevant_chunk_ids(doc_chunks, query.answers)
    check_reachable(queries, qrels)
    return Slice(chunks=chunks, queries=queries, qrels=qrels)


# --------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------


def _dry_run(payload: dict[str, Any], max_documents: int | None, seg: int) -> None:
    documents = payload["data"][:max_documents]
    chars = segments = 0
    for doc in documents:
        for para in doc["paragraphs"]:
            text = para["context"]
            chars += len(text)
            segments += len(segment_spans(text, target_chars=seg, max_chars=seg * 2))
    tokens_in = chars // 4
    print(f"documents          {len(documents)}")
    print(f"characters         {chars:,}")
    print(f"segments           {segments:,}")
    print(f"est. input tokens  ~{tokens_in:,} (+ prompt overhead)")
    print(f"est. output tokens ~{int(tokens_in * 1.3):,} (French runs ~30% longer)")
    print("Price these on your model with docs/models-and-spend.md.")


def main(argv: list[str] | None = None) -> int:
    """Translate CUAD to French. Return an exit status."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--max-documents", type=int, default=20,
                        help="first N contracts in file order (default 20, the "
                        "slice the published baselines use)")
    parser.add_argument("--out", type=Path, default=None,
                        help="output path (default: corpora cache, cuad-test-fr.json)")
    parser.add_argument("--family", default=None,
                        help="model family: anthropic, google, openai, onprem")
    parser.add_argument("--model", default=None,
                        help="model id, overriding the family's extraction model")
    parser.add_argument("--seg-chars", type=int, default=500,
                        help="target segment width; smaller = tighter gold spans")
    parser.add_argument("--per-minute", type=int, default=60)
    parser.add_argument("--dry-run", action="store_true",
                        help="count segments and estimate tokens; call no model")
    args = parser.parse_args(argv)

    source = fetch_cuad_test()
    payload = json.loads(source.read_text(encoding="utf-8"))
    if args.dry_run:
        _dry_run(payload, args.max_documents, args.seg_chars)
        return 0

    from aieng.advanced_rag.evaluation.synthetic.llm import proxy_model
    from aieng.advanced_rag.models import choose_models

    model_name = args.model or choose_models(args.family).extraction.model
    out = args.out or cache_dir() / "cuad-test-fr.json"
    model = proxy_model(
        model_name,
        cache_path=cache_dir() / "cuad-fr-translation-cache.sqlite",
        per_minute=args.per_minute,
        max_tokens=4000,
    )
    print(f"translating with {model_name}", file=sys.stderr)
    french, report = translate_split(
        payload,
        model,
        max_documents=args.max_documents,
        target_chars=args.seg_chars,
        max_chars=args.seg_chars * 2,
        progress=lambda msg: print(msg, file=sys.stderr),
    )
    report["model"] = model_name
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(french, ensure_ascii=False), encoding="utf-8")
    out.with_suffix(".report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in report.items() if k != "suspicious_examples"},
                     indent=2))
    print(f"wrote {out}")
    print(f"audit {out.with_suffix('.report.json')} before trusting any figure")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
