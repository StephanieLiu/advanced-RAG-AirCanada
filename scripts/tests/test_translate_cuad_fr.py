"""Tests for the CUAD French translation helper. No model is called."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "translate_cuad_fr.py"
spec = importlib.util.spec_from_file_location("translate_cuad_fr", SCRIPT)
assert spec and spec.loader
tcf = importlib.util.module_from_spec(spec)
sys.modules["translate_cuad_fr"] = tcf
spec.loader.exec_module(tcf)


def fake_translate(system: str, prompt: str) -> str:
    """Stand-in model: wraps each segment so length changes and order is visible."""
    if prompt.startswith("Translate each element"):
        items = json.loads(prompt.split("\n\n", 1)[1])
        return json.dumps([f"FR<{s.strip()}>!" for s in items])
    if prompt.startswith("Translate this contract-review"):
        return "FRQ " + prompt.split("\n\n", 1)[1]
    return "FR<" + prompt.split("\n\n", 1)[1].strip() + ">!"


TEXT = (
    "SUPPLY CONTRACT. The seller shall deliver goods. Payment is due in 30 days; "
    "late payment accrues interest. This Agreement is governed by the laws of "
    "Ontario. Either party may terminate on notice.\n"
) * 6


def test_segments_tile_the_text() -> None:
    spans = tcf.segment_spans(TEXT, target_chars=80, max_chars=160)
    assert spans[0][0] == 0 and spans[-1][1] == len(TEXT)
    assert all(a[1] == b[0] for a, b in zip(spans, spans[1:], strict=False))
    assert all(b - a <= 160 for a, b in spans)


def test_unbroken_text_is_hard_split() -> None:
    spans = tcf.segment_spans("x" * 2500, target_chars=100, max_chars=200)
    assert spans[-1][1] == 2500 and all(b - a <= 200 for a, b in spans)


def test_span_maps_to_overlapping_segments() -> None:
    french, table = tcf.translate_contract(
        TEXT, fake_translate, target_chars=80, max_chars=160
    )
    start = TEXT.index("Payment is due")
    end = start + len("Payment is due in 30 days")
    fr_start, fr_end = tcf.map_span(start, end, table)
    assert "Payment is due" in french[fr_start:fr_end]
    assert tcf.map_span(len(TEXT) + 10, len(TEXT) + 20, table) is None


def test_bad_batch_reply_falls_back_without_shifting() -> None:
    calls = {"n": 0}

    def flaky(system: str, prompt: str) -> str:
        if prompt.startswith("Translate each element"):
            calls["n"] += 1
            return "not json"
        return fake_translate(system, prompt)

    stats: dict[str, int] = {}
    out = tcf.translate_segments(["One. ", "Two. ", "  "], flaky, stats=stats)
    assert out == ["FR<One.>! ", "FR<Two.>! ", "  "]
    assert stats["fallback_singles"] == 2


def test_split_end_to_end_keeps_labels_reachable(tmp_path: Path) -> None:
    start = TEXT.index("governed by")
    answer = "governed by the laws of Ontario"
    payload = {
        "version": "t",
        "data": [
            {
                "title": "DocA",
                "paragraphs": [
                    {
                        "context": TEXT,
                        "qas": [
                            {
                                "id": "DocA__Governing Law",
                                "question": 'related to "Governing Law"',
                                "answers": [{"text": answer, "answer_start": start}],
                                "is_impossible": False,
                            },
                            {
                                "id": "DocA__Source Code Escrow",
                                "question": 'related to "Source Code Escrow"',
                                "answers": [],
                                "is_impossible": True,
                            },
                        ],
                    }
                ],
            }
        ],
    }
    french, report = tcf.translate_split(
        payload, fake_translate, target_chars=80, max_chars=160
    )
    path = tmp_path / "fr.json"
    path.write_text(json.dumps(french), encoding="utf-8")
    assert report["suspicious_segments"] == 0

    slice_fr = tcf.build_slice_fr(path, chunk_chars=300, overlap_chars=50)
    by_id = {q.query_id: q for q in slice_fr.queries}
    gold = by_id["DocA__Governing Law"]
    assert gold.category == "Governing Law" and gold.is_answerable
    assert "governed by the laws of Ontario" in gold.answers[0].text
    assert slice_fr.qrels["DocA__Governing Law"]
    assert not by_id["DocA__Source Code Escrow"].is_answerable
    assert slice_fr.qrels["DocA__Source Code Escrow"] == set()


def test_category_from_id() -> None:
    assert tcf.category_from_id("A_B__Cap On Liability") == "Cap On Liability"
    assert tcf.category_from_id("nope") == "unknown"
