"""Tests for loading and validating the labelled test set."""

from __future__ import annotations

import json

import pytest

from rageval.eval.dataset import load_testset


def _write(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    return path


def test_load_valid_testset(tmp_path):
    path = _write(
        tmp_path / "qa.jsonl",
        [
            {
                "id": "q1",
                "question": "q?",
                "reference_answer": "a",
                "gold_doc_ids": ["d1"],
                "source": "hand",
            }
        ],
    )
    items = load_testset(path)
    assert len(items) == 1
    assert items[0].gold_doc_ids == ["d1"]
    assert items[0].source == "hand"


def test_missing_field_raises(tmp_path):
    path = _write(tmp_path / "qa.jsonl", [{"id": "q1", "question": "q?"}])
    with pytest.raises(ValueError):
        load_testset(path)


def test_blank_lines_are_skipped(tmp_path):
    path = tmp_path / "qa.jsonl"
    path.write_text(
        json.dumps({"id": "q1", "question": "q", "reference_answer": "a", "gold_doc_ids": ["d"]})
        + "\n\n",
        encoding="utf-8",
    )
    assert len(load_testset(path)) == 1
