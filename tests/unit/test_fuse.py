"""Reciprocal Rank Fusion of dense and BM25 rankings."""

import pytest

from filings_rag.retrieve.fuse import fuse_rrf


def test_chunk_high_in_both_lists_wins() -> None:
    fused = fuse_rrf(["dense_only", "shared"], ["bm25_only", "shared"], top_k=3)
    assert fused[0] == "shared"


def test_chunk_in_one_list_is_kept() -> None:
    assert set(fuse_rrf(["a"], ["b"], top_k=5)) == {"a", "b"}


def test_empty_list_keeps_other_order() -> None:
    assert fuse_rrf(["c", "a", "b"], [], top_k=5) == ["c", "a", "b"]
    assert fuse_rrf([], ["c", "a", "b"], top_k=5) == ["c", "a", "b"]
    assert fuse_rrf([], [], top_k=5) == []


def test_output_length_is_capped() -> None:
    assert len(fuse_rrf(["a", "b", "c"], ["b", "c", "d"], top_k=2)) == 2
    assert len(fuse_rrf(["a", "b", "c"], ["b", "c", "d"], top_k=10)) == 4


def test_tie_prefers_better_dense_rank() -> None:
    assert fuse_rrf(["z", "a"], ["a", "z"], top_k=2) == ["z", "a"]
    assert fuse_rrf(["z"], ["a"], top_k=2) == ["z", "a"]


def test_duplicate_id_counts_once() -> None:
    assert fuse_rrf(["a", "a", "b"], ["b"], top_k=5) == ["b", "a"]


def test_invalid_top_k_is_rejected() -> None:
    with pytest.raises(ValueError, match="top_k"):
        fuse_rrf(["a"], ["b"], top_k=0)
