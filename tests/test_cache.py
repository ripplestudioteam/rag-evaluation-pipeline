"""Tests for the on-disk key/value cache."""

from __future__ import annotations

from rageval.cache import KVCache, make_key


def test_make_key_is_stable_and_order_independent_for_dicts():
    a = make_key("llm", {"b": 2, "a": 1})
    b = make_key("llm", {"a": 1, "b": 2})
    assert a == b  # sort_keys makes dict ordering irrelevant


def test_cache_roundtrip(tmp_path):
    cache = KVCache(tmp_path / "c.sqlite", namespace="t")
    assert cache.get("missing") is None
    cache.set("k", {"v": 1})
    assert cache.get("k") == {"v": 1}
    cache.close()


def test_cache_namespaces_are_isolated(tmp_path):
    path = tmp_path / "c.sqlite"
    a = KVCache(path, namespace="a")
    b = KVCache(path, namespace="b")
    a.set("k", "from-a")
    assert b.get("k") is None
    assert a.get("k") == "from-a"
    a.close()
    b.close()
