import pytest

from src.ingestion.chunker import Chunk
from src.retrieval.retriever import Retriever


class FakeStore:
    def __init__(self, results=()):
        self.results = list(results)
        self.calls = []

    def similarity_search(self, query_embedding, top_k, filters):
        self.calls.append((list(query_embedding), top_k, filters))
        return self.results


def test_retrieve_embeds_the_trimmed_query_and_uses_the_default_top_k(hash_embedder):
    store = FakeStore([Chunk("a", {}, 0.9)])

    results = Retriever(hash_embedder, store, default_top_k=3).retrieve("  python spark  ")

    assert results == store.results
    assert store.calls == [(hash_embedder.embed_query("python spark"), 3, None)]


def test_an_explicit_top_k_and_filters_are_passed_through(hash_embedder):
    store = FakeStore()

    Retriever(hash_embedder, store).retrieve("q", top_k=7, filters={"doc_type": "resume"})

    assert store.calls[0][1:] == (7, {"doc_type": "resume"})


def test_invalid_arguments_are_rejected(hash_embedder):
    with pytest.raises(ValueError, match="default_top_k"):
        Retriever(hash_embedder, FakeStore(), default_top_k=0)
    with pytest.raises(ValueError, match="Query cannot be empty"):
        Retriever(hash_embedder, FakeStore()).retrieve("   ")
