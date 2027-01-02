import os
from pathlib import Path

import pytest

from src.ingestion.chunker import Chunk
from src.retrieval import vector_store as vector_store_module
from src.retrieval.vector_store import VectorStore, VectorStoreError

PROXY = "http://127.0.0.1:47877"
PROXY_VARIABLES = (
    "HTTP_PROXY",
    "http_proxy",
    "HTTPS_PROXY",
    "https_proxy",
    "ALL_PROXY",
    "all_proxy",
    "NO_PROXY",
    "no_proxy",
)


def chunk(text, index=0, path="/docs/resume.pdf", **extra):
    metadata = {
        "source": path.rsplit("/", 1)[-1],
        "source_path": path,
        "chunk_index": index,
        **extra,
    }
    return Chunk(text=text, metadata=metadata)


def stored_texts(fake_chroma, name="career"):
    return sorted(row["document"] for row in fake_chroma.collections[name].rows.values())


# Behaviour shared by the in-memory fake and a live Chroma server (see the `store` fixture).


def test_adding_the_same_chunks_twice_does_not_duplicate_them(store):
    chunks = [chunk("first", 0), chunk("second", 1)]
    vectors = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]

    assert store.add_documents(chunks, vectors) == 2
    store.add_documents(chunks, vectors)

    assert store.count() == 2


def test_re_adding_a_shorter_file_drops_its_stale_chunks_but_not_other_files(store):
    old = [chunk("old 0", 0), chunk("old 1", 1), chunk("old 2", 2)]
    other = chunk("other file", 0, path="/docs/cover.md")
    store.add_documents([*old, other], [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0]])

    store.add_documents([chunk("new 0", 0)], [[0.5, 0.5, 0.0]])

    assert store.count() == 2
    texts = {hit.text for hit in store.similarity_search([1, 1, 1], top_k=10)}
    assert texts == {"new 0", "other file"}


def test_search_returns_best_matches_first_with_cosine_similarity_scores(store):
    chunks = [chunk("far", 0), chunk("close", 1), chunk("mid", 2)]
    store.add_documents(chunks, [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.7, 0.7, 0.0]])

    results = store.similarity_search([1.0, 0.0, 0.0], top_k=2)

    assert [result.text for result in results] == ["close", "mid"]
    assert results[0].score == pytest.approx(1.0, abs=1e-4)
    assert results[1].score == pytest.approx(0.7071, abs=1e-3)
    assert results[0].metadata["source"] == "resume.pdf"


def test_searching_an_empty_store_returns_nothing(store):
    assert store.similarity_search([1.0, 0.0, 0.0]) == []


@pytest.mark.parametrize(
    "filters, expected",
    [
        (None, {"r-pdf", "r-docx", "cover"}),
        ({}, {"r-pdf", "r-docx", "cover"}),
        ({"doc_type": "resume"}, {"r-pdf", "r-docx"}),
        ({"doc_type": "resume", "file_type": "pdf"}, {"r-pdf"}),
        ({"file_type": ["docx", "md"]}, {"r-docx", "cover"}),
        ({"doc_type": "resume", "file_type": ["docx", "md"]}, {"r-docx"}),
    ],
)
def test_filters_combine_keys_and_accept_lists(store, filters, expected):
    chunks = [
        chunk("r-pdf", 0, path="/d/a.pdf", doc_type="resume", file_type="pdf"),
        chunk("r-docx", 0, path="/d/b.docx", doc_type="resume", file_type="docx"),
        chunk("cover", 0, path="/d/c.md", doc_type="cover_letter", file_type="md"),
    ]
    store.add_documents(chunks, [[1, 0, 0], [0, 1, 0], [0, 0, 1]])

    hits = store.similarity_search([1, 1, 1], top_k=10, filters=filters)

    assert {hit.text for hit in hits} == expected


def test_deleting_the_collection_removes_its_chunks_and_cannot_be_repeated(store):
    store.add_documents([chunk("a", 0)], [[1.0, 0.0, 0.0]])

    store.delete_collection()
    with pytest.raises(VectorStoreError, match="collection delete failed"):
        store.delete_collection()

    reopened = VectorStore(collection_name=store.collection_name, client=store._client)
    assert reopened.count() == 0


def test_a_vector_of_the_wrong_size_points_at_the_embedding_model(store):
    store.add_documents([chunk("a", 0)], [[1.0, 0.0, 0.0]])

    with pytest.raises(VectorStoreError, match="different embedding model"):
        store.add_documents([chunk("b", 1)], [[1.0, 0.0]])
    with pytest.raises(VectorStoreError, match="different embedding model"):
        store.similarity_search([1.0, 0.0])


# Behaviour that needs the fake's internals.


def test_metadata_is_reduced_to_what_chroma_accepts(fake_chroma):
    store = VectorStore(collection_name="career", client=fake_chroma)
    rich = Chunk(
        text="rich",
        metadata={
            "source_path": "/p",
            "chunk_index": 0,
            "skills": ["a", "b"],
            "nested": {"k": 1},
            "missing": None,
            "path": Path("/x/y"),
            "score": 0.5,
            "flag": True,
        },
    )

    store.add_documents([rich, Chunk(text="bare", metadata={})], [[1, 0, 0], [0, 1, 0]])

    rows = {row["document"]: row["metadata"] for row in fake_chroma.collections["career"].rows.values()}
    assert rows["rich"] == {
        "source": "unknown",
        "source_path": "/p",
        "chunk_index": 0,
        "skills": '["a", "b"]',
        "nested": '{"k": 1}',
        "path": str(Path("/x/y")),
        "score": 0.5,
        "flag": True,
    }
    assert rows["bare"] == {"source": "unknown"}


def test_upserts_are_split_to_the_server_batch_limit(fake_chroma):
    fake_chroma.max_batch_size = 3
    store = VectorStore(collection_name="career", client=fake_chroma)
    chunks = [chunk(f"text {i}", i) for i in range(7)]

    store.add_documents(chunks, [[1.0, float(i), 0.0] for i in range(7)])

    assert fake_chroma.collections["career"].upsert_sizes == [3, 3, 1]


def test_invalid_calls_are_rejected_before_reaching_chroma(fake_chroma):
    store = VectorStore(collection_name="career", client=fake_chroma)

    with pytest.raises(ValueError, match="2 chunks but 1 embeddings"):
        store.add_documents([chunk("a", 0), chunk("b", 1)], [[1, 0, 0]])
    with pytest.raises(ValueError, match="top_k"):
        store.similarity_search([1, 0, 0], top_k=0)
    assert store.add_documents([], []) == 0
    assert fake_chroma.collections["career"].upsert_sizes == []


def test_a_collection_with_another_metric_is_refused(fake_chroma):
    fake_chroma.get_or_create_collection("career", configuration={"hnsw": {"space": "l2"}})

    with pytest.raises(VectorStoreError, match="'l2' distance metric"):
        VectorStore(collection_name="career", client=fake_chroma)


# Connecting.


def test_an_unreachable_server_gives_an_actionable_error(monkeypatch):
    def refuse(**kwargs):
        raise ValueError("Could not connect to a Chroma server. Are you sure it is running?")

    monkeypatch.setattr(vector_store_module.chromadb, "HttpClient", refuse)

    with pytest.raises(VectorStoreError, match="docker compose up -d chroma") as caught:
        VectorStore(url="http://127.0.0.1:8000", collection_name="career")

    assert "Are you sure it is running" in str(caught.value)


@pytest.mark.parametrize("url", ["127.0.0.1:8000", "ftp://host", "http://", "http://host:port"])
def test_invalid_urls_are_rejected(url):
    with pytest.raises(VectorStoreError, match="Invalid vector store URL"):
        VectorStore(url=url, collection_name="career")


@pytest.mark.parametrize(
    "url, host, port, ssl",
    [
        ("http://127.0.0.1:9000", "127.0.0.1", 9000, False),
        ("https://chroma.example.com", "chroma.example.com", 443, True),
        ("http://localhost", "localhost", 80, False),
    ],
)
def test_the_url_is_split_into_client_arguments(monkeypatch, fake_chroma, url, host, port, ssl):
    seen = {}

    def fake_http_client(**kwargs):
        seen.update(kwargs)
        return fake_chroma

    monkeypatch.setattr(vector_store_module.chromadb, "HttpClient", fake_http_client)

    VectorStore(url=url, collection_name="career")

    assert seen == {"host": host, "port": port, "ssl": ssl}


@pytest.fixture
def no_proxy_environment(monkeypatch):
    for name in PROXY_VARIABLES:
        monkeypatch.delenv(name, raising=False)


def no_proxy_seen_while_connecting(monkeypatch, fake_chroma, url):
    seen = {}

    def fake_http_client(**kwargs):
        seen["NO_PROXY"] = os.environ.get("NO_PROXY")
        return fake_chroma

    monkeypatch.setattr(vector_store_module.chromadb, "HttpClient", fake_http_client)
    VectorStore(url=url, collection_name="career")
    return seen["NO_PROXY"]


def test_a_local_chroma_bypasses_a_proxy_only_while_the_client_connects(
    monkeypatch, fake_chroma, no_proxy_environment
):
    monkeypatch.setenv("HTTPS_PROXY", PROXY)
    monkeypatch.setenv("NO_PROXY", "corp.example.com")

    seen = no_proxy_seen_while_connecting(monkeypatch, fake_chroma, "http://127.0.0.1:8000")

    assert seen == "corp.example.com,127.0.0.1"
    assert os.environ["NO_PROXY"] == "corp.example.com"


def test_no_proxy_is_unset_again_when_it_was_not_set_before(
    monkeypatch, fake_chroma, no_proxy_environment
):
    monkeypatch.setenv("HTTP_PROXY", PROXY)

    seen = no_proxy_seen_while_connecting(monkeypatch, fake_chroma, "http://localhost:8000")

    assert seen == "localhost"
    assert "NO_PROXY" not in os.environ


@pytest.mark.parametrize(
    "environment, url",
    [
        ({}, "http://127.0.0.1:8000"),
        ({"HTTP_PROXY": PROXY}, "http://chroma.example.com:8000"),
        ({"HTTP_PROXY": PROXY, "NO_PROXY": "127.0.0.1"}, "http://127.0.0.1:8000"),
        ({"HTTP_PROXY": PROXY, "NO_PROXY": "*"}, "http://127.0.0.1:8000"),
    ],
)
def test_the_proxy_settings_are_left_alone_when_no_change_is_needed(
    monkeypatch, fake_chroma, no_proxy_environment, environment, url
):
    for name, value in environment.items():
        monkeypatch.setenv(name, value)

    seen = no_proxy_seen_while_connecting(monkeypatch, fake_chroma, url)

    assert seen == environment.get("NO_PROXY")


# Live server only.


def test_live_connection_ignores_a_proxy_for_a_loopback_server(
    monkeypatch, chroma_url, no_proxy_environment
):
    if not any(host in chroma_url for host in ("127.0.0.1", "localhost")):
        pytest.skip("CHROMA_TEST_URL is not a loopback address")
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")  # nothing listens here
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:9")

    live = VectorStore(url=chroma_url, collection_name="test_proxy_bypass")
    live._client.delete_collection(live.collection_name)


def test_live_collection_with_another_metric_is_refused(chroma_url):
    client = vector_store_module._connect(chroma_url)
    name = "test_l2_metric"
    client.get_or_create_collection(
        name, configuration={"hnsw": {"space": "l2"}}, embedding_function=None
    )
    try:
        with pytest.raises(VectorStoreError, match="'l2' distance metric"):
            VectorStore(url=chroma_url, collection_name=name)
    finally:
        client.delete_collection(name)
