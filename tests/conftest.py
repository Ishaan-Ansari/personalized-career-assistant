import hashlib
import math
import os
import re
import uuid

import pytest
from chromadb.errors import InvalidArgumentError, NotFoundError

from src.retrieval.vector_store import VectorStore

try:  # openai 3.x talks to the API through httpx2; earlier versions use httpx
    import httpx2 as httpx
except ImportError:
    import httpx

CHROMA_TEST_URL = os.environ.get("CHROMA_TEST_URL")
NEEDS_LIVE_CHROMA = pytest.mark.skipif(
    not CHROMA_TEST_URL,
    reason="set CHROMA_TEST_URL (for example http://127.0.0.1:8000) to test against a live Chroma",
)


def _matches(metadata, where):
    """Evaluates the subset of Chroma's `where` language that the code under test emits."""
    if not where:
        return True
    if len(where) != 1:  # the real server rejects this too
        raise ValueError(f"Expected where to have exactly one operator, got {where}")
    ((key, condition),) = where.items()
    if key == "$and":
        return all(_matches(metadata, clause) for clause in condition)
    if isinstance(condition, dict):
        ((operator, operand),) = condition.items()
        if operator == "$in":
            return metadata.get(key) in operand
        raise NotImplementedError(operator)
    return metadata.get(key) == condition


class FakeCollection:
    """In-memory stand-in for a Chroma collection, with the validation rules of the real one."""

    def __init__(self, name, space="cosine"):
        self.name = name
        self.configuration = {"hnsw": {"space": space}}
        self.rows = {}
        self.upsert_sizes = []
        self._dimension = None

    def count(self):
        return len(self.rows)

    def upsert(self, ids, embeddings, documents, metadatas):
        self.upsert_sizes.append(len(ids))
        for chunk_id, embedding, document, metadata in zip(ids, embeddings, documents, metadatas):
            if self._dimension is None:
                self._dimension = len(embedding)
            if len(embedding) != self._dimension:
                raise InvalidArgumentError(
                    f"Collection expecting embedding with dimension of {self._dimension}, "
                    f"got {len(embedding)}"
                )
            if not metadata:
                raise ValueError("Expected metadata to be a non-empty dict")
            bad_values = [v for v in metadata.values() if not isinstance(v, (str, int, float, bool))]
            if bad_values:
                raise ValueError(f"Expected metadata values to be simple, got {bad_values!r}")
            self.rows[chunk_id] = {
                "embedding": embedding,
                "document": document,
                "metadata": dict(metadata),
            }

    def get(self, where=None, include=None):
        return {"ids": [i for i, row in self.rows.items() if _matches(row["metadata"], where)]}

    def delete(self, ids):
        for chunk_id in ids:
            self.rows.pop(chunk_id, None)

    def query(self, query_embeddings, n_results, where=None, include=None):
        (query,) = query_embeddings
        if self._dimension is not None and len(query) != self._dimension:
            raise InvalidArgumentError(
                f"Collection expecting embedding with dimension of {self._dimension}, "
                f"got {len(query)}"
            )
        scored = []
        for chunk_id, row in self.rows.items():
            if _matches(row["metadata"], where):
                scored.append((1.0 - _cosine(query, row["embedding"]), chunk_id, row))
        scored.sort(key=lambda item: item[0])
        top = scored[:n_results]
        return {
            "ids": [[chunk_id for _, chunk_id, _ in top]],
            "documents": [[row["document"] for _, _, row in top]],
            "metadatas": [[row["metadata"] for _, _, row in top]],
            "distances": [[distance for distance, _, _ in top]],
        }


def _cosine(a, b):
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return sum(x * y for x, y in zip(a, b)) / norm if norm else 0.0


class FakeChromaClient:
    def __init__(self, max_batch_size=5461):
        self.collections = {}
        self.max_batch_size = max_batch_size

    def get_max_batch_size(self):
        return self.max_batch_size

    def delete_collection(self, name):
        if name not in self.collections:
            raise NotFoundError(f"Collection [{name}] does not exist")
        del self.collections[name]

    def get_or_create_collection(self, name, configuration=None, embedding_function=None):
        if name not in self.collections:
            space = ((configuration or {}).get("hnsw") or {}).get("space", "l2")
            self.collections[name] = FakeCollection(name, space)
        return self.collections[name]


class HashEmbedder:
    """Deterministic bag-of-words embedder: texts sharing words get similar vectors."""

    model_name = "hash-embedder"

    def __init__(self, dimensions=256):
        self.dimensions = dimensions

    def embed_documents(self, texts):
        return [self._vector(text) for text in texts]

    def embed_query(self, text):
        return self._vector(text)

    def _vector(self, text):
        vector = [0.0] * self.dimensions
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dimensions] += 1.0
        norm = math.sqrt(sum(x * x for x in vector)) or 1.0
        return [x / norm for x in vector]


class RecordingLLM:
    def __init__(self, answer="Lead with your Spark ETL results."):
        self.answer = answer
        self.calls = []

    def generate(self, *, system_prompt, user_prompt):
        self.calls.append({"system_prompt": system_prompt, "user_prompt": user_prompt})
        return self.answer


@pytest.fixture
def fake_chroma():
    return FakeChromaClient()


@pytest.fixture
def hash_embedder():
    return HashEmbedder()


@pytest.fixture
def recording_llm():
    return RecordingLLM()


@pytest.fixture
def chroma_url():
    if not CHROMA_TEST_URL:
        pytest.skip("set CHROMA_TEST_URL to test against a live Chroma")
    return CHROMA_TEST_URL


@pytest.fixture(params=["fake", pytest.param("live", marks=NEEDS_LIVE_CHROMA)])
def store(request, fake_chroma):
    """A VectorStore on the in-memory fake and, when available, on a live Chroma server."""
    if request.param == "fake":
        yield VectorStore(collection_name="career", client=fake_chroma)
        return
    live = VectorStore(url=CHROMA_TEST_URL, collection_name=f"test_{uuid.uuid4().hex[:12]}")
    yield live
    live._client.delete_collection(live.collection_name)


@pytest.fixture
def status_error():
    """Builds an OpenAI SDK status error such as RateLimitError for a given HTTP status."""

    def make(error_class, status, body=None):
        request = httpx.Request("POST", "https://api.openai.com/v1/embeddings")
        response = httpx.Response(status, request=request)
        return error_class("provider error", response=response, body=body)

    return make
