import pytest

from src import pipeline
from src.config import settings
from src.generation.prompts import SYSTEM_PROMPT
from src.ingestion.chunker import TextChunker
from src.ingestion.loader import DocumentLoader
from src.pipeline import CareerAssistantPipeline, IngestionPipeline, PipelineResponse
from src.retrieval.retriever import Retriever


@pytest.fixture
def documents(tmp_path):
    (tmp_path / "resume.txt").write_text(
        "Jane Doe\n\nExperience\n- Led five engineers building Python data pipelines on AWS.\n"
        "- Cut Spark ETL runtime by 40 percent.\n- Mentored three junior developers.\n\n"
        "Education\nBSc Computer Science.",
        encoding="utf-8",
    )
    (tmp_path / "cover.md").write_text(
        "# Cover letter\n\nI am applying for the Senior Data Engineer role at Acme.",
        encoding="utf-8",
    )
    return tmp_path


def ingestion_pipeline(store, embedder):
    return IngestionPipeline(
        loader=DocumentLoader(),
        chunker=TextChunker(chunk_size=120, chunk_overlap=20),
        embedder=embedder,
        vector_store=store,
    )


def test_ingestion_indexes_documents_and_running_it_again_changes_nothing(
    documents, store, hash_embedder
):
    ingestion = ingestion_pipeline(store, hash_embedder)

    indexed = ingestion.run(documents, doc_type="resume")

    assert indexed == store.count() and indexed > 2
    assert ingestion.run(documents, doc_type="resume") == indexed
    assert store.count() == indexed
    hits = store.similarity_search(hash_embedder.embed_query("Spark ETL"), top_k=10)
    assert {hit.metadata["doc_type"] for hit in hits} == {"resume"}


def test_ingesting_a_folder_without_documents_indexes_nothing(tmp_path, store, hash_embedder):
    assert ingestion_pipeline(store, hash_embedder).run(tmp_path) == 0
    assert store.count() == 0


def test_the_assistant_answers_from_the_retrieved_chunks(
    documents, store, hash_embedder, recording_llm
):
    ingestion_pipeline(store, hash_embedder).run(documents, doc_type="resume")
    assistant = CareerAssistantPipeline(
        retriever=Retriever(hash_embedder, store, default_top_k=2), llm_client=recording_llm
    )

    response = assistant.ask("  Spark ETL runtime  ", top_k=2)

    assert isinstance(response, PipelineResponse)
    assert response.answer == recording_llm.answer
    assert response.query == "Spark ETL runtime"
    assert len(response.sources) == 2
    assert response.sources[0]["score"] > response.sources[1]["score"]
    (call,) = recording_llm.calls
    assert call["system_prompt"] == SYSTEM_PROMPT
    assert "[1] Source: resume.txt | Type: resume" in call["user_prompt"]
    assert "Cut Spark ETL runtime by 40 percent" in call["user_prompt"]


def test_from_default_builds_both_pipelines_from_the_settings(monkeypatch):
    created = {}

    class FakeEmbeddingClient:
        def __init__(self, model_name):
            created["embedding_model"] = model_name

    class FakeVectorStore:
        def __init__(self, url, collection_name):
            created["store"] = (url, collection_name)
            self.collection_name = collection_name

    class FakeLLMClient:
        def __init__(self, model_name):
            created["llm_model"] = model_name

    monkeypatch.setattr(pipeline, "EmbeddingClient", FakeEmbeddingClient)
    monkeypatch.setattr(pipeline, "VectorStore", FakeVectorStore)
    monkeypatch.setattr(pipeline, "LLMClient", FakeLLMClient)

    ingestion = IngestionPipeline.from_default()
    assistant = CareerAssistantPipeline.from_default()

    assert isinstance(ingestion, IngestionPipeline)
    assert (ingestion.chunker.chunk_size, ingestion.chunker.chunk_overlap) == (
        settings.CHUNK_SIZE,
        settings.CHUNK_OVERLAP,
    )
    assert created["store"] == (settings.VECTOR_STORE_URL, settings.VECTOR_STORE_COLLECTION)
    assert created["embedding_model"] == settings.EMBEDDING_MODEL
    assert created["llm_model"] == settings.LLM_MODEL
    assert isinstance(assistant.llm_client, FakeLLMClient)
    assert assistant.retriever.default_top_k == settings.TOP_K
