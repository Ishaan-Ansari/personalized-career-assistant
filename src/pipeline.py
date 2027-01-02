from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from logger import pipeline_logger as logger

from src.config import settings
from src.generation.llm import LLMClient
from src.generation.prompts import SYSTEM_PROMPT, build_rag_prompt
from src.ingestion.chunker import TextChunker
from src.ingestion.loader import DocumentLoader
from src.retrieval.embeddings import EmbeddingClient
from src.retrieval.retriever import Retriever
from src.retrieval.vector_store import VectorStore

class IngestionPipeline:
    """Orchestrates loading, chunking, embedding, and indexing career documents."""

    def __init__(
        self,
        loader: DocumentLoader,
        chunker: TextChunker,
        embedder: EmbeddingClient,
        vector_store: VectorStore,
    ) -> None:
        self.loader = loader
        self.chunker = chunker
        self.embedder = embedder
        self.vector_store = vector_store

    @classmethod
    def from_default(cls) -> IngestionPipeline:
        """Creates an IngestionPipeline with default components."""
        return cls(
            loader=DocumentLoader(),
            chunker=TextChunker(
                chunk_size=settings.CHUNK_SIZE,
                chunk_overlap=settings.CHUNK_OVERLAP,
            ),
            embedder=EmbeddingClient(model_name=settings.EMBEDDING_MODEL),
            vector_store=VectorStore(
                url=settings.VECTOR_STORE_URL,
                collection_name=settings.VECTOR_STORE_COLLECTION,
            ),
        )

    def run(self, source_path: str | Path, doc_type: str = "pdf") -> int:
        """Runs the ingestion pipeline: load, chunk, embed, and index documents.

        Args:
            source_path (str | Path): Path to a document or a folder of documents.
            doc_type (str): Label stored as ``doc_type`` metadata on every document.

        Returns:
            int: Number of chunks indexed.
        """
        path = Path(source_path)
        logger.info(f"Starting ingestion pipeline for {doc_type} documents in {path}")

        documents = self.loader.load_documents(path, default_metadata={"doc_type": doc_type})
        if not documents:
            logger.warning(f"No documents found in {path}")
            return 0

        chunks = self.chunker.chunk_documents(documents)
        logger.info(f"Chunked {len(documents)} documents into {len(chunks)} chunks")

        embeddings = self.embedder.embed_documents([chunk.text for chunk in chunks])
        self.vector_store.add_documents(chunks, embeddings)

        logger.info(f"Indexed {len(chunks)} chunks into vector store '{self.vector_store.collection_name}'")

        return len(chunks)

@dataclass(frozen=True)
class PipelineResponse:
    """An answer together with the retrieved chunks it was based on."""

    answer: str
    sources: list[dict[str, Any]]
    query: str


class CareerAssistantPipeline:
    """Orchestrates retrieval and generation for career assistance."""

    def __init__(
        self,
        retriever: Retriever,
        llm_client: LLMClient,
    ) -> None:
        self.retriever = retriever
        self.llm_client = llm_client

    @classmethod
    def from_default(cls) -> CareerAssistantPipeline:
        """Creates a CareerAssistantPipeline with default components."""
        embedder = EmbeddingClient(model_name=settings.EMBEDDING_MODEL)
        vector_store = VectorStore(
            url=settings.VECTOR_STORE_URL,
            collection_name=settings.VECTOR_STORE_COLLECTION,
        )
        retriever = Retriever(
            embedder=embedder,
            vector_store=vector_store,
            default_top_k=settings.TOP_K,
        )
        llm = LLMClient(model_name=settings.LLM_MODEL)
        return cls(retriever=retriever, llm_client=llm)

    def ask(
            self,
            query: str,
            top_k: int | None = None,
            filters: dict[str, Any] | None = None,
        ) -> PipelineResponse:
            cleaned_query = query.strip()
            if not cleaned_query:
                raise ValueError("Query cannot be empty.")

            logger.info("Retrieving context for query: %s", cleaned_query)
            retrieved_chunks = self.retriever.retrieve(
                query=cleaned_query,
                top_k=top_k or settings.TOP_K,
                filters=filters,
            )

            context_block = self._format_context(retrieved_chunks)
            user_prompt = build_rag_prompt(query=cleaned_query, context=context_block)

            logger.info("Generating response with %d retrieved chunk(s)", len(retrieved_chunks))
            answer = self.llm_client.generate(
                system_prompt=SYSTEM_PROMPT,
                user_prompt=user_prompt,
            )

            sources = [
                {
                    "text": chunk.text,
                    "metadata": chunk.metadata,
                    "score": getattr(chunk, "score", None),
                }
                for chunk in retrieved_chunks
            ]
            return PipelineResponse(answer=answer, sources=sources, query=cleaned_query)

    @staticmethod
    def _format_context(chunks: list[Any]) -> str:
        if not chunks:
            return "No matching personal career documents were found in the knowledge base."

        formatted_sections: list[str] = []
        for idx, chunk in enumerate(chunks, start=1):
            source = chunk.metadata.get("source", "unknown")
            doc_type = chunk.metadata.get("doc_type", "document")
            formatted_sections.append(
                f"[{idx}] Source: {source} | Type: {doc_type}\n{chunk.text}"
            )
        return "\n\n".join(formatted_sections)