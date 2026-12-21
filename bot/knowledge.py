"""STORE: the pages of each website in one Qdrant collection, filled and searched through LangChain.

Every search is limited to one website by the server, so one business's bot cannot answer from another's pages.
"""
import os
import uuid
from functools import lru_cache
from pathlib import Path
from threading import Lock

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")  # the newer downloader stalled on a slow connection
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_qdrant import FastEmbedSparse, QdrantVectorStore, RetrievalMode
from langchain_text_splitters import RecursiveCharacterTextSplitter
from qdrant_client import QdrantClient, models

from bot.crawl import Page

COLLECTION = "websites"
MODEL = "BAAI/bge-small-en-v1.5"
DIMENSIONS = 384
QUESTION_PREFIX = "Represent this sentence for searching relevant passages: "  # this model expects it
MAX_PIECES = 120  # keeps learning a big website quick
MODELS = Path("/tmp/models") if os.getenv("VERCEL") else Path(__file__).parent.parent / "data" / "models"


class BgeEmbeddings(Embeddings):
    """Runs the small open embedding model on the CPU, so it uses no API quota."""

    def __init__(self):
        from fastembed import TextEmbedding

        self.model = TextEmbedding(MODEL, cache_dir=str(MODELS))

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [vector.tolist() for vector in self.model.embed(texts, batch_size=8)]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([QUESTION_PREFIX + text])[0]


@lru_cache(maxsize=1)
def client() -> QdrantClient:
    """A Qdrant server if QDRANT_URL is set. Otherwise Qdrant runs in memory and forgets on restart."""
    if url := os.getenv("QDRANT_URL"):
        return QdrantClient(url=url, api_key=os.getenv("QDRANT_API_KEY"), timeout=30)
    return QdrantClient(":memory:")


def only(site: str) -> models.Filter:
    return models.Filter(must=[models.FieldCondition(key="metadata.site", match=models.MatchValue(value=site))])


class Knowledge:
    def __init__(self, qdrant: QdrantClient | None = None, dense: Embeddings | None = None, sparse=None):
        self.qdrant = qdrant or client()
        self.lock = Lock()  # Qdrant's in-memory mode is not made for several threads
        if not self.qdrant.collection_exists(COLLECTION):
            self.qdrant.create_collection(
                COLLECTION,
                vectors_config={"meaning": models.VectorParams(size=DIMENSIONS, distance=models.Distance.COSINE)},
                sparse_vectors_config={"words": models.SparseVectorParams(modifier=models.Modifier.IDF)},
            )
            if os.getenv("QDRANT_URL"):  # a server needs an index to filter by website
                self.qdrant.create_payload_index(COLLECTION, "metadata.site", models.PayloadSchemaType.KEYWORD)
        self.store = QdrantVectorStore(
            client=self.qdrant,
            collection_name=COLLECTION,
            embedding=dense or BgeEmbeddings(),
            sparse_embedding=sparse or FastEmbedSparse("Qdrant/bm25", cache_dir=str(MODELS)),
            retrieval_mode=RetrievalMode.HYBRID,
            vector_name="meaning",
            sparse_vector_name="words",
        )

    def learn(self, site: str, pages: list[Page]) -> int:
        """Replace everything known about a website. Returns the number of pieces."""
        splitter = RecursiveCharacterTextSplitter(chunk_size=900, chunk_overlap=120)
        pieces = [
            Document(page_content=f"{page.title}\n{part}", metadata={"site": site, "url": page.url, "title": page.title})
            for page in pages
            for part in splitter.split_text(page.text)
        ][:MAX_PIECES]
        self.forget(site)
        with self.lock:
            self.store.add_documents(pieces, ids=[str(uuid.uuid4()) for _ in pieces])
        return len(pieces)

    def forget(self, site: str) -> None:
        with self.lock:
            self.qdrant.delete(COLLECTION, points_selector=models.FilterSelector(filter=only(site)))

    def search(self, site: str, question: str, limit: int = 5) -> list[Document]:
        with self.lock:
            return self.store.similarity_search(question, k=limit, filter=only(site))
