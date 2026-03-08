import logging
from typing import List, Tuple

import faiss
import numpy as np

logger = logging.getLogger(__name__)


class VectorStore:
    """FAISS-based vector store for fast similarity search over document embeddings."""

    def __init__(self, dimension: int):
        """
        Args:
            dimension: Dimensionality of the embedding vectors.
        """
        self.dimension = dimension
        self.index = faiss.IndexFlatIP(dimension)  # inner product on normalized vectors = cosine
        self.documents: List[str] = []
        self.labels: List[str] = []

    def build(self, embeddings: np.ndarray, documents: List[str], labels: List[str]) -> None:
        """Build the FAISS index from document embeddings.

        Args:
            embeddings: Normalized embedding matrix of shape (n, dim).
            documents: List of document texts.
            labels: List of category labels corresponding to each document.
        """
        if embeddings.shape[1] != self.dimension:
            raise ValueError(
                f"Embedding dimension {embeddings.shape[1]} does not match "
                f"index dimension {self.dimension}"
            )

        self.documents = documents
        self.labels = labels

        embeddings_contiguous = np.ascontiguousarray(embeddings, dtype=np.float32)
        self.index.add(embeddings_contiguous)

        logger.info(
            "FAISS index built with %d vectors of dimension %d",
            self.index.ntotal,
            self.dimension,
        )

    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> List[Tuple[str, str, float]]:
        """Search for the top-k most similar documents.

        Args:
            query_embedding: 1-D normalized query embedding.
            top_k: Number of results to return.

        Returns:
            List of (document_text, category_label, similarity_score) tuples.
        """
        query_2d = np.ascontiguousarray(
            query_embedding.reshape(1, -1), dtype=np.float32
        )
        scores, indices = self.index.search(query_2d, top_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            results.append((self.documents[idx], self.labels[idx], float(score)))

        return results
