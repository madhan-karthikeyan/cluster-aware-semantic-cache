import logging
from typing import List

import numpy as np
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


class EmbeddingModel:
    """Wrapper around SentenceTransformer for generating and normalizing embeddings."""

    def __init__(self, model_name: str = MODEL_NAME):
        logger.info("Loading embedding model: %s", model_name)
        self.model = SentenceTransformer(model_name)
        dim = self.model.get_sentence_embedding_dimension()
        assert dim is not None, "Model did not return an embedding dimension"
        self.dimension: int = dim
        logger.info("Model loaded. Embedding dimension: %d", self.dimension)

    def encode(self, texts: List[str], batch_size: int = 64, show_progress: bool = True) -> np.ndarray:
        """Generate embeddings for a list of texts.

        Args:
            texts: Documents or queries to embed.
            batch_size: Encoding batch size.
            show_progress: Whether to show a progress bar.

        Returns:
            Normalized embedding matrix of shape (n_texts, dimension).
        """
        logger.info("Encoding %d texts", len(texts))
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
        )
        embeddings = self._normalize(embeddings)
        logger.info("Encoding complete. Shape: %s", embeddings.shape)
        return embeddings

    def encode_query(self, query: str) -> np.ndarray:
        """Encode a single query string and return its normalized embedding.

        Args:
            query: The query text.

        Returns:
            Normalized 1-D embedding vector.
        """
        embedding = self.model.encode([query], convert_to_numpy=True)
        embedding = self._normalize(embedding)
        return embedding[0]

    @staticmethod
    def _normalize(embeddings: np.ndarray) -> np.ndarray:
        """L2-normalize embedding vectors."""
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-12)
        return embeddings / norms
