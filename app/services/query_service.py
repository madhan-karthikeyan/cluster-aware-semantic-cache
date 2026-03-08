import logging
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from app.cache.cache_entry import CacheEntry
from app.cache.semantic_cache import SemanticCache
from app.core.clustering import ClusteringModel
from app.core.embeddings import EmbeddingModel
from app.core.loader import Loader
from app.core.vector_store import VectorStore

logger = logging.getLogger(__name__)

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "20_newsgroups")


class QueryService:
    """Orchestrates the full query pipeline:
    query -> embedding -> cluster prediction -> cache lookup -> FAISS search -> cache insert.
    """

    def __init__(
        self,
        data_dir: str = DATA_DIR,
        n_clusters: int = 20,
        similarity_threshold: float = 0.80,
        top_k: int = 5,
    ):
        self.data_dir = data_dir
        self.n_clusters = n_clusters
        self.top_k = top_k

        self.embedding_model = EmbeddingModel()
        self.clustering_model = ClusteringModel(n_clusters=n_clusters)
        self.vector_store = VectorStore(dimension=self.embedding_model.dimension)
        self.cache = SemanticCache(similarity_threshold=similarity_threshold)

        self._initialized = False

    def initialize(self) -> None:
        """Load dataset, build embeddings, fit clustering, and build FAISS index."""
        if self._initialized:
            logger.info("QueryService already initialized, skipping.")
            return

        logger.info("Initializing QueryService...")

        # 1. Load and clean dataset
        loader = Loader(min_words=10)
        documents, labels = loader.load_dataset(self.data_dir)
        logger.info("Loaded %d documents across categories.", len(documents))

        # 2. Generate embeddings
        embeddings = self.embedding_model.encode(documents, batch_size=128)

        # 3. Fit fuzzy clustering (GMM)
        self.clustering_model.fit(embeddings)

        # 4. Build FAISS index
        self.vector_store.build(embeddings, documents, labels)

        self._initialized = True
        logger.info("QueryService initialization complete.")

    def query(self, query_text: str) -> Dict[str, Any]:
        """Execute the full query pipeline.

        Args:
            query_text: The user's search query.

        Returns:
            Dictionary with query results and metadata.
        """
        if not self._initialized:
            raise RuntimeError("QueryService not initialized. Call initialize() first.")

        # Step 1: Embed query
        query_embedding = self.embedding_model.encode_query(query_text)

        # Step 2: Predict dominant cluster
        dominant_cluster, _ = self.clustering_model.predict_single(query_embedding)

        # Step 3: Cache lookup
        cache_result = self.cache.lookup(query_embedding, dominant_cluster)

        if cache_result is not None:
            entry, similarity_score = cache_result
            return {
                "query": query_text,
                "cache_hit": True,
                "matched_query": entry.query_text,
                "similarity_score": round(similarity_score, 4),
                "dominant_cluster": dominant_cluster,
                "results": entry.result_serializable(),
            }

        # Step 4: Cache miss -> FAISS vector search
        search_results = self.vector_store.search(query_embedding, top_k=self.top_k)

        # Step 5: Insert into cache
        cache_entry = CacheEntry(
            query_text=query_text,
            query_embedding=query_embedding,
            result=search_results,
            cluster_id=dominant_cluster,
        )
        self.cache.insert(cache_entry)

        # Step 6: Return results
        serialized_results = cache_entry.result_serializable()

        return {
            "query": query_text,
            "cache_hit": False,
            "matched_query": None,
            "similarity_score": None,
            "dominant_cluster": dominant_cluster,
            "results": serialized_results,
        }

    def get_cache_stats(self) -> Dict[str, Any]:
        """Return current cache statistics."""
        return self.cache.stats()

    def clear_cache(self) -> None:
        """Clear the semantic cache."""
        self.cache.clear()
