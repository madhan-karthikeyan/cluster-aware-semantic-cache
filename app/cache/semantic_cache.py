import logging
from collections import defaultdict
from typing import List, Optional, Tuple

import numpy as np

from app.cache.cache_entry import CacheEntry
from app.core.similarity import cosine_similarity

logger = logging.getLogger(__name__)


class SemanticCache:
    """Cluster-aware semantic cache.

    Organizes cached queries by their dominant cluster, enabling efficient
    lookup by only comparing against queries in the same cluster.
    """

    def __init__(self, similarity_threshold: float = 0.80):
        """
        Args:
            similarity_threshold: Minimum cosine similarity to count as a cache hit.
        """
        self.similarity_threshold = similarity_threshold

        # cluster_id -> list of CacheEntry
        self._cache: dict[int, List[CacheEntry]] = defaultdict(list)

        self.hit_count: int = 0
        self.miss_count: int = 0

    def lookup(
        self, query_embedding: np.ndarray, cluster_id: int
    ) -> Optional[Tuple[CacheEntry, float]]:
        """Search the cache for a semantically similar query in the given cluster.

        Args:
            query_embedding: Normalized embedding of the incoming query.
            cluster_id: Dominant cluster predicted for the query.

        Returns:
            Tuple of (matched CacheEntry, similarity_score) if hit, else None.
        """
        cluster_entries = self._cache.get(cluster_id, [])

        if not cluster_entries:
            self.miss_count += 1
            return None

        best_entry: Optional[CacheEntry] = None
        best_score: float = -1.0

        for entry in cluster_entries:
            score = cosine_similarity(query_embedding, entry.query_embedding)
            if score > best_score:
                best_score = score
                best_entry = entry

        if best_score >= self.similarity_threshold and best_entry is not None:
            self.hit_count += 1
            logger.debug(
                "Cache HIT (cluster=%d, score=%.4f, query='%s')",
                cluster_id,
                best_score,
                best_entry.query_text[:60],
            )
            return best_entry, best_score

        self.miss_count += 1
        return None

    def insert(self, entry: CacheEntry) -> None:
        """Insert a new entry into the cache.

        Args:
            entry: The CacheEntry to store.
        """
        self._cache[entry.cluster_id].append(entry)
        logger.debug(
            "Cache INSERT (cluster=%d, query='%s')",
            entry.cluster_id,
            entry.query_text[:60],
        )

    def clear(self) -> None:
        """Clear all cache entries and reset counters."""
        self._cache.clear()
        self.hit_count = 0
        self.miss_count = 0
        logger.info("Cache cleared.")

    @property
    def total_entries(self) -> int:
        """Total number of cached entries across all clusters."""
        return sum(len(entries) for entries in self._cache.values())

    @property
    def total_queries(self) -> int:
        """Total number of queries processed (hits + misses)."""
        return self.hit_count + self.miss_count

    @property
    def hit_rate(self) -> float:
        """Fraction of queries that were cache hits."""
        total = self.total_queries
        if total == 0:
            return 0.0
        return self.hit_count / total

    def stats(self) -> dict:
        """Return cache statistics as a dictionary."""
        return {
            "total_entries": self.total_entries,
            "hit_count": self.hit_count,
            "miss_count": self.miss_count,
            "hit_rate": round(self.hit_rate, 4),
        }
