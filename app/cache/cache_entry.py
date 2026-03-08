from dataclasses import dataclass, field
from typing import Any, List, Tuple

import numpy as np


@dataclass
class CacheEntry:
    """A single entry in the semantic cache."""

    query_text: str
    query_embedding: np.ndarray
    result: List[Tuple[str, str, float]]
    cluster_id: int

    def result_serializable(self) -> List[dict]:
        """Return the result in a JSON-serializable format."""
        return [
            {
                "document": doc,
                "category": cat,
                "score": round(score, 4),
            }
            for doc, cat, score in self.result
        ]
