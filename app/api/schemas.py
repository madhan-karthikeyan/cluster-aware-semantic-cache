from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    """Request body for the /query endpoint."""

    query: str = Field(..., min_length=1, description="The search query text.")


class SearchResult(BaseModel):
    """A single search result."""

    document: str
    category: str
    score: float


class QueryResponse(BaseModel):
    """Response body for the /query endpoint."""

    query: str
    cache_hit: bool
    matched_query: Optional[str] = None
    similarity_score: Optional[float] = None
    dominant_cluster: int
    results: List[SearchResult]


class CacheStatsResponse(BaseModel):
    """Response body for the GET /cache/stats endpoint."""

    total_entries: int
    hit_count: int
    miss_count: int
    hit_rate: float


class CacheClearResponse(BaseModel):
    """Response body for the DELETE /cache endpoint."""

    message: str = "Cache cleared successfully."
