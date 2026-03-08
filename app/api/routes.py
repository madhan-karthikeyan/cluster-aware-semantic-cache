import logging

from fastapi import APIRouter, HTTPException

from app.api.schemas import (
    CacheClearResponse,
    CacheStatsResponse,
    QueryRequest,
    QueryResponse,
)

logger = logging.getLogger(__name__)

router = APIRouter()

# The query service instance is injected at startup via set_query_service().
_query_service = None


def set_query_service(service) -> None:
    """Set the shared QueryService instance for route handlers."""
    global _query_service
    _query_service = service


def _get_service():
    if _query_service is None:
        raise HTTPException(status_code=503, detail="Service not initialized yet.")
    return _query_service


@router.post("/query", response_model=QueryResponse)
async def search_query(request: QueryRequest):
    """Execute a semantic search query with cluster-aware caching."""
    service = _get_service()
    try:
        result = service.query(request.query)
        return QueryResponse(**result)
    except Exception as e:
        logger.exception("Error processing query: %s", request.query)
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/cache/stats", response_model=CacheStatsResponse)
async def cache_stats():
    """Return cache statistics."""
    service = _get_service()
    return CacheStatsResponse(**service.get_cache_stats())


@router.delete("/cache", response_model=CacheClearResponse)
async def clear_cache():
    """Clear the semantic cache."""
    service = _get_service()
    service.clear_cache()
    return CacheClearResponse()
