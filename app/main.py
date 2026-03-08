import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.routes import router, set_query_service
from app.services.query_service import QueryService

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(application: FastAPI):
    """Startup/shutdown lifecycle for the FastAPI application."""
    logger.info("Starting up: initializing QueryService...")
    service = QueryService()
    service.initialize()
    set_query_service(service)
    logger.info("QueryService ready. Application is live.")
    yield
    logger.info("Shutting down application.")


app = FastAPI(
    title="Cluster-Aware Semantic Cache",
    description=(
        "Semantic search over the 20 Newsgroups dataset with "
        "GMM-based fuzzy clustering and a cluster-aware semantic cache."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.include_router(router)


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {"status": "ok"}
