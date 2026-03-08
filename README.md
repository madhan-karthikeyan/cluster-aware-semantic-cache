# Cluster-Aware Semantic Cache

A semantic search system over the 20 Newsgroups dataset that uses Gaussian Mixture Model (GMM) fuzzy clustering to build a cluster-aware semantic cache, reducing redundant vector searches for semantically similar queries.

## Architecture

```
query
  -> embedding (all-MiniLM-L6-v2)
  -> cluster prediction (GMM)
  -> semantic cache lookup (within predicted cluster)
  -> if miss: FAISS vector search
  -> cache insertion
  -> return results
```

The cache is partitioned by cluster ID so that only queries in the same semantic region are compared, keeping lookup cost low even as the cache grows.

## Project Structure

```
app/
  main.py                  # FastAPI application with lifespan startup
  api/
    routes.py              # API endpoint handlers
    schemas.py             # Pydantic request/response models
  cache/
    cache_entry.py         # CacheEntry dataclass
    semantic_cache.py       # Cluster-aware semantic cache
  core/
    embeddings.py          # SentenceTransformer wrapper
    clustering.py          # Gaussian Mixture Model clustering
    vector_store.py        # FAISS index wrapper
    similarity.py          # Cosine similarity utilities
    loader.py              # 20 Newsgroups dataset loader and cleaner
  services/
    query_service.py       # Query pipeline orchestrator
  data/
    20_newsgroups/         # Dataset (20 category folders)
```
## Full System Diagram

```
             ┌───────────────────────┐
             │       User Query      │
             └──────────┬────────────┘
                        │
                        ▼
               ┌─────────────────┐
               │   Embedding     │
               │  Transformer    │
               └────────┬────────┘
                        │
                        ▼
               ┌─────────────────┐
               │   GMM Cluster   │
               └────────┬────────┘
                        │
                        ▼
              ┌───────────────────┐
              │  Semantic Cache   │
              │ (cluster buckets) │
              └────────┬──────────┘
                       │
         hit           │          miss
       ┌───────┐       │       ┌───────────┐
       │return │       │       │   FAISS   │
       │cache  │       │       │  search   │
       └───────┘       │       └─────┬─────┘
                       │             │
                       ▼             ▼
                    response     cache insert
```

## Components

### Dataset Processing (`core/loader.py`)

Loads the 20 Newsgroups dataset directly from `app/data/20_newsgroups/`. Each subfolder is a category, each file is a document. Cleaning steps:

- Remove email headers (everything before the first blank line)
- Remove quoted replies (lines starting with `>`)
- Convert to lowercase
- Remove URLs and email addresses
- Remove numbers and punctuation
- Normalize whitespace
- Filter out documents with fewer than 10 words or low alphabetic ratio

### Embeddings (`core/embeddings.py`)

Uses `sentence-transformers/all-MiniLM-L6-v2` (384-dimensional embeddings). All embeddings are L2-normalized before use so that dot product equals cosine similarity.

### Fuzzy Clustering (`core/clustering.py`)

Gaussian Mixture Model with diagonal covariance, 20 components (one per newsgroup category). Stores soft membership probabilities for each document. For a new query, predicts the dominant cluster using `predict_single()`.

### Vector Store (`core/vector_store.py`)

FAISS `IndexFlatIP` (inner product on normalized vectors = cosine similarity). Supports top-k search returning documents with their category labels and scores.

### Semantic Cache (`cache/semantic_cache.py`)

Cache structure: `cluster_id -> list[CacheEntry]`

Lookup algorithm:
1. Get all cached entries for the query's dominant cluster.
2. Compute cosine similarity against each cached query embedding.
3. If the best match exceeds the threshold (default 0.80), return the cached result.
4. Otherwise, report a cache miss.

### Query Pipeline (`services/query_service.py`)

Orchestrates the full flow: embed query, predict cluster, cache lookup, FAISS search on miss, cache insert, return results.

## API Endpoints

### `POST /query`

```json
{
  "query": "space shuttle NASA launch"
}
```

Response:

```json
{
  "query": "space shuttle NASA launch",
  "cache_hit": false,
  "matched_query": null,
  "similarity_score": null,
  "dominant_cluster": 7,
  "results": [
    {
      "document": "...",
      "category": "sci.space",
      "score": 0.604
    }
  ]
}
```

### `GET /cache/stats`

```json
{
  "total_entries": 1,
  "hit_count": 2,
  "miss_count": 1,
  "hit_rate": 0.6667
}
```

### `DELETE /cache`

Clears all cached entries and resets counters.

### `GET /health`

Returns `{"status": "ok"}`.

## Running Locally

### Prerequisites

- Python 3.10+
- The 20 Newsgroups dataset in `app/data/20_newsgroups/`

### Setup

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Start the server

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

On startup, the application loads the dataset, generates embeddings for all documents, fits the GMM clustering model, and builds the FAISS index. This takes 1-2 minutes depending on hardware.

## Running with Docker

```bash
docker build -t semantic-cache .
docker run -p 8000:8000 semantic-cache
```

The Dockerfile uses `python:3.10-slim`, installs dependencies, copies the project, and runs uvicorn.

## Dependencies

| Package | Purpose |
|---------|---------|
| fastapi | REST API framework |
| uvicorn | ASGI server |
| sentence-transformers | Embedding model |
| scikit-learn | Gaussian Mixture Model |
| faiss-cpu | Vector similarity search |
| numpy | Numerical operations |
| pydantic | Data validation |
| tqdm | Progress bars |
