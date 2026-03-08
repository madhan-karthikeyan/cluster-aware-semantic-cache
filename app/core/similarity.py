import numpy as np


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two vectors.

    Assumes both vectors are already L2-normalized, so the cosine similarity
    reduces to a simple dot product.

    Args:
        a: First embedding vector (1-D).
        b: Second embedding vector (1-D).

    Returns:
        Cosine similarity score in [-1, 1].
    """
    return float(np.dot(a, b))


def cosine_similarity_batch(query: np.ndarray, candidates: np.ndarray) -> np.ndarray:
    """Compute cosine similarity between a query and multiple candidate vectors.

    Assumes all vectors are L2-normalized.

    Args:
        query: Query embedding of shape (dim,).
        candidates: Candidate embeddings of shape (n, dim).

    Returns:
        Array of similarity scores of shape (n,).
    """
    return candidates @ query
