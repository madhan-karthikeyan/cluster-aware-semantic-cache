import logging
from typing import Tuple

import numpy as np
from sklearn.mixture import GaussianMixture

logger = logging.getLogger(__name__)


class ClusteringModel:
    """Gaussian Mixture Model for soft (fuzzy) clustering of document embeddings."""

    def __init__(self, n_clusters: int = 20, random_state: int = 42):
        """
        Args:
            n_clusters: Number of mixture components (clusters).
            random_state: Random seed for reproducibility.
        """
        self.n_clusters = n_clusters
        self.model = GaussianMixture(
            n_components=n_clusters,
            covariance_type="diag",
            random_state=random_state,
            max_iter=200,
            n_init=3,
            verbose=0,
        )
        self._is_fitted = False

    def fit(self, embeddings: np.ndarray) -> "ClusteringModel":
        """Fit the GMM on document embeddings.

        Args:
            embeddings: Normalized embedding matrix of shape (n_docs, dim).

        Returns:
            self
        """
        logger.info(
            "Fitting GMM with %d components on %d embeddings",
            self.n_clusters,
            embeddings.shape[0],
        )
        self.model.fit(embeddings)
        self._is_fitted = True
        logger.info("GMM fitting complete.")
        return self

    def predict_proba(self, embeddings: np.ndarray) -> np.ndarray:
        """Return soft cluster membership probabilities.

        Args:
            embeddings: Embedding matrix of shape (n, dim).

        Returns:
            Probability matrix of shape (n, n_clusters).
        """
        self._check_fitted()
        return self.model.predict_proba(embeddings)

    def predict(self, embeddings: np.ndarray) -> np.ndarray:
        """Return hard cluster assignments (dominant cluster).

        Args:
            embeddings: Embedding matrix of shape (n, dim).

        Returns:
            Array of cluster IDs of shape (n,).
        """
        self._check_fitted()
        return self.model.predict(embeddings)

    def predict_single(self, embedding: np.ndarray) -> Tuple[int, np.ndarray]:
        """Predict the dominant cluster for a single embedding.

        Args:
            embedding: 1-D embedding vector.

        Returns:
            Tuple of (dominant_cluster_id, probability_vector).
        """
        self._check_fitted()
        embedding_2d = embedding.reshape(1, -1)
        proba = self.model.predict_proba(embedding_2d)[0]
        dominant_cluster = int(np.argmax(proba))
        return dominant_cluster, proba

    def _check_fitted(self) -> None:
        if not self._is_fitted:
            raise RuntimeError("ClusteringModel has not been fitted yet. Call fit() first.")
