"""
transformers.py
===============
Custom scikit-learn-compatible transformers used in the EIT pipeline:

    LDAVolumeTransformer
        Wraps ``LinearDiscriminantAnalysis`` so it can operate in a Pipeline
        that receives continuous volume targets.  Class labels are recovered
        from *volume_to_class* at fit time.

    RandomSubsetSelector
        Selects a reproducible random subset of *n_features* columns.
        Used for the Section-D feature-budget-controlled comparison.
"""

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from src.config_loader import RANDOM_STATE, volume_to_class as _default_v2c


# ---------------------------------------------------------------------------
# LDA transformer
# ---------------------------------------------------------------------------

class LDAVolumeTransformer(BaseEstimator, TransformerMixin):
    """
    Supervised dimensionality reduction via LDA.

    Parameters
    ----------
    n_components : int
        Number of discriminant components to retain.
    volume_to_class : dict, optional
        Mapping ``{volume_float: class_int}``.  Defaults to the global
        mapping loaded from ``config/class_volumes.json``.
    """

    def __init__(
        self,
        n_components: int = 2,
        volume_to_class: dict | None = None,
    ):
        self.n_components = n_components
        self.volume_to_class = volume_to_class

    def fit(self, X, y):
        v2c = self.volume_to_class if self.volume_to_class is not None else _default_v2c
        y_class = np.asarray([v2c[float(v)] for v in y], dtype=int)
        self.lda_ = LinearDiscriminantAnalysis(n_components=self.n_components)
        self.lda_.fit(X, y_class)
        return self

    def transform(self, X):
        return self.lda_.transform(X)


# ---------------------------------------------------------------------------
# Random channel selector
# ---------------------------------------------------------------------------

class RandomSubsetSelector(BaseEstimator, TransformerMixin):
    """
    Select a fixed random subset of *n_features* columns.

    The column indices are chosen once during ``fit`` using *random_state*,
    making the selection fully reproducible.

    Parameters
    ----------
    n_features : int
        Number of columns to keep.
    random_state : int
        Seed for the internal ``numpy.random.RandomState``.
    """

    def __init__(self, n_features: int = 32, random_state: int = RANDOM_STATE):
        self.n_features = n_features
        self.random_state = random_state

    def fit(self, X, y=None):
        rng = np.random.RandomState(self.random_state)
        n_available = X.shape[1]
        self.selected_indices_ = rng.choice(
            n_available,
            size=min(self.n_features, n_available),
            replace=False,
        )
        return self

    def transform(self, X):
        return X[:, self.selected_indices_]
