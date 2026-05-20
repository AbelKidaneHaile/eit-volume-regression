"""
pipeline_builder.py
===================
Factory for building sklearn ``Pipeline`` objects that combine a
preprocessing / dimensionality-reduction step with a regressor.

Supported feature spaces
------------------------
``raw_voltage``
    StandardScaler → regressor.  No dimensionality reduction.

``lda_<k>``
    StandardScaler → LDAVolumeTransformer(k) → StandardScaler → regressor.

``pca_<k>``
    StandardScaler → PCA(k) → StandardScaler → regressor.

``random_subset``
    StandardScaler → RandomSubsetSelector(32) → StandardScaler → regressor.
"""

from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config_loader import FAIR_N_FEATURES, RANDOM_STATE, volume_to_class
from src.transformers import LDAVolumeTransformer, RandomSubsetSelector


def make_feature_pipeline(
    feature_space: str,
    regressor,
    n_lda_components: int = 2,
    n_pca_components: int = 32,
    random_subset_seed: int = RANDOM_STATE,
) -> Pipeline:
    """
    Build and return a ``Pipeline`` for the given *feature_space*.

    Parameters
    ----------
    feature_space : str
        One of ``"raw_voltage"``, ``"lda_<k>"``, ``"pca_<k>"``,
        or ``"random_subset"``.
    regressor : sklearn-compatible estimator
        An **unfitted** regressor to use as the final pipeline step.
    n_lda_components : int
        Number of LDA components (used when ``feature_space`` starts with
        ``"lda_"``).
    n_pca_components : int
        Number of PCA components (used when ``feature_space`` starts with
        ``"pca_"``).
    random_subset_seed : int
        RNG seed for :class:`RandomSubsetSelector`.

    Returns
    -------
    sklearn.pipeline.Pipeline
    """
    if feature_space == "raw_voltage":
        return Pipeline([
            ("scaler",    StandardScaler()),
            ("regressor", regressor),
        ])

    if feature_space.startswith("lda_"):
        return Pipeline([
            ("scaler",     StandardScaler()),
            ("lda",        LDAVolumeTransformer(
                n_components=n_lda_components,
                volume_to_class=volume_to_class,
            )),
            ("scaler_lda", StandardScaler()),
            ("regressor",  regressor),
        ])

    if feature_space.startswith("pca_"):
        return Pipeline([
            ("scaler",     StandardScaler()),
            ("pca",        PCA(n_components=n_pca_components, random_state=RANDOM_STATE)),
            ("scaler_pca", StandardScaler()),
            ("regressor",  regressor),
        ])

    if feature_space == "random_subset":
        return Pipeline([
            ("scaler",    StandardScaler()),
            ("selector",  RandomSubsetSelector(
                n_features=FAIR_N_FEATURES,
                random_state=random_subset_seed,
            )),
            ("scaler_sub", StandardScaler()),
            ("regressor",  regressor),
        ])

    raise ValueError(
        f"Unknown feature_space: {feature_space!r}. "
        "Expected one of: 'raw_voltage', 'lda_<k>', 'pca_<k>', 'random_subset'."
    )
