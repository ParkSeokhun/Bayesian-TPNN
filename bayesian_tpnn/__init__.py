"""Bayesian-TPNN: Bayesian tensor-product neural networks for functional ANOVA models."""
from .estimator import BayesianTPNNClassifier, BayesianTPNNRegressor, default_config

__version__ = "0.1.0"
__all__ = ["BayesianTPNNRegressor", "BayesianTPNNClassifier", "default_config"]
