"""Neural network learners built on torch.

These need ``prolearn[torch]``. torch is imported when a model is first
trained, so the module itself imports without it.
"""

from prolearn.nn._gru import TorchGRUClassifier
from prolearn.nn._mlp import TorchMLPClassifier, TorchMLPRegressor
from prolearn.nn._transformer import TorchTransformerClassifier

__all__ = [
    "TorchGRUClassifier",
    "TorchMLPClassifier",
    "TorchMLPRegressor",
    "TorchTransformerClassifier",
]
