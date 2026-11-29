"""Neural network learners built on torch.

These need ``prolearn[torch]``. torch is imported when a model is first
trained, so the module itself imports without it.
"""

from prolearn.nn._mlp import TorchMLPClassifier

__all__ = ["TorchMLPClassifier"]
