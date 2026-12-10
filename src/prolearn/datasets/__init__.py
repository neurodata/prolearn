"""Simulated data streams.

Each generator returns a stream as flat arrays, one row per sample: inputs
``X``, labels ``y`` and the step ``t`` of each sample, counted from 1. Asked
for futures, it also draws continuations of the stream from chosen
checkpoints, so that a learner's prospective risk can be estimated. The
process's hidden state never leaves the generator.
"""

from prolearn.datasets._synthetic import (
    block_parity_bayes_risk,
    hierarchical_markov_bayes_risk,
    hierarchical_markov_transitions,
    make_bernoulli,
    make_block_parity,
    make_hierarchical_markov,
    make_linear_drift,
    make_periodic,
    make_xor_trunk,
    xor_trunk_bayes_risk,
)

__all__ = [
    "block_parity_bayes_risk",
    "hierarchical_markov_bayes_risk",
    "hierarchical_markov_transitions",
    "make_bernoulli",
    "make_block_parity",
    "make_hierarchical_markov",
    "make_linear_drift",
    "make_periodic",
    "make_xor_trunk",
    "xor_trunk_bayes_risk",
]
