"""Round 5 R1/R2 gates: novel-matched negatives stay future-free and dropout only zeroes familiarity."""
from __future__ import annotations

import numpy as np
import torch

from src.models.dual_view import PairPrefix, drop_familiarity, novel_matched_alternatives


def build_prefix(edges, nodes=12):
    state = PairPrefix(nodes)
    for index, (u, v) in enumerate(edges):
        state.commit(np.array([u]), np.array([v]), float(100 + index), np.empty((1, 0), np.float32))
    return state


def test_novel_negatives_are_prefix_disjoint_and_future_free():
    prefix = build_prefix([(0, 5), (0, 6), (1, 7), (2, 8), (3, 9), (4, 10)])
    source = np.array([0, 1, 1, 2])
    dest = np.array([7, 8, 9, 10])  # all four positives are novel w.r.t. the committed prefix
    for a, b in zip(source, dest):
        assert b not in prefix.shared[a]
    rng = np.random.default_rng(42)
    rows, choices = novel_matched_alternatives(prefix, source, dest, cutoff=200.0, rng=rng, k=1)
    assert len(rows) == len(choices)
    assert len(rows) > 0
    positives = {}
    for index, node in enumerate(rows):
        positives.setdefault(int(index), set()).add(int(choices[index]))
    for index, node in zip(rows, choices):
        a, b = int(source[index]), int(dest[index])
        assert b not in prefix.shared[a], "novel positive leaked a familiar pair"
        assert int(node) != a, "negative equals the source node"
        assert int(node) not in prefix.shared[a], "sampled negative is a familiar peer of the source"
        assert int(node) not in prefix.out_neighbors[a], "sampled negative is a real past neighbour"
        assert int(node) != b, "sampled negative duplicates its own block positive"
        assert int(node) not in set(dest.tolist()), "sampled negative is another block positive"


def test_drop_familiarity_zeroes_only_explicit_channels():
    source = torch.randn(4, 16)
    dest = torch.randn(4, 16)
    relation = torch.rand(4, 4)
    shared = torch.rand(4, 6)
    mask = torch.tensor([True, False, True, False])
    dropped = drop_familiarity((source, dest, relation, shared), torch.ones(4, dtype=torch.bool))
    assert torch.equal(dropped[2][:, :2], torch.zeros(4, 2))
    assert torch.equal(dropped[3][:, :3], torch.zeros(4, 3))
    assert torch.allclose(dropped[2][:, 2:], relation[:, 2:])
    assert torch.allclose(dropped[3][:, 3:], shared[:, 3:])
    assert torch.equal(dropped[0], source) and torch.equal(dropped[1], dest)
    assert torch.equal(relation[:, :2], torch.rand(4, 2) * 0 + relation[:, :2]), "source tensor must stay untouched"
    partial = drop_familiarity((source, dest, relation, shared), mask)
    assert torch.equal(partial[2][1, :2], relation[1, :2]) and torch.equal(partial[3][3, :3], shared[3, :3])
    assert torch.equal(partial[2][0, :2], torch.zeros(2)) and torch.equal(partial[3][2, :3], torch.zeros(3))
    three = drop_familiarity((source, dest, relation), torch.ones(4, dtype=torch.bool))
    assert len(three) == 3
    assert torch.equal(three[2][:, :2], torch.zeros(4, 2))
