import random
from contextlib import nullcontext

import numpy as np
import pytest
import torch

from petal import sft
from petal.config import Cfg
from petal.identity import identity_pairs
from petal.model import LLM
from petal.seeding import seed_all


def example(supervised, length=None):
    n = supervised if length is None else length
    return (list(range(n)), [True] * supervised + [False] * (n - supervised))


def test_seed_all_reproduces_python_numpy_and_torch():
    seed_all(7)
    first = (random.random(), float(np.random.rand()), torch.rand(1).item())
    seed_all(7)
    second = (random.random(), float(np.random.rand()), torch.rand(1).item())
    assert first == second
    seed_all(8)
    assert (random.random(), float(np.random.rand()), torch.rand(1).item()) != first


def test_identity_pairs_use_the_configured_version(monkeypatch):
    from petal import identity

    monkeypatch.setattr(identity.config, "MODEL_VERSION", "1.1")
    pairs = identity_pairs(150, repeat=40)
    answers = [answer for question, answer in pairs if question == "Who are you?"]
    assert any("Petal 1.1 150M" in answer for answer in answers)
    assert not any("Petal 1 150M" in answer for answer in answers)
    explicit = identity_pairs(150, repeat=40, seed=1, version="2")
    explicit_answers = [answer for question, answer in explicit if question == "Who are you?"]
    assert any("Petal 2 150M" in answer for answer in explicit_answers)


def test_adamw_param_groups_decay_only_matrices_and_embeddings():
    model = LLM(Cfg(vocab=32, dim=16, layers=1, heads=2, ffn=32, ctx=8))
    groups = sft.adamw_param_groups(model, 0.01)
    assert groups[0]["weight_decay"] == 0.01
    assert groups[1]["weight_decay"] == 0.0
    assert groups[0]["params"] and groups[1]["params"]
    assert all(p.dim() >= 2 for p in groups[0]["params"])
    assert all(p.dim() < 2 for p in groups[1]["params"])
    assert {id(p) for group in groups for p in group["params"]} == {
        id(p) for p in model.parameters()
    }


@pytest.mark.parametrize("value", [-0.1, 1.0, 1.2])
def test_validate_share_rejects_invalid_shares(value):
    with pytest.raises(SystemExit):
        sft.validate_share("--replay", value)


def test_cap_share_tagged_holds_token_share_and_keeps_labels():
    base = [example(10) for _ in range(10)]
    extras = [("a", example(10)) for _ in range(10)] + [("b", example(5)) for _ in range(10)]
    kept = sft.cap_share_tagged(sft.supervised_tokens(base), extras, 0.25, seed=3)
    base_tokens = sft.supervised_tokens(base)
    extra_tokens = sum(sum(mask) for _, (_, mask) in kept)
    share = extra_tokens / (base_tokens + extra_tokens)
    assert 0 < len(kept) < len(extras)
    assert share <= 0.25
    assert share > 0.2
    assert {name for name, _ in kept} <= {"a", "b"}
    assert kept == sft.cap_share_tagged(sft.supervised_tokens(base), extras, 0.25, seed=3)


def test_evaluate_items_weights_validation_by_supervised_tokens():
    torch.manual_seed(0)
    model = LLM(Cfg(vocab=32, dim=16, layers=1, heads=2, ffn=32, ctx=16))
    items = [
        ([1, 2, 3, 4, 5, 6], [False, False, True, True, True, True]),
        ([7, 8, 9], [False, True, True]),
    ]
    make_batch = lambda batch: sft.batch_tensors(batch, 0, "cpu")
    bs1 = sft.evaluate_items(model, items, 1, make_batch, nullcontext())
    bs2 = sft.evaluate_items(model, items, 2, make_batch, nullcontext())
    assert abs(bs1 - bs2) < 1e-6

    model.eval()
    losses, counts = [], []
    with torch.no_grad():
        for item in items:
            x, y = make_batch([item])
            losses.append(model(x, y)[1].item())
            counts.append(int((y != -100).sum().item()))
    weighted = sum(loss * count for loss, count in zip(losses, counts)) / sum(counts)
    assert abs(bs1 - weighted) < 1e-6
    assert abs(bs1 - sum(losses) / len(losses)) > 1e-6
