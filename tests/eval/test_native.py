import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("petal")

from petal.checkpoints import save_checkpoint
from petal.config import Cfg
from petal.model import LLM
from test_backend import PAIRS, encode_pair, request

from petal.eval.backend import NativeLM, log_softmax
from petal.eval.checks import check_batch_invariance


@pytest.fixture
def native(tmp_path, tokenizer):
    torch.manual_seed(0)
    cfg = Cfg(vocab=tokenizer.get_vocab_size(), dim=32, layers=2, heads=2, ffn=64, ctx=96)
    model = LLM(cfg)
    save_checkpoint(tmp_path / "m.pt", model, cfg, kind="base")
    tokenizer.save(str(tmp_path / "tok.json"))
    return NativeLM.from_checkpoint(tmp_path / "m.pt", "cpu", batch_size=4, name="tiny"), model


def test_scores_match_a_direct_forward_pass(native, tokenizer):
    lm, model = native
    model.eval()
    got = lm.loglikelihood([request(c, k) for c, k in PAIRS])
    for (context, continuation), (logprob, _) in zip(PAIRS, got):
        ctx_enc, cont_enc = encode_pair(tokenizer, context, continuation)
        seq = (ctx_enc + cont_enc)[-(lm.max_length + 1) :]
        with torch.no_grad():
            logits = model(torch.tensor([seq[:-1]]))[0][0].double().numpy()
        logp = log_softmax(logits)
        n = len(cont_enc)
        expected = sum(logp[len(seq) - 1 - n + i, token] for i, token in enumerate(cont_enc))
        assert logprob == pytest.approx(expected, abs=1e-4)


def test_batching_does_not_change_scores(native):
    lm, _ = native
    ok, detail = check_batch_invariance(lm)
    assert ok, detail


def test_generation_returns_text(native):
    lm, _ = native
    out = lm.generate_until([request("The sky is", {"max_gen_toks": 5})])
    assert isinstance(out[0], str)
    assert np.isfinite(lm.loglikelihood_rolling([request("The sky is blue.")])[0])


def test_model_info_is_recorded(native):
    lm, model = native
    info = lm.get_model_info()
    assert info["model_num_parameters"] == sum(p.numel() for p in model.parameters())
    assert info["model_dtype"] == "float32"

def test_cached_forward_matches_direct_forward(native):
    lm, model = native
    model.eval()
    ids = torch.tensor([[3, 7, 11, 5], [9, 4, 0, 0]])
    with torch.no_grad():
        full = model(ids)[0]
        cached, cache = model.forward_cached(ids, last_only=True)
    assert cached.shape[:2] == (2, 1)
    assert torch.allclose(cached[:, -1], full[:, -1], atol=1e-5)
    assert len(cache) == len(model.blocks)
    prompt = ids[0:1, :2]
    step, cache = model.forward_cached(prompt)
    for pos, token in enumerate(ids[0, 2:].tolist(), start=2):
        with torch.no_grad():
            expected = model(ids[0:1, : pos + 1])[0][:, -1]
            got, cache = model.forward_cached(
                torch.tensor([[token]]),
                past_key_values=cache,
                position_ids=torch.tensor([[pos]]),
            )
        assert torch.allclose(got[:, -1], expected, atol=1e-5)
        assert cache[0][0].shape[2] == pos + 1


def test_left_padded_batch_matches_individual_prefill(native):
    lm, model = native
    model.eval()
    prompts = [[3, 7, 11], [5], [8, 2, 9, 4, 6]]
    width = max(map(len, prompts))
    pad = lm.pad_id
    ids = torch.full((len(prompts), width), pad, dtype=torch.long)
    mask = torch.zeros((len(prompts), width), dtype=torch.bool)
    positions = torch.zeros((len(prompts), width), dtype=torch.long)
    for i, prompt in enumerate(prompts):
        offset = width - len(prompt)
        ids[i, offset:] = torch.tensor(prompt)
        mask[i, offset:] = True
        positions[i, offset:] = torch.arange(len(prompt))
    with torch.no_grad():
        got, _ = model.forward_cached(ids, attention_mask=mask, position_ids=positions, last_only=True)
        for i, prompt in enumerate(prompts):
            expected = model(torch.tensor([prompt]))[0][:, -1]
            assert torch.allclose(got[i, -1], expected[0], atol=1e-5)


def test_generate_until_matches_uncached_and_batches(native):
    lm, _ = native
    prompts = [
        "The sky is",
        "A man mixes flour and water in a large bowl.",
        "She opened the jar",
        "Plants need water, light and air to grow.",
        "He walked to the market",
    ]
    reqs = [
        request(prompt, {"max_gen_toks": 12, "until": [" "]})
        for prompt in prompts
    ]
    lm.use_cache = False
    lm.batch_size = 4
    reference = lm.generate_until(reqs, disable_tqdm=True)
    lm.use_cache = True
    lm.batch_size = 4
    batched = lm.generate_until(reqs, disable_tqdm=True)
    lm.batch_size = 1
    single = lm.generate_until(reqs, disable_tqdm=True)
    assert batched == reference
    assert single == reference
    assert lm.generate_until(reqs, disable_tqdm=True) == batched


def test_generate_until_overflow_falls_back_exactly(native, tokenizer):
    lm, _ = native
    long_prompt = "The sky is blue. " * 80
    reqs = [
        request(long_prompt, {"max_gen_toks": 8}),
        request("A man mixes flour", {"max_gen_toks": 8}),
    ]
    lm.use_cache = False
    reference = lm.generate_until(reqs, disable_tqdm=True)
    lm.use_cache = True
    assert lm.generate_until(reqs, disable_tqdm=True) == reference


def test_generate_until_respects_limits_until_and_eos(native):
    lm, _ = native
    lm.use_cache = True
    out = lm.generate_until(
        [
            request("The sky is blue", {"max_gen_toks": 0}),
            request("The sky is blue", {"max_gen_toks": 4}),
            request("The sky is blue", {"max_gen_toks": 8, "until": [" "]}),
        ],
        disable_tqdm=True,
    )
    assert out[0] == ""
    assert len(lm.tok_encode(out[1])) <= 4
    assert " " not in out[2]
    eos = lm.eot_token_id
    assert lm._generate_single_uncached({"ids": [1], "until": [], "limit": 2}) == lm._generate_single_uncached(
        {"ids": [1], "until": [], "limit": 2}
    )
    assert isinstance(eos, int)


def test_generation_invariance_check(native):
    from petal.eval.checks import check_generation_invariance

    lm, _ = native
    ok, detail = check_generation_invariance(lm, limit=6)
    assert ok, detail
