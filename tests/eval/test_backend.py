import json
import math
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pytest

from petal.eval.backend import ScoringLM, log_softmax


def request(*args):
    return SimpleNamespace(args=args)


def run_meta(name, suite, protocol=None, **extra):
    from petal.eval import PROTOCOL_VERSION

    return {
        "protocol": PROTOCOL_VERSION if protocol is None else protocol,
        "model": {"name": name},
        "suite": asdict(suite),
        "device": "cpu",
        "lm_eval": "0.4.13",
        "petal_eval": {"commit": "abc", "dirty": False},
        **extra,
    }


PAIRS = [
    ("The sky is", " blue."),
    ("A man mixes flour", " and water."),
    ("", "Hello world."),
    ("Trailing space ", "here."),
    ("She opened the jar", " by tapping the lid."),
]


def encode_pair(tokenizer, context, continuation):
    if context == "":
        cont_enc = tokenizer.encode(continuation).ids
        eos = tokenizer.token_to_id("<eos>")
        if eos != cont_enc[0]:
            return [eos], cont_enc
        return cont_enc[:1], cont_enc[1:]
    n_spaces = len(context) - len(context.rstrip())
    if n_spaces:
        continuation = context[-n_spaces:] + continuation
        context = context[:-n_spaces]
    whole = tokenizer.encode(context + continuation).ids
    ctx_enc = tokenizer.encode(context).ids
    return ctx_enc, whole[len(ctx_enc) :]


@pytest.fixture
def lm(tokenizer):
    vocab = tokenizer.get_vocab_size()

    def logits_fn(seqs, tails):
        return [np.zeros((t, vocab)) for t in tails]

    return ScoringLM(tokenizer, logits_fn, max_length=64, batch_size=4, name="fake")


def test_loglikelihood_matches_hand_computation(lm, tokenizer):
    got = lm.loglikelihood([request(c, k) for c, k in PAIRS], disable_tqdm=True)
    vocab = tokenizer.get_vocab_size()
    for (context, continuation), (logprob, _) in zip(PAIRS, got):
        ctx_enc, cont_enc = encode_pair(tokenizer, context, continuation)
        assert len(ctx_enc) > 0 and len(continuation) > 0
        assert len(cont_enc) <= lm.max_length
        assert logprob == pytest.approx(-len(cont_enc) * math.log(vocab))


def test_loglikelihood_rejects_empty_or_too_long_requests(lm):
    with pytest.raises(ValueError):
        lm._loglikelihood_tokens([(None, [1], [])], disable_tqdm=True)
    with pytest.raises(ValueError):
        lm._loglikelihood_tokens([(None, [1], [2] * 65)], disable_tqdm=True)


def test_log_softmax_is_normalized():
    x = np.array([[1.0, 2.0, 3.0], [-1000.0, 0.0, 1000.0]])
    logp = log_softmax(x)
    assert np.allclose(np.exp(logp).sum(axis=-1), 1.0)


def test_batching_does_not_change_scores(lm):
    reqs = [request(c, k) for c, k in PAIRS]
    lm.batch_size = 1
    single = lm.loglikelihood(reqs, disable_tqdm=True)
    lm.batch_size = 8
    batched = lm.loglikelihood(reqs, disable_tqdm=True)
    assert max(abs(a[0] - b[0]) for a, b in zip(single, batched)) < 1e-9


def test_long_inputs_are_truncated_on_the_left(lm, tokenizer):
    context = "The sky is blue. " * 40
    continuation = " And then everything changed."
    (logprob, _) = lm.loglikelihood([request(context, continuation)], disable_tqdm=True)[0]
    _, cont_enc = encode_pair(tokenizer, context, continuation)
    assert len(tokenizer.encode(context).ids + cont_enc) > lm.max_length + 1
    assert logprob == pytest.approx(-len(cont_enc) * math.log(tokenizer.get_vocab_size()))


def test_rolling_and_generation_run(lm):
    (score,) = lm.loglikelihood_rolling([request("The sky is blue.")], disable_tqdm=True)
    assert np.isfinite(score)
    out = lm.generate_until([request("The sky is", {"max_gen_toks": 5})], disable_tqdm=True)
    assert isinstance(out[0], str)


def test_registry_loads_expected_models():
    from pathlib import Path

    from petal.eval.registry import load_registry, load_suite, native_paths

    registry = load_registry()
    assert "pythia-70m-step143000" in registry
    assert "pythia-160m-step143000" in registry
    smol = registry["SmolLM2-135M"]
    assert smol.kind == "hf"
    assert smol.pretrained == "HuggingFaceTB/SmolLM2-135M"
    assert smol.revision == "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
    assert smol.params == 134_515_008
    assert smol.non_embedding_params == 134_515_008 - 49_152 * 576
    assert smol.max_length is None
    assert "gemma-3-270m" not in registry
    gpt2 = registry["gpt2-small"]
    assert gpt2.kind == "hf"
    assert gpt2.pretrained == "openai-community/gpt2"
    assert gpt2.revision == "607a30d783dfa663caf39e06633721c8d4cfcd7e"
    assert gpt2.params == 124_337_664
    assert gpt2.non_embedding_params == 84_953_088
    assert all(m.pretrained and m.revision for m in registry.values() if m.kind == "hf")
    natives = [m for m in registry.values() if m.kind == "native"]
    assert natives, "no native models registered"
    local = registry["petal-1-150M-local"]
    assert local.sha256 is None
    for m in natives:
        assert m.tokenizer_sha256, f"{m.name} has no tokenizer fingerprint"
        if m.name != local.name:
            assert m.sha256, f"{m.name} has no checkpoint fingerprint"
    petal = registry["petal-1-150M"]
    assert petal.public is True
    assert petal.base is False
    assert registry["petal-1-150M-base"].base is True
    assert petal.params == 152_596_224
    assert petal.non_embedding_params == 127_430_400
    assert petal.tokenizer == "digit32k/tok.json"
    checkpoint, tokenizer = native_paths(petal, base=Path("/data"))
    assert checkpoint == Path("/data/digit32k/150M/petal-1-150M.pt")
    assert tokenizer == Path("/data/digit32k/tok.json")
    suite = load_suite("small_lm")
    assert suite.batch_size == 4
    assert {t.name for t in suite.tasks} >= {"hellaswag", "arc_easy", "piqa"}
    with pytest.raises(SystemExit):
        load_suite("does_not_exist")


def test_unknown_tokens_are_shown_and_colored():
    from petal.eval.registry import Model, load_suite
    from petal.eval.report import markdown_table, model_colors

    suite = load_suite("smoke")
    unknown = Model(
        name="gpt2-small",
        kind="hf",
        family="gpt2-small",
        params=124_337_664,
        non_embedding_params=84_953_088,
        tokens_seen=None,
        pretrained="openai-community/gpt2",
        revision="607a30d783dfa663caf39e06633721c8d4cfcd7e",
    )
    known = Model(
        name="known",
        kind="hf",
        family="ref",
        params=100,
        non_embedding_params=80,
        tokens_seen=1_000_000_000,
    )
    rows = [
        {"model": m, "date": "20260101-000000", "scores": {t.name: (0.5, 0.01) for t in suite.tasks}}
        for m in (unknown, known)
    ]
    table = markdown_table(suite, rows)
    assert "unknown" in table
    assert "gpt2-small" in table
    colors = model_colors(rows)
    assert colors["gpt2-small"] == "#34d399"
    assert colors[unknown.name] != colors[known.name]


def test_plot_scores_handles_all_unknown_tokens(tmp_path):
    from petal.eval.registry import Model, load_suite
    from petal.eval.report import plot_scores

    suite = load_suite("smoke")
    model = Model(
        name="gpt2-small",
        kind="hf",
        family="gpt2-small",
        params=100,
        non_embedding_params=80,
        tokens_seen=None,
        pretrained="openai-community/gpt2",
        revision="abc",
    )
    rows = [
        {
            "model": model,
            "date": "20260101-000000",
            "scores": {t.name: (0.5, 0.01) for t in suite.tasks},
            "vectors": {},
        }
    ]
    out = tmp_path / "tokens.png"
    assert plot_scores(suite, rows, "tokens_seen", "tokens seen", out) == out
    assert out.exists()


def test_suite_signature_includes_limit():
    from dataclasses import replace

    from petal.eval.registry import load_suite
    from petal.eval.report import suite_signature

    suite = load_suite("smoke")
    assert suite_signature(replace(suite, limit=None)) != suite_signature(suite)


def test_chat_template_supports_system_role(lm):
    rendered = lm.apply_chat_template(
        [{"role": "system", "content": "S"}, {"role": "user", "content": "Hi"}]
    )
    assert rendered == "System: S\nUser: Hi\nAssistant:"


def test_hf_target_includes_max_length():
    from petal.eval.registry import Model
    from petal.eval.runner import build_target

    model = Model(
        name="hf",
        kind="hf",
        family="hf",
        params=1,
        non_embedding_params=1,
        tokens_seen=1,
        pretrained="org/model",
        revision="abc",
    )
    target, fingerprints = build_target(model, "cpu", 16, False)
    assert target["model"] == "hf"
    assert target["model_args"] == "pretrained=org/model,revision=abc,dtype=float32"
    assert fingerprints == {}

    model.max_length = 2048
    target, _ = build_target(model, "cpu", 16, False)
    assert target["model_args"] == "pretrained=org/model,revision=abc,dtype=float32,max_length=2048"


def test_verify_native_refuses_unpinned(tmp_path):
    from petal.eval.registry import Model, fingerprint, verify_native

    model = Model(
        name="x",
        kind="native",
        family="f",
        params=1,
        non_embedding_params=1,
        tokens_seen=1,
        checkpoint="m.pt",
    )
    (tmp_path / "m.pt").write_bytes(b"ckpt")
    (tmp_path / "tok.json").write_bytes(b"tok")
    with pytest.raises(SystemExit):
        verify_native(model, base=tmp_path)
    fp = fingerprint(model, base=tmp_path)
    model.sha256 = fp["sha256"]
    model.tokenizer_sha256 = fp["tokenizer_sha256"]
    _, found = verify_native(model, base=tmp_path)
    assert found == fp


def test_verify_native_checks_present_hash_with_allow_unpinned(tmp_path):
    from petal.eval.registry import Model, fingerprint, verify_native

    model = Model(
        name="x",
        kind="native",
        family="f",
        params=1,
        non_embedding_params=1,
        tokens_seen=1,
        checkpoint="m.pt",
    )
    (tmp_path / "m.pt").write_bytes(b"ckpt")
    (tmp_path / "tok.json").write_bytes(b"tok")
    fp = fingerprint(model, base=tmp_path)
    model.sha256 = "wrong"
    with pytest.raises(SystemExit):
        verify_native(model, allow_unpinned=True, base=tmp_path)
    model.sha256 = fp["sha256"]
    _, found = verify_native(model, allow_unpinned=True, base=tmp_path)
    assert found == fp


def test_save_run_collect_and_report(tmp_path):
    import json

    from petal.eval.registry import Model, load_suite
    from petal.eval.report import collect, consistency_warnings, markdown_table
    from petal.eval.runner import save_run

    model = Model(
        name="fake",
        kind="native",
        family="fake",
        params=100,
        non_embedding_params=80,
        tokens_seen=1000,
        checkpoint="m.pt",
    )
    suite = load_suite("smoke")
    results = {
        "results": {
            t.name: {f"{t.primary},none": 0.5, f"{t.primary}_stderr,none": 0.01} for t in suite.tasks
        },
        "n-samples": {},
        "samples": {
            t.name: [{"doc_id": 0, "doc_hash": "h0", "filter": "none", t.primary: 1.0}] for t in suite.tasks
        },
    }
    meta = run_meta("fake", suite, limit=50)
    run_dir = tmp_path / "fake" / "smoke" / "20240101-000000"
    save_run(run_dir, dict(results), dict(meta))
    rows = collect(suite, {"fake": model}, results_dir=tmp_path)
    assert len(rows) == 1
    table = markdown_table(suite, rows)
    assert "fake" in table and "0.500" in table
    warnings = consistency_warnings(rows)
    assert any("limit" in w for w in warnings), warnings
    got = json.loads((run_dir / "results.json").read_text())
    assert "arc_easy" in got["results"]
    vectors = json.loads((run_dir / "vectors.json").read_text())
    assert vectors["tasks"]["arc_easy"]["items"][0]["value"] == 1.0
    saved_meta = json.loads((run_dir / "meta.json").read_text())
    assert saved_meta["artifacts"]["results_sha256"]
    assert saved_meta["artifacts"]["vectors_sha256"]
    assert saved_meta["artifacts"]["samples_sha256"]["arc_easy"]


def test_consistency_warnings_accepts_legacy_meta_key():
    from petal.eval.report import consistency_warnings

    base = {
        "lm_eval": "0.4.13",
        "protocol": 1,
        "suite": {"num_fewshot": 0, "limit": None},
        "device": "cpu",
    }
    new = {"meta": {**base, "mini_eval": {"commit": "abc", "dirty": False}}}
    legacy = {"meta": {**base, "mini_llm_eval": {"commit": "abc", "dirty": True}}}
    assert consistency_warnings([new]) == []
    assert any("working tree" in w for w in consistency_warnings([legacy]))
    unpinned = {"meta": {**base, "mini_eval": {"commit": "abc", "dirty": False}, "allow_unpinned": True}}
    assert any("provisional" in w for w in consistency_warnings([unpinned]))


def test_build_report_always_writes_markdown_and_plots(tmp_path):
    from petal.eval.registry import Model, load_suite
    from petal.eval.report import build_report
    from petal.eval.runner import save_run

    models = {
        "fake-a": Model(
            name="fake-a",
            kind="native",
            family="fake",
            params=100,
            non_embedding_params=80,
            tokens_seen=1000,
            checkpoint="m.pt",
        ),
        "fake-b": Model(
            name="fake-b",
            kind="native",
            family="fake",
            params=200,
            non_embedding_params=160,
            tokens_seen=2000,
            checkpoint="m.pt",
        ),
        "petal-1-150M-base": Model(
            name="petal-1-150M-base",
            kind="native",
            family="petal-1",
            group="mini",
            public=True,
            base=True,
            params=300,
            non_embedding_params=240,
            tokens_seen=3000,
            checkpoint="m.pt",
        ),
    }
    suite = load_suite("smoke")
    for i, name in enumerate(models):
        results = {
            "results": {
                t.name: {f"{t.primary},none": 0.5 + 0.05 * i, f"{t.primary}_stderr,none": 0.01}
                for t in suite.tasks
            },
            "n-samples": {},
            "samples": {t.name: [] for t in suite.tasks},
        }
        meta = run_meta(name, suite)
        save_run(tmp_path / "results" / name / "smoke" / f"20240101-00000{i}", dict(results), dict(meta))
    out = build_report(
        "smoke", results_dir=tmp_path / "results", reports_dir=tmp_path / "reports", registry=models
    )
    text = out.read_text()
    assert "fake-a" in text and "fake-b" in text
    note = "The assistant is evaluated in base format, not a verdict of chat quality."
    for view in ("private", "public"):
        for variant in ("with_base", "without_base"):
            directory = tmp_path / "reports" / view / variant
            report = directory / f"smoke_{view}.md"
            assert report.exists()
            content = report.read_text()
            for png in ("vs_tokens", "vs_params"):
                assert (directory / f"smoke_{view}_{png}.png").exists()
                assert f"smoke_{view}_{png}.png" in content
            assert ("petal-1-150M-base" in content) == (variant == "with_base")
            assert (note in content) == (variant == "with_base")
    assert not (tmp_path / "reports" / "smoke_private.html").exists()
    assert not (tmp_path / "reports" / "history").exists()


def test_latest_runs_filters_protocol_suite_and_prefers_pinned(tmp_path):
    from petal.eval.registry import Model, load_suite
    from petal.eval.report import collect
    from petal.eval.runner import save_run

    suite = load_suite("smoke")
    pinned = Model(
        name="model-x",
        kind="native",
        family="f",
        params=10,
        non_embedding_params=8,
        tokens_seen=100,
        checkpoint="m.pt",
        sha256="pinned",
        tokenizer_sha256="tok",
    )
    unpinned = Model(
        name="model-local",
        kind="native",
        family="f",
        params=10,
        non_embedding_params=8,
        tokens_seen=100,
        checkpoint="m.pt",
    )

    def write(model, when, score, protocol=None, provisional=False, suite_obj=None):
        suite_obj = suite_obj or suite
        results = {
            "results": {
                t.name: {f"{t.primary},none": score, f"{t.primary}_stderr,none": 0.01}
                for t in suite.tasks
            },
            "n-samples": {},
            "samples": {t.name: [] for t in suite.tasks},
        }
        meta = run_meta(model.name, suite_obj, protocol=protocol, provisional=provisional, date=when)
        save_run(tmp_path / model.name / "smoke" / when, dict(results), meta)

    write(pinned, "20240101-000000", 0.10, provisional=False)
    write(pinned, "20240102-000000", 0.20, provisional=True)
    write(pinned, "20240103-000000", 0.90, protocol=2)
    changed = load_suite("smoke")
    changed.tasks[0].primary = "acc"
    write(pinned, "20240104-000000", 0.80, suite_obj=changed)
    write(unpinned, "20240105-000000", 0.30, provisional=True)

    rows = collect(suite, {pinned.name: pinned, unpinned.name: unpinned}, results_dir=tmp_path)
    by_name = {r["model"].name: r for r in rows}
    assert by_name["model-x"]["date"].startswith("20240101")
    assert by_name["model-x"]["scores"]["arc_easy"][0] == 0.10
    assert by_name["model-local"]["date"].startswith("20240105")


def test_provisional_depends_on_the_pin_not_the_flag():
    from petal.eval.registry import Model
    from petal.eval.report import run_provisional

    pinned = Model(
        name="pinned",
        kind="native",
        family="f",
        params=1,
        non_embedding_params=1,
        tokens_seen=1,
        checkpoint="m.pt",
        sha256="a",
        tokenizer_sha256="b",
    )
    local = Model(
        name="local",
        kind="native",
        family="f",
        params=1,
        non_embedding_params=1,
        tokens_seen=1,
        checkpoint="m.pt",
    )
    assert run_provisional({"allow_unpinned": True}, pinned) is False
    assert run_provisional({"allow_unpinned": True}, local) is True
    assert run_provisional({"provisional": True}, pinned) is True


def test_paired_differences_are_reported_from_stored_vectors(tmp_path):
    from petal.eval.registry import Model, load_suite
    from petal.eval.report import build_report
    from petal.eval.runner import save_run

    models = {
        "anchor-base": Model(
            name="anchor-base",
            kind="native",
            family="f",
            params=10,
            non_embedding_params=8,
            tokens_seen=100,
            checkpoint="m.pt",
            base=True,
        ),
        "assistant": Model(
            name="assistant",
            kind="native",
            family="f",
            params=10,
            non_embedding_params=8,
            tokens_seen=100,
            checkpoint="m.pt",
        ),
    }
    suite = load_suite("smoke")
    base_values = [1.0, 0.0, 1.0, 1.0]
    new_values = [1.0, 1.0, 1.0, 1.0]
    for i, (name, values) in enumerate([("anchor-base", base_values), ("assistant", new_values)]):
        results = {
            "results": {
                t.name: {f"{t.primary},none": 0.5, f"{t.primary}_stderr,none": 0.01}
                for t in suite.tasks
            },
            "n-samples": {},
            "samples": {
                **{t.name: [] for t in suite.tasks},
                "arc_easy": [
                    {"doc_id": j, "doc_hash": f"h{j}", "filter": "none", "acc_norm": value}
                    for j, value in enumerate(values)
                ],
            },
        }
        meta = run_meta(name, suite)
        save_run(tmp_path / "results" / name / "smoke" / f"20240101-00000{i}", dict(results), meta)
    saved = tmp_path / "results" / "assistant" / "smoke" / "20240101-000001"
    vectors = json.loads((saved / "vectors.json").read_text())
    assert len(vectors["tasks"]["arc_easy"]["items"]) == 4
    build_report(
        "smoke", results_dir=tmp_path / "results", reports_dir=tmp_path / "reports", registry=models
    )
    with_base = (tmp_path / "reports" / "private" / "with_base" / "smoke_private.md").read_text()
    without_base = (tmp_path / "reports" / "private" / "without_base" / "smoke_private.md").read_text()
    assert "## Paired differences" in with_base
    assert "assistant" in with_base and "+0.250 ± 0.250" in with_base
    assert "## Paired differences" not in without_base
    assert "anchor-base" not in without_base
