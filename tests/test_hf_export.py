import json

import pytest
import torch
from safetensors import safe_open
from tokenizers import Tokenizer, models
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

from petal.chat import MAX_NEW_TOKENS, REPETITION_PENALTY, TEMPERATURE, TOP_K
from petal.checkpoints import save_checkpoint
from petal.config import Cfg
from petal.configuration_petal_llm import PetalLlmConfig
from petal.export import build_tokenizer, export
from petal.model import LLM
from petal.modeling_petal_llm import PetalLlmForCausalLM
from petal.prompt import DEFAULT_SYSTEM_PROMPT, build_system_prompt, current_date, format_history, format_prompt


def tiny_cfg(lineage=""):
    return Cfg(vocab=64, dim=32, layers=2, heads=4, ffn=64, ctx=32, lineage=lineage)


def matched_models(seed=0, cfg=None):
    cfg = tiny_cfg() if cfg is None else cfg
    torch.manual_seed(seed)
    native = LLM(cfg).eval()
    hf = PetalLlmForCausalLM(PetalLlmConfig.from_cfg(cfg)).eval()
    missing, unexpected = hf.load_state_dict(native.state_dict(), strict=False)
    assert not missing and not unexpected
    hf.tie_weights()
    return native, hf


def write_tokenizer(path):
    tok = Tokenizer(
        models.WordLevel(
            {"<eos>": 0, "[UNK]": 1, "User:": 2, "Hello": 3, "Assistant:": 4},
            unk_token="[UNK]",
        )
    )
    tok.save(str(path))
    return path


def test_config_round_trip():
    cfg = tiny_cfg()
    hf = PetalLlmConfig.from_cfg(cfg)
    assert (hf.vocab_size, hf.hidden_size, hf.num_hidden_layers) == (64, 32, 2)
    assert (hf.num_attention_heads, hf.intermediate_size, hf.max_position_embeddings) == (4, 64, 32)
    assert hf.tie_word_embeddings is True


def test_logits_match_native():
    native, hf = matched_models(0)
    x = torch.randint(0, native.c.vocab, (2, 16))
    with torch.no_grad():
        ref, _ = native(x)
        got = hf(input_ids=x, use_cache=False).logits
    assert torch.isfinite(got).all()
    assert (ref.float() - got.float()).abs().max().item() < 1e-5


def test_non_persistent_rope_buffers_are_not_saved():
    native, hf = matched_models(1)
    assert "cos" not in hf.state_dict() and "sin" not in hf.state_dict()
    assert "cos" not in native.state_dict() and "sin" not in native.state_dict()
    assert hf.cos.shape == (
        hf.config.max_position_embeddings,
        (hf.config.hidden_size // hf.config.num_attention_heads) // 2,
    )


def test_save_reload_round_trip(tmp_path):
    _, hf = matched_models(1)
    hf.save_pretrained(str(tmp_path), safe_serialization=True)
    assert (tmp_path / "model.safetensors").exists()
    assert (tmp_path / "config.json").exists()
    with safe_open(tmp_path / "model.safetensors", framework="pt") as f:
        keys = set(f.keys())
    assert "cos" not in keys and "sin" not in keys
    assert "emb.weight" in keys and "head.weight" not in keys
    rt = AutoModelForCausalLM.from_pretrained(str(tmp_path), dtype=torch.float32).eval()
    assert rt.emb.weight is rt.head.weight
    assert rt._tied_weights_keys == {"head.weight": "emb.weight"}
    assert torch.equal(rt.cos, hf.cos) and torch.equal(rt.sin, hf.sin)
    x = torch.randint(0, hf.config.vocab_size, (1, 24))
    with torch.no_grad():
        a = hf(input_ids=x, use_cache=False).logits.float()
        b = rt(input_ids=x, use_cache=False).logits.float()
    assert (a - b).abs().max().item() < 1e-5


def test_system_template_uses_the_iso_date():
    from petal.export import system_chat_template

    template = system_chat_template()
    assert "strftime_now('%Y-%m-%d')" in template
    assert "Today is {{ strftime_now('%Y-%m-%d') }}.\n\n" in template
    assert template.index("has_system") < template.index("for m in messages")


def test_labels_match_native_loss():
    native, hf = matched_models(2)
    x = torch.randint(0, native.c.vocab, (2, 12))
    y = torch.randint(0, native.c.vocab, (2, 12))
    y[:, :2] = -100
    with torch.no_grad():
        _, ref_loss = native(x[:, :-1].contiguous(), y[:, 1:].contiguous())
        got_loss = hf(input_ids=x, labels=y, use_cache=False).loss
    assert abs(ref_loss.item() - got_loss.item()) < 1e-5


def test_labels_are_shifted_not_aligned_verbatim():
    _, hf = matched_models(3)
    x = torch.randint(0, hf.config.vocab_size, (2, 8))
    y = torch.randint(0, hf.config.vocab_size, (2, 8))
    with torch.no_grad():
        logits = hf(input_ids=x, use_cache=False).logits
        shifted = torch.nn.functional.cross_entropy(
            logits[:, :-1].float().reshape(-1, hf.config.vocab_size), y[:, 1:].reshape(-1)
        )
        verbatim = torch.nn.functional.cross_entropy(
            logits.float().reshape(-1, hf.config.vocab_size), y.reshape(-1)
        )
        got = hf(input_ids=x, labels=y, use_cache=False).loss
    assert abs(shifted.item() - got.item()) < 1e-5
    assert abs(verbatim.item() - got.item()) > 1e-4


def test_attention_mask_matches_native_forward():
    native, hf = matched_models(4)
    x = torch.randint(0, native.c.vocab, (2, 10))
    mask = torch.ones((2, 10), dtype=torch.long)
    mask[0, :3] = 0
    mask[1, :1] = 0
    positions = mask.cumsum(-1) - 1
    positions = positions.masked_fill(mask == 0, 0)
    with torch.no_grad():
        ref = native.forward_cached(x, attention_mask=mask, position_ids=positions)[0]
        got = hf(input_ids=x, attention_mask=mask, position_ids=positions, use_cache=False).logits
        x_changed = x.clone()
        x_changed[mask == 0] = (x_changed[mask == 0] + 7) % native.c.vocab
        got_changed = hf(input_ids=x_changed, attention_mask=mask, position_ids=positions, use_cache=False).logits
    assert (ref.float() - got.float()).abs().max().item() < 1e-5
    assert (got[mask.bool()] - got_changed[mask.bool()]).abs().max().item() < 1e-5


def test_kv_cache_matches_full_forward_with_padding():
    native, hf = matched_models(5)
    x = torch.randint(0, native.c.vocab, (2, 10))
    mask = torch.ones((2, 10), dtype=torch.long)
    mask[0, :3] = 0
    mask[1, :1] = 0
    positions = mask.cumsum(-1) - 1
    positions = positions.masked_fill(mask == 0, 0)
    with torch.no_grad():
        full = hf(input_ids=x, attention_mask=mask, position_ids=positions, use_cache=False).logits
        ref = native.forward_cached(x, attention_mask=mask, position_ids=positions)[0]
        cache = DynamicCache(config=hf.config)
        out = hf(
            input_ids=x[:, :5],
            attention_mask=mask[:, :5],
            position_ids=positions[:, :5],
            past_key_values=cache,
            use_cache=True,
        )
        assert isinstance(out.past_key_values, DynamicCache)
        assert out.past_key_values.get_seq_length() == 5
        for t in range(5, 10):
            out = hf(
                input_ids=x[:, t : t + 1],
                attention_mask=mask[:, : t + 1],
                position_ids=positions[:, t : t + 1],
                past_key_values=out.past_key_values,
                use_cache=True,
            )
    assert (out.logits[:, -1].float() - full[:, -1].float()).abs().max().item() < 1e-5
    assert (out.logits[:, -1].float() - ref[:, -1].float()).abs().max().item() < 1e-5


def test_kv_cache_supports_tuples_and_no_cache_output():
    _, hf = matched_models(6)
    x = torch.randint(0, hf.config.vocab_size, (1, 8))
    with torch.no_grad():
        full = hf(input_ids=x, use_cache=False).logits
        first = hf(input_ids=x[:, :4], use_cache=True)
        assert first.past_key_values is not None
        pairs = tuple((layer.keys, layer.values) for layer in first.past_key_values.layers)
        out = hf(
            input_ids=x[:, 4:],
            position_ids=torch.arange(4, 8).unsqueeze(0),
            past_key_values=pairs,
            use_cache=True,
        )
        no_cache = hf(input_ids=x[:, 4:], position_ids=torch.arange(4, 8).unsqueeze(0), past_key_values=pairs, use_cache=False)
    assert isinstance(out.past_key_values, tuple)
    assert no_cache.past_key_values is None
    assert (out.logits.float() - full[:, 4:].float()).abs().max().item() < 1e-5
    assert (no_cache.logits.float() - full[:, 4:].float()).abs().max().item() < 1e-5


def test_generate_with_cache_matches_without_cache_on_padded_batch():
    _, hf = matched_models(7)
    x = torch.randint(0, hf.config.vocab_size, (2, 7))
    mask = torch.ones((2, 7), dtype=torch.long)
    mask[0, :2] = 0
    kwargs = dict(max_new_tokens=6, do_sample=False, eos_token_id=999, pad_token_id=0)
    with torch.no_grad():
        cached = hf.generate(input_ids=x, attention_mask=mask, use_cache=True, **kwargs)
        uncached = hf.generate(input_ids=x, attention_mask=mask, use_cache=False, **kwargs)
    assert cached.shape == (2, 7 + 6)
    assert torch.equal(cached, uncached)


def test_tokenizer_templates_match_training_format(tmp_path):
    tok_path = write_tokenizer(tmp_path / "tok.json")
    tok = build_tokenizer(tok_path, chat_template=True, system_format=True)
    assert tok.model_max_length == 2048
    system = build_system_prompt(DEFAULT_SYSTEM_PROMPT, date=current_date())
    rendered = tok.apply_chat_template(
        [{"role": "user", "content": "Hello"}], add_generation_prompt=True, tokenize=False
    )
    expected = format_history(system, [("Hello", None)])
    assert rendered == expected
    assert rendered.index("System:") < rendered.index("User:")
    assert f"Today is {current_date()}.\n\n{DEFAULT_SYSTEM_PROMPT}" in rendered
    multi = [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello"},
        {"role": "user", "content": "Bye"},
    ]
    assert tok.apply_chat_template(multi, add_generation_prompt=True, tokenize=False) == format_history(
        system, [("Hi", "Hello"), ("Bye", None)]
    )
    custom = tok.apply_chat_template(
        [{"role": "system", "content": "Custom rules"}, {"role": "user", "content": "Hi"}],
        add_generation_prompt=True,
        tokenize=False,
    )
    assert custom == "System: Custom rules\nUser: Hi\nAssistant:"
    no_gen = tok.apply_chat_template(
        [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}],
        add_generation_prompt=False,
        tokenize=False,
    )
    assert no_gen == f"{expected.split('User:')[0]}User: Hi\nAssistant: Hello\n"
    plain = build_tokenizer(tok_path, chat_template=True, system_format=False)
    assert plain.model_max_length == 2048
    assert (
        plain.apply_chat_template([{"role": "user", "content": "Hello"}], add_generation_prompt=True, tokenize=False)
        == format_prompt("Hello")
    )
    plain.save_pretrained(str(tmp_path))
    reloaded = AutoTokenizer.from_pretrained(str(tmp_path))
    assert reloaded.model_max_length == 2048
    assert (
        reloaded.apply_chat_template(
            [{"role": "user", "content": "Hello"}], add_generation_prompt=True, tokenize=False
        )
        == format_prompt("Hello")
    )


def test_export_writes_aligned_generation_defaults_and_template(tmp_path):
    cfg = tiny_cfg(lineage="digit32k")
    torch.manual_seed(0)
    model = LLM(cfg)
    ckpt = tmp_path / "petal-1.1-150M.pt"
    save_checkpoint(ckpt, model, cfg, kind="assistant", step=1, total_steps=1)
    write_tokenizer(tmp_path / "tok.json")
    out = tmp_path / "out"
    export(str(ckpt), out=str(out), verify=True, base=False)
    gen = json.loads((out / "generation_config.json").read_text())
    assert gen["do_sample"] is True
    assert gen["temperature"] == TEMPERATURE
    assert gen["top_k"] == TOP_K
    assert gen["repetition_penalty"] == REPETITION_PENALTY
    assert gen["max_new_tokens"] == MAX_NEW_TOKENS
    assert gen["eos_token_id"] == 0 and gen["pad_token_id"] == 0
    tokenizer_config = json.loads((out / "tokenizer_config.json").read_text())
    assert tokenizer_config["model_max_length"] == 2048
    assert (out / "chat_template.jinja").exists()
    tok = AutoTokenizer.from_pretrained(str(out), trust_remote_code=True)
    system = build_system_prompt(DEFAULT_SYSTEM_PROMPT, date=current_date())
    rendered = tok.apply_chat_template(
        [{"role": "user", "content": "Hello"}], add_generation_prompt=True, tokenize=False
    )
    assert rendered == format_history(system, [("Hello", None)])


def test_legacy_template_rejects_system_messages(tmp_path):
    tok_path = write_tokenizer(tmp_path / "tok.json")
    tok = build_tokenizer(tok_path, chat_template=True, system_format=False)
    with pytest.raises(Exception):
        tok.apply_chat_template(
            [{"role": "system", "content": "S"}, {"role": "user", "content": "Hello"}],
            add_generation_prompt=True,
            tokenize=False,
        )


def test_export_base_has_no_assistant_defaults(tmp_path):
    cfg = tiny_cfg(lineage="digit32k")
    torch.manual_seed(0)
    ckpt = tmp_path / "petal-1-150M-base-teststeps.pt"
    save_checkpoint(ckpt, LLM(cfg), cfg, kind="base", step=1, total_steps=1)
    write_tokenizer(tmp_path / "tok.json")
    out = tmp_path / "out-base"
    out.mkdir()
    (out / "chat_template.jinja").write_text("stale")
    export(str(ckpt), out=str(out), verify=True, base=True)
    assert not (out / "chat_template.jinja").exists()
    gen = json.loads((out / "generation_config.json").read_text())
    assert gen.get("do_sample") is not True
    assert gen.get("temperature") != TEMPERATURE
    assert gen.get("max_new_tokens") != MAX_NEW_TOKENS
    tokenizer_config = json.loads((out / "tokenizer_config.json").read_text())
    assert tokenizer_config["model_max_length"] == 2048
    assert not tokenizer_config.get("chat_template")
    assert not (out / "chat_template.jinja").exists()


def test_forward_rejects_sequences_longer_than_context():
    cfg = Cfg(vocab=32, dim=16, layers=1, heads=2, ffn=32, ctx=8)
    model = LLM(cfg)
    ids = torch.zeros((1, 9), dtype=torch.long)
    with pytest.raises(ValueError):
        model(ids)
    with pytest.raises(ValueError):
        model.forward_cached(ids)


def test_hf_forward_rejects_sequences_longer_than_context():
    _, hf = matched_models(8)
    ids = torch.zeros((1, hf.config.max_position_embeddings + 1), dtype=torch.long)
    with pytest.raises(ValueError):
        hf(input_ids=ids, use_cache=False)


def test_no_cache_does_not_mutate_dynamic_cache():
    _, hf = matched_models(9)
    x = torch.randint(0, hf.config.vocab_size, (1, 12))
    with torch.no_grad():
        first = hf(input_ids=x[:, :8], use_cache=True)
        cache = first.past_key_values
        before = cache.get_seq_length()
        out = hf(
            input_ids=x[:, 8:10],
            position_ids=torch.arange(8, 10).unsqueeze(0),
            past_key_values=cache,
            use_cache=False,
        )
        assert out.past_key_values is None
        assert cache.get_seq_length() == before
        assert out.logits.shape[:2] == (1, 2)


def test_logits_match_native_large_vocab():
    cfg = Cfg(vocab=32768, dim=32, layers=2, heads=4, ffn=64, ctx=32)
    native, hf = matched_models(3, cfg)
    x = torch.randint(0, cfg.vocab, (2, 16))
    with torch.no_grad():
        ref, _ = native(x)
        got = hf(input_ids=x, use_cache=False).logits
    assert torch.isfinite(got).all()
    assert (ref.float() - got.float()).abs().max().item() < 1e-5
