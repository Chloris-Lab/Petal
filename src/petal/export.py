import argparse
import shutil
from pathlib import Path

import torch

from petal.chat import MAX_NEW_TOKENS, REPETITION_PENALTY, TEMPERATURE, TOP_K
from petal.checkpoints import load_model, load_tokenizer, resolve_checkpoint, tokenizer_file
from petal.config import MODELS_DIR
from petal.configuration_petal_llm import PetalLlmConfig
from petal.modeling_petal_llm import PetalLlmForCausalLM
from petal.prompt import DEFAULT_SYSTEM_PROMPT, format_prompt

CHAT_TEMPLATE = (
    "{% for m in messages %}"
    "{% if m['role'] == 'user' %}{{ 'User: ' + m['content'].strip() + '\\n' }}"
    "{% elif m['role'] == 'assistant' %}{{ 'Assistant: ' + m['content'].strip() + '\\n' }}"
    "{% else %}{{ raise_exception('Unsupported role: ' + m['role']) }}"
    "{% endif %}"
    "{% endfor %}{% if add_generation_prompt %}Assistant:{% endif %}"
)


def system_chat_template():
    header = (
        "System: Today is {{ strftime_now('%Y-%m-%d') }}.\n\n"
        + DEFAULT_SYSTEM_PROMPT.strip()
        + "\n"
    )
    return (
        "{% set has_system = messages and messages[0]['role'] == 'system' %}"
        "{% if not has_system %}" + header + "{% endif %}"
        "{% for m in messages %}"
        "{% if m['role'] == 'system' %}{{ 'System: ' + m['content'].strip() + '\\n' }}"
        "{% elif m['role'] == 'user' %}{{ 'User: ' + m['content'].strip() + '\\n' }}"
        "{% elif m['role'] == 'assistant' %}{{ 'Assistant: ' + m['content'].strip() + '\\n' }}"
        "{% else %}{{ raise_exception('Unsupported role: ' + m['role']) }}"
        "{% endif %}"
        "{% endfor %}"
        "{% if add_generation_prompt %}Assistant:{% endif %}"
    )


def build_tokenizer(tok_path, chat_template=True, system_format=False):
    from transformers import PreTrainedTokenizerFast

    tok = PreTrainedTokenizerFast(
        tokenizer_file=str(tok_path),
        eos_token="<eos>",
        pad_token="<eos>",
        unk_token=None,
        bos_token=None,
        model_max_length=2048,
    )
    if chat_template:
        tok.chat_template = system_chat_template() if system_format else CHAT_TEMPLATE
    return tok


def export(checkpoint=None, out=None, verify=True, base=False):
    ckpt = resolve_checkpoint(checkpoint)
    print(f"checkpoint: {ckpt.name}")
    dev = "cpu"
    native, cfg = load_model(str(ckpt), dev)
    native.eval()
    tok_path = tokenizer_file(ckpt)
    raw_tok = load_tokenizer(str(ckpt))
    system_format = getattr(cfg, "lineage", "") == "digit32k"
    verify_prompt = (
        format_prompt("Hello world", DEFAULT_SYSTEM_PROMPT) if system_format else format_prompt("Hello world")
    )
    eos = raw_tok.token_to_id("<eos>")

    hf_config = PetalLlmConfig.from_cfg(cfg)
    hf_config.auto_map = {
        "AutoConfig": "configuration_petal_llm.PetalLlmConfig",
        "AutoModelForCausalLM": "modeling_petal_llm.PetalLlmForCausalLM",
    }
    hf = PetalLlmForCausalLM(hf_config)
    missing, unexpected = hf.load_state_dict(native.state_dict(), strict=False)
    hf.tie_weights()
    if missing or unexpected:
        raise SystemExit(f"weight mismatch: missing={missing} unexpected={unexpected}")

    if out is None:
        out = MODELS_DIR.parent / "exports" / f"{ckpt.stem}-hf"
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)

    if verify:
        with torch.no_grad():
            sample = torch.tensor(
                [raw_tok.encode(verify_prompt).ids[:32] or [eos]]
            )
            ref, _ = native(sample)
            got = hf(input_ids=sample).logits
            max_diff = (ref.float() - got.float()).abs().max().item()
            print(f"logits max abs diff: {max_diff:.3e}")
            if max_diff > 1e-5:
                raise SystemExit(f"export verification failed (diff {max_diff})")

    hf.save_pretrained(str(out), safe_serialization=True)

    tok = build_tokenizer(tok_path, chat_template=not base, system_format=system_format)
    tok.save_pretrained(str(out))

    if base:
        (out / "chat_template.jinja").unlink(missing_ok=True)
    else:
        from transformers import GenerationConfig

        gen = GenerationConfig(
            do_sample=True,
            temperature=TEMPERATURE,
            top_k=TOP_K,
            repetition_penalty=REPETITION_PENALTY,
            max_new_tokens=MAX_NEW_TOKENS,
            eos_token_id=eos,
            pad_token_id=eos,
        )
        gen.save_pretrained(str(out))

    src_dir = Path(__file__).resolve().parent
    for name in ("configuration_petal_llm.py", "modeling_petal_llm.py"):
        shutil.copy(src_dir / name, out / name)

    if verify:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        rt_tok = AutoTokenizer.from_pretrained(str(out), trust_remote_code=True)
        rt = AutoModelForCausalLM.from_pretrained(
            str(out), trust_remote_code=True, dtype=torch.float32
        ).eval()
        with torch.no_grad():
            sample = torch.tensor([rt_tok.encode(verify_prompt)[:32] or [eos]])
            a = hf(input_ids=sample).logits.float()
            b = rt(input_ids=sample).logits.float()
            diff = (a - b).abs().max().item()
            print(f"reload max abs diff: {diff:.3e}")
            if diff > 1e-5:
                raise SystemExit("reload verification failed")

    files = sorted(p.name for p in out.iterdir())
    print(f"done -> {out}\n  {', '.join(files)}")
    print("upload: huggingface-cli upload <org>/<repo> " + str(out) + " .")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", nargs="?")
    ap.add_argument("--out")
    ap.add_argument("--no-verify", action="store_true")
    ap.add_argument(
        "--base",
        action="store_true",
        help="base model: no chat template and no sampling defaults (an assistant is not attached)",
    )
    args = ap.parse_args()
    export(args.checkpoint, args.out, verify=not args.no_verify, base=args.base)


if __name__ == "__main__":
    main()
