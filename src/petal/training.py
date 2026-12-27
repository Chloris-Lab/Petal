import json
import sys
from dataclasses import replace
from pathlib import Path

import torch
import torch.nn.functional as F

from petal.checkpoints import rank
from petal.config import DATA_DIR, get_preset, tokenizer_path
from petal.hashing import sha256_file

HPARAMS = {
    "34M": {"lr_max": 5e-4, "lr_cont": 3e-4, "lr_min": 5e-5, "warmup": 200},
    "40M": {"lr_max": 5e-4, "lr_cont": 3e-4, "lr_min": 5e-5, "warmup": 1000},
    "70M": {"lr_max": 6e-4, "lr_cont": 3e-4, "lr_min": 6e-5, "warmup": 500},
    "150M": {"lr_max": 5e-4, "lr_cont": 3e-4, "lr_min": 5e-5, "warmup": 1000},
}
BIG_BATCH_SIZES = ("40M", "150M")
KD_CHUNK = 4096


def kd_loss(logits_s, logits_t, temp, chunk=KD_CHUNK):
    ls = logits_s.reshape(-1, logits_s.size(-1))
    lt = logits_t.reshape(-1, logits_t.size(-1))
    total = ls.new_zeros((), dtype=torch.float32)
    for i in range(0, ls.size(0), chunk):
        s = ls[i : i + chunk].float() / temp
        t = lt[i : i + chunk].float() / temp
        total = total + F.kl_div(
            F.log_softmax(s, dim=-1),
            F.log_softmax(t, dim=-1),
            reduction="sum",
            log_target=True,
        )
    return total * temp**2 / ls.size(0)


def validate_teacher(tcfg, cfg):
    if tcfg.vocab != cfg.vocab:
        sys.exit(
            f"The teacher predicts {tcfg.vocab} tokens but the {cfg.vocab} lineage needs {cfg.vocab}."
        )
    if getattr(tcfg, "lineage", "") != getattr(cfg, "lineage", ""):
        sys.exit(
            f"The teacher was trained on the {getattr(tcfg, 'lineage', '')!r} tokenizer lineage "
            f"but the student needs {getattr(cfg, 'lineage', '')!r}."
        )
    if tcfg.ctx < cfg.ctx:
        sys.exit(f"The teacher context is {tcfg.ctx} but the student needs {cfg.ctx}.")


def default_batch(dev, size="34M", ctx=512):
    if dev == "cuda":
        try:
            total = torch.cuda.get_device_properties(0).total_memory
            batch = 64 if total >= 40 * 1024**3 else 32
        except Exception:
            batch = 32
    else:
        batch = 32
    batch = min(batch, max(1, 65536 // ctx))
    target = 131072 if size in BIG_BATCH_SIZES else 65536
    return batch, max(1, target // (batch * ctx))


def check_data_matches(meta_path, cfg, tok_path=None, train_len=None, val_len=None):
    if tok_path is None:
        tok_path = tokenizer_path(cfg.vocab, getattr(cfg, "lineage", ""))
    if not meta_path.exists():
        print("warning: no data/meta.json (data predates vocab tracking)")
        return {}
    meta = json.loads(meta_path.read_text())
    if meta.get("complete") is False:
        raise SystemExit(
            "data/meta.json records an incomplete prep (complete: false). "
            "Regenerate data/ with prep before training."
        )
    if meta.get("vocab") != cfg.vocab:
        raise SystemExit(
            f"data/meta.json has vocab={meta.get('vocab')} but the {cfg.vocab} preset needs vocab={cfg.vocab}. "
            "Regenerate data/ with prep, or pick the matching --size."
        )
    stored_lineage = meta.get("lineage", "")
    if stored_lineage != getattr(cfg, "lineage", ""):
        raise SystemExit(
            f"data belongs to the lineage {stored_lineage!r} but the preset needs {getattr(cfg, 'lineage', '')!r}. "
            "Run prep with --lineage to regenerate data/ for this tokenizer lineage."
        )
    if not tok_path.exists():
        raise SystemExit(f"Tokenizer missing: {tok_path}")
    actual = sha256_file(tok_path)
    if meta.get("tokenizer_sha256") != actual:
        raise SystemExit(
            f"data/meta.json tokenizer {meta.get('tokenizer_sha256')} does not match {tok_path} ({actual}). "
            "Regenerate data/ with prep, or restore the matching tok.json."
        )
    for name, actual_len in (("train", train_len), ("val", val_len)):
        expected = meta.get(f"{name}_tokens")
        if expected is not None and actual_len is not None and expected != actual_len:
            raise SystemExit(
                f"data/{name}.bin has {actual_len} tokens but data/meta.json records {expected}. "
                "The .bin files do not belong to this meta.json: regenerate data/ with prep."
            )
    return meta


def check_ids_fit(train, val, cfg):
    for name, data in (("train", train), ("val", val)):
        if not len(data):
            continue
        top = int(data.max())
        if top >= cfg.vocab:
            raise SystemExit(
                f"data/{name}.bin contains token id {top} but the preset needs vocab={cfg.vocab}. "
                "Regenerate data/ with prep, or pick the matching --size."
            )


def resolve_cfg(size, dim=None, layers=None, heads=None, ffn=None, vocab=None, ctx=None):
    cfg = get_preset(size)
    changed = {
        k: v
        for k, v in {"dim": dim, "layers": layers, "heads": heads, "ffn": ffn,
                     "vocab": vocab, "ctx": ctx}.items()
        if v is not None
    }
    if any(v <= 0 for v in changed.values()):
        sys.exit("architecture overrides must be positive integers")
    if changed:
        cfg = replace(cfg, **changed)
    if cfg.dim % cfg.heads != 0:
        sys.exit(f"dim ({cfg.dim}) must be divisible by heads ({cfg.heads})")
    return cfg


def init_step(ck, path):
    if ck.get("step") is not None:
        return int(ck["step"])
    return rank(path)[0]


def data_fingerprint(data_dir=DATA_DIR):
    result = {}
    for name in ("meta.json", "train.bin", "val.bin"):
        path = Path(data_dir) / name
        if not path.exists():
            continue
        stat = path.stat()
        entry = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
        if name == "meta.json":
            entry["sha256"] = sha256_file(path)
        result[name] = entry
    return result


def adamw_param_groups(model, weight_decay):
    decay, nodecay = [], []
    for p in model.parameters():
        (decay if p.dim() >= 2 else nodecay).append(p)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": nodecay, "weight_decay": 0.0},
    ]
