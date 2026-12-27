import argparse
import math
import sys
import time
from contextlib import nullcontext

import numpy as np
import torch
from datasets import load_dataset

from petal import math_data
from petal.checkpoints import (
    load_model,
    load_tokenizer,
    read_checkpoint,
    resolve_checkpoint,
    save_checkpoint,
)
from petal.config import DATA_DIR, model_stem, resolve_device, size_millions
from petal.seeding import DEFAULT_SEED, seed_all
from petal.sft_data import (
    GSM8K_MAX,
    MAX_TURNS,
    alpaca_pairs as _alpaca_pairs,
    dolly_pairs as _dolly_pairs,
    gsm8k_pairs as _gsm8k_pairs,
    no_robots_pairs as _no_robots_pairs,
    oasst_pairs as _oasst_pairs,
)
from petal.sft_mix import (
    AI_MAX_SHARE,
    DATE_COUNT,
    IDENTITY_REPEAT,
    VARIATION_REPEAT,
    format_example_groups,
    load_example_groups,
)
from petal.sft_utils import (
    DATE_SHARE,
    IDENTITY_LEAK,
    PARAPHRASE_SHARE,
    batch_tensors,
    cap_share,
    cap_share_tagged,
    conversation_segments,
    encode,
    encode_segments,
    evaluate_items,
    flatten_groups,
    pair_segments,
    print_mix,
    prompt_builder,
    supervised_tokens,
    validate_share,
)
from petal.training import (
    adamw_param_groups,
    check_data_matches,
    check_ids_fit,
    data_fingerprint,
)

VAL_SIZE = 500
MATH_MAX_SHARE = 0.3
SFT_REPLAY = 0.15
MATH_COUNT = 75_000
STORY_COUNT = 20_000
SKILL_COUNT = 10_000


def dolly_pairs():
    return _dolly_pairs(load_dataset)


def no_robots_pairs():
    return _no_robots_pairs(load_dataset)


def oasst_pairs():
    return _oasst_pairs(load_dataset)


def alpaca_pairs():
    return _alpaca_pairs(load_dataset)


def gsm8k_pairs():
    return _gsm8k_pairs(load_dataset)

def sft(epochs=2, base=None, resume=False, device="auto", bs=None, accum=None,
        lr_max=None, lr_min=None, warmup=None, decontam=True, replay=SFT_REPLAY,
        ai_share=AI_MAX_SHARE, math_share=MATH_MAX_SHARE, seed=DEFAULT_SEED):
    validate_share("--replay", replay)
    validate_share("--ai-share", ai_share)
    validate_share("--math-share", math_share)
    if epochs <= 0:
        sys.exit("epochs must be positive")
    if bs is not None and bs <= 0:
        sys.exit("--bs must be positive")
    if accum is not None and accum <= 0:
        sys.exit("--accum must be positive")
    seed_all(seed)
    dev = resolve_device(device)
    base = resolve_checkpoint(base)
    print(f"base: {base.name} | device: {dev} | seed: {seed}")
    model, cfg = load_model(base, dev)
    tok = load_tokenizer(base)
    eos = tok.token_to_id("<eos>")
    with_system = cfg.lineage == "digit32k"

    replay_data, n_win = None, 0
    if replay > 0:
        path = DATA_DIR / "train.bin"
        if not path.exists():
            sys.exit(f"--replay {replay:g} needs {path}")
        replay_data = np.memmap(str(path), dtype=np.uint16, mode="r")
        n_win = (len(replay_data) - 1) // cfg.ctx
        if n_win <= 0:
            sys.exit(f"{path} too small ({len(replay_data)} tokens) for ctx {cfg.ctx}")
        val_path = DATA_DIR / "val.bin"
        val_len = val_path.stat().st_size // 2 if val_path.exists() else None
        check_data_matches(
            DATA_DIR / "meta.json", cfg, train_len=len(replay_data), val_len=val_len
        )
        check_ids_fit(replay_data, [], cfg)
        data_fp = data_fingerprint(DATA_DIR)
        print(f"replay: {replay:.0%} of microbatches are raw windows from train.bin")
    else:
        data_fp = None

    n_params = sum(p.numel() for p in model.parameters())

    chat_groups, extra_groups = format_example_groups(
        tok, eos, cfg.ctx, with_system, size_millions(n_params), decontam=decontam,
        ai_share=ai_share,
    )
    chat_flat, chat_tags = [], []
    for name, items in chat_groups:
        chat_flat.extend(items)
        chat_tags.extend([name] * len(items))
    order = list(range(len(chat_flat)))
    random.Random(0).shuffle(order)
    val = [chat_flat[i] for i in order[:VAL_SIZE]]
    train_order = order[VAL_SIZE:]
    train = [chat_flat[i] for i in train_order]
    train_chat_tokens = {}
    for i in train_order:
        tag = chat_tags[i]
        train_chat_tokens[tag] = train_chat_tokens.get(tag, 0) + sum(chat_flat[i][1])
    extra = flatten_groups(extra_groups)
    train = train + extra
    mix_groups = [(name, train_chat_tokens.get(name, 0)) for name, _ in chat_groups]
    mix_groups += [(name, supervised_tokens(items)) for name, items in extra_groups]

    if with_system and math_share > 0:
        build = prompt_builder(with_system, 8)
        math_groups = [
            (
                "synthetic arithmetic",
                encode(
                    "math",
                    [pair_segments(build(), q, a) for q, a in math_data.synthetic_pairs(MATH_COUNT)],
                    tok, eos, cfg.ctx, clean=False,
                ),
            ),
            (
                "synthetic stories",
                encode(
                    "stories",
                    [pair_segments(build(), q, a) for q, a in math_data.story_pairs(STORY_COUNT)],
                    tok, eos, cfg.ctx, clean=False,
                ),
            ),
            (
                "synthetic skills",
                encode(
                    "skills",
                    [pair_segments(build(), q, a) for q, a in math_data.skill_pairs(SKILL_COUNT)],
                    tok, eos, cfg.ctx, clean=False,
                ),
            ),
        ]
        tagged = [(name, ex) for name, items in math_groups for ex in items]
        kept = cap_share_tagged(supervised_tokens(train), tagged, math_share, seed=0)
        kept_tokens = {}
        maths = []
        for name, ex in kept:
            maths.append(ex)
            kept_tokens[name] = kept_tokens.get(name, 0) + sum(ex[1])
        train = train + maths
        total_tokens = supervised_tokens(train)
        math_tokens = supervised_tokens(maths)
        print(
            f"math: {len(maths)}/{len(tagged)} examples kept "
            f"| {math_tokens / max(1, total_tokens):.1%} of supervised tokens (cap {math_share:.0%})"
        )
        mix_groups += [(name, kept_tokens.get(name, 0)) for name, _ in math_groups]
    print_mix("SFT train mix", mix_groups)
    print(
        f"{len(train)} train examples ({supervised_tokens(train) / 1e6:.2f}M supervised tokens), "
        f"{len(val)} validation examples"
    )

    def make_batch(items):
        return batch_tensors(items, eos, dev)

    replay_state = {"epoch": None, "page": 0, "pos": 0, "perm": None}

    def replay_batch(epoch_index):
        if replay_state["epoch"] != epoch_index:
            replay_state.update(epoch=epoch_index, page=0, pos=0, perm=None)
        starts = []
        for _ in range(bs):
            if replay_state["perm"] is None or replay_state["pos"] >= n_win:
                replay_state["perm"] = np.random.default_rng(
                    [seed, 555, epoch_index, replay_state["page"]]
                ).permutation(n_win)
                replay_state["page"] += 1
                replay_state["pos"] = 0
            starts.append(int(replay_state["perm"][replay_state["pos"]]) * cfg.ctx)
            replay_state["pos"] += 1
        x = np.stack([replay_data[s : s + cfg.ctx] for s in starts]).astype(np.int64)
        y = np.stack([replay_data[s + 1 : s + 1 + cfg.ctx] for s in starts]).astype(np.int64)
        return torch.from_numpy(x).to(dev), torch.from_numpy(y).to(dev)

    dbs, dacc = (8, 2) if dev == "cuda" else (2, 8)
    bs = dbs if bs is None else bs
    accum = dacc if accum is None else accum
    per_epoch = len(train) // (bs * accum)
    total = per_epoch * epochs
    if per_epoch <= 0:
        sys.exit("not enough training examples for one batch")
    if lr_max is None:
        lr_max = 1e-4
    if lr_min is None:
        lr_min = 1e-5
    if warmup is None:
        warmup = 100
    if lr_max < 0 or lr_min < 0:
        sys.exit("learning rates must be non-negative")
    if warmup < 0:
        sys.exit("--warmup must be non-negative")
    opt = torch.optim.AdamW(
        adamw_param_groups(model, 0.01),
        lr=lr_max, betas=(0.9, 0.95),
    )
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if dev == "cuda" else nullcontext()

    def lr_at(s):
        if s < warmup:
            return lr_max * (s + 1) / warmup
        p = (s - warmup) / max(1, total - warmup)
        return lr_min + 0.5 * (lr_max - lr_min) * (1 + math.cos(math.pi * p))

    def evaluate():
        return evaluate_items(model, val, bs, make_batch, amp)

    tag = f"{size_millions(n_params)}M"
    out_path = base.parent / f"{model_stem(tag)}.pt"
    state_path = base.parent / f"{model_stem(tag)}.state.pt"

    best = float("inf")
    step, start_epoch = 0, 0
    mix = {"ai_share": ai_share, "math_share": math_share, "replay": replay, "decontam": decontam}
    if resume:
        if not state_path.exists():
            sys.exit(f"Nothing to resume: {state_path.name} not found")
        state = read_checkpoint(state_path, dev)
        if state["total_steps"] != total:
            sys.exit(f"The saved run targets {state['total_steps']} steps, not {total}")
        if state.get("seed", seed) != seed:
            sys.exit(f"The saved run used seed {state.get('seed')}, not {seed}")
        saved_mix = state.get("mix", {})
        expected_mix = {"ai_share": ai_share, "math_share": math_share, "replay": replay}
        if any(saved_mix.get(key) != value for key, value in expected_mix.items()):
            sys.exit("The saved run used different mix or replay settings")
        if "decontam" in saved_mix and saved_mix["decontam"] != decontam:
            sys.exit("The saved run used different mix or replay settings")
        if "data" in state and state["data"] != data_fp:
            sys.exit("The saved run used different data files (data/ changed since the state was saved)")
        for key, current in (("lr_max", lr_max), ("lr_min", lr_min), ("warmup", warmup)):
            if key in state and state[key] != current:
                sys.exit(f"The saved run used a different {key} setting")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        step, start_epoch, best = state["step"], state["epoch"], state["best_val"]
        print(f"resuming after epoch {start_epoch} (step {step})")
    elif out_path.exists():
        print(f"note: {out_path.name} will be overwritten")

    model.train()
    t0 = time.time()
    total_replay, total_batches = 0, 0
    for ep in range(start_epoch, epochs):
        order = list(range(len(train)))
        random.Random(seed + ep).shuffle(order)
        replay_rng = random.Random(seed + 1 + ep)
        epoch_replay, epoch_batches = 0, 0
        for i in range(per_epoch):
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            step_loss = 0.0
            for j in range(accum):
                epoch_batches += 1
                total_batches += 1
                if replay_data is not None and replay_rng.random() < replay:
                    x, y = replay_batch(ep)
                    epoch_replay += 1
                    total_replay += 1
                else:
                    k = (i * accum + j) * bs
                    picks = [train[order[k + t]] for t in range(bs)]
                    x, y = make_batch(picks)
                with amp:
                    loss = model(x, y)[1] / accum
                loss.backward()
                step_loss += loss.item()
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if not math.isfinite(step_loss) or not math.isfinite(gnorm.item()):
                print(f"!! non-finite value at step {step}. Stopping.")
                sys.exit(1)
            opt.step()
            opt.zero_grad(set_to_none=True)
            if step % 25 == 0:
                print(
                    f"epoch {ep + 1}/{epochs} | step {step:4d}/{total} | "
                    f"loss {step_loss:.3f} | {time.time() - t0:.0f}s"
                )
            step += 1
        val_loss = evaluate()
        if not math.isfinite(val_loss):
            print(f"!! non-finite validation loss at epoch {ep + 1}. Stopping.")
            sys.exit(1)
        print(
            f">> epoch {ep + 1} done | val loss {val_loss:.3f} "
            f"| replay {epoch_replay}/{epoch_batches} microbatches ({epoch_replay / max(1, epoch_batches):.1%})"
        )
        if val_loss < best:
            best = val_loss
            save_checkpoint(
                out_path, model, cfg,
                kind="assistant", step=step, epoch=ep + 1, total_steps=total, val_loss=val_loss,
                seed=seed, mix=mix,
            )
            print(f"   best so far, saved -> {out_path.name}")
        if ep + 1 < epochs:
            save_checkpoint(
                state_path, model, cfg,
                kind="assistant", step=step, epoch=ep + 1, total_steps=total,
                val_loss=val_loss, best_val=best, optimizer=opt.state_dict(),
                seed=seed, mix=mix, lr_max=lr_max, lr_min=lr_min, warmup=warmup,
                data=data_fp,
            )
    state_path.unlink(missing_ok=True)
    if replay_data is not None:
        print(
            f"replay: {total_replay}/{total_batches} microbatches "
            f"({total_replay / max(1, total_batches):.1%})"
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("epochs", type=int, nargs="?", default=2)
    ap.add_argument("base", nargs="?")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--bs", type=int, default=None)
    ap.add_argument("--accum", type=int, default=None)
    ap.add_argument("--lr-max", type=float, default=None, help="peak learning rate of the SFT cosine")
    ap.add_argument("--lr-min", type=float, default=None, help="final learning rate of the SFT cosine")
    ap.add_argument("--warmup", type=int, default=None, help="warmup steps before the cosine decay")
    ap.add_argument("--replay", type=float, default=SFT_REPLAY,
                    help="share of raw-text microbatches from data/train.bin (0 disables)")
    ap.add_argument("--ai-share", type=float, default=AI_MAX_SHARE,
                    help="cap on AI-written alpaca share of supervised tokens")
    ap.add_argument("--math-share", type=float, default=MATH_MAX_SHARE,
                    help="cap on synthetic math share of supervised tokens")
    ap.add_argument("--no-decontam", dest="decontam", action="store_false",
                    help="skip the 13-gram decontamination of the SFT mix (not allowed for reported runs)")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = ap.parse_args()
    sft(args.epochs, args.base, args.resume, args.device, args.bs, args.accum,
        args.lr_max, args.lr_min, args.warmup, args.decontam, args.replay,
        args.ai_share, args.math_share, args.seed)


if __name__ == "__main__":
    main()
