import argparse
import math
import random
import re
import sys
import time
from contextlib import nullcontext

import numpy as np
import torch
from datasets import load_dataset

from petal.checkpoints import (
    load_model,
    load_tokenizer,
    read_checkpoint,
    resolve_checkpoint,
    save_checkpoint,
)
from petal.config import DATA_DIR, model_stem, resolve_device, size_millions
from petal.pretrain import check_data_matches
from petal import math_data
from petal.identity import arithmetic_pairs, identity_pairs
from petal.prompt import DEFAULT_SYSTEM_PROMPT, build_system_prompt, format_prompt
from petal.decontam import contamination_set, contaminated
from petal.seeding import DEFAULT_SEED, seed_all
from petal.system_prompts import (
    MATH_SYSTEM_PROMPT,
    SYSTEM_PARAPHRASES,
    date_pairs,
    sample_date,
    variation_pairs,
)

VAL_SIZE = 500
MAX_TURNS = 4
AI_MAX_SHARE = 0.15
MATH_MAX_SHARE = 0.3
SFT_REPLAY = 0.15
IDENTITY_REPEAT = 15
VARIATION_REPEAT = 5
MATH_COUNT = 75_000
STORY_COUNT = 20_000
SKILL_COUNT = 10_000
DATE_COUNT = 400
DATE_SHARE = 0.9
PARAPHRASE_SHARE = 0.15
GSM8K_MAX = 4000
IDENTITY_LEAK = re.compile(
    r"open ?assistant|open-assistant|open_assistant|oasst|\blaion\b|chat ?gpt"
    r"|openai|chatgpt"
    r"|as an ai( language)? model"
    r"|i('m| am) (an? )?(ai|artificial intelligence|language model|large language model|virtual assistant)",
    re.IGNORECASE,
)


def validate_share(name, value):
    if not 0.0 <= value < 1.0:
        sys.exit(f"{name} must be in [0, 1)")


def adamw_param_groups(model, weight_decay):
    decay, nodecay = [], []
    for p in model.parameters():
        (decay if p.dim() >= 2 else nodecay).append(p)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": nodecay, "weight_decay": 0.0},
    ]


def print_mix(title, groups):
    total = sum(tokens for _, tokens in groups)
    print(f"{title}: {total / 1e6:.2f}M supervised tokens")
    for name, tokens in groups:
        share = tokens / total if total else 0.0
        print(f"  {name}: {tokens / 1e6:.2f}M | {share:.1%}")


def prompt_builder(with_system, seed):
    rng = random.Random(seed)

    def build(base=DEFAULT_SYSTEM_PROMPT):
        if not with_system:
            return None
        if base is DEFAULT_SYSTEM_PROMPT and rng.random() < PARAPHRASE_SHARE:
            base = rng.choice(SYSTEM_PARAPHRASES)
        if rng.random() >= DATE_SHARE:
            return base
        return build_system_prompt(base, date=sample_date(rng))

    return build


def dolly_pairs():
    ds = load_dataset("databricks/databricks-dolly-15k", split="train")
    plain, with_context = [], []
    for d in ds:
        if d["context"].strip():
            with_context.append((f"{d['context'].strip()}\n\n{d['instruction']}", d["response"]))
        else:
            plain.append((d["instruction"], d["response"]))
    return plain, with_context


def no_robots_pairs():
    ds = load_dataset("HuggingFaceH4/no_robots")
    split = "train_sft" if "train_sft" in ds else "train"
    pairs, conversations = [], []
    for d in ds[split]:
        msgs = [m for m in d["messages"] if m["role"] != "system"]
        turns = []
        for i in range(0, len(msgs) - 1, 2):
            question, answer = msgs[i], msgs[i + 1]
            if question["role"] != "user" or answer["role"] != "assistant" or not answer["content"].strip():
                break
            turns.append([question["content"], answer["content"]])
        if not turns:
            continue
        pairs.append(turns[0])
        if len(turns) >= 2:
            conversations.append(turns[:MAX_TURNS])
    return pairs, conversations


def oasst_pairs():
    ds = load_dataset("OpenAssistant/oasst2", split="train")
    ds = [d for d in ds if d["lang"] == "en" and not d["deleted"] and d["review_result"]]
    by_parent = {}
    for d in ds:
        by_parent.setdefault(d["parent_id"], []).append(d)

    def top_reply(parent_id):
        replies = [c for c in by_parent.get(parent_id, []) if c["role"] == "assistant"]
        return min(replies, key=lambda r: r["rank"] if r["rank"] is not None else 999) if replies else None

    def chain(start):
        turns, node = [], start
        while node is not None and len(turns) < MAX_TURNS:
            reply = top_reply(node["message_id"])
            if reply is None or reply["rank"] != 0 or not reply["text"].strip() or not node["text"].strip():
                break
            turns.append([node["text"], reply["text"]])
            followups = [
                c for c in by_parent.get(reply["message_id"], [])
                if c["role"] == "prompter" and c["text"].strip()
            ]
            node = min(followups, key=lambda c: (len(c["text"]), c["message_id"])) if followups else None
        return turns

    pairs, conversations = [], []
    for prompter in [d for d in ds if d["role"] == "prompter" and d["parent_id"] is None]:
        turns = chain(prompter)
        if not turns:
            continue
        pairs.append(turns[0])
        if len(turns) >= 2:
            conversations.append(turns)
    return pairs, conversations


def alpaca_pairs():
    ds = load_dataset("yahma/alpaca-cleaned", split="train")
    return [(d["instruction"], d["output"]) for d in ds if not d["input"].strip()]


def gsm8k_pairs():
    try:
        ds = load_dataset("openai/gsm8k", "main", split="train")
    except Exception:
        ds = load_dataset("gsm8k", "main", split="train")
    out = []
    for d in ds:
        raw = d["answer"]
        if "####" not in raw:
            continue
        steps, final = raw.rsplit("####", 1)
        steps = re.sub(r"<<[^>]*>>", "", steps).strip()
        final = final.strip().replace(",", "")
        if not steps or not final or final.count("-") > 0:
            continue
        if steps.count("\n") > 2 or len(d["question"].split()) > 80:
            continue
        out.append((d["question"].strip(), f"{steps} The answer is {final}."))
    random.Random(0).shuffle(out)
    return out[:GSM8K_MAX]


def conversation_segments(system, turns):
    segments = []
    if system:
        segments.append(("System: " + system.strip() + "\n", False))
    for index, (question, answer) in enumerate(turns):
        lead = "\n" if index else ""
        segments.append((f"{lead}User: {question.strip()}\nAssistant:", False))
        segments.append((" " + answer.strip(), True))
    return segments


def pair_segments(system, question, answer):
    return [(format_prompt(question, system), False), (" " + answer.strip(), True)]


def encode_segments(tok, segments, eos, ctx):
    ids, mask = [], []
    for text, supervised in segments:
        enc = tok.encode(text)
        ids.extend(enc.ids)
        mask.extend([supervised] * len(enc.ids))
        if supervised:
            ids.append(eos)
            mask.append(True)
    if not ids or len(ids) > ctx:
        return None
    return ids, mask


def encode(name, items, tok, eos, ctx, clean=True):
    kept = []
    for segments in items:
        if clean:
            has_leak = any(
                IDENTITY_LEAK.search(text) for text, supervised in segments if supervised
            )
            if has_leak:
                continue
        enc = encode_segments(tok, segments, eos, ctx)
        if enc:
            kept.append(enc)
    print(f"{name}: {len(kept)}/{len(items)} kept | {supervised_tokens(kept) / 1e6:.2f}M supervised tokens")
    return kept


def flatten_groups(groups):
    return [example for _, items in groups for example in items]


def load_example_groups(tok, eos, ctx, with_system, chat_only=False, decontam=True,
                        ai_share=AI_MAX_SHARE):
    validate_share("--ai-share", ai_share)
    bad = contamination_set() if decontam else None
    if bad is not None:
        print(f"decontamination index: {len(bad)} n-grams (SFT)")
    build = prompt_builder(with_system, 7)
    dolly_plain, dolly_context = dolly_pairs()
    no_robots, no_robots_multi = no_robots_pairs()
    oasst, oasst_multi = oasst_pairs()

    def clean(pairs):
        if bad is None:
            return pairs
        return [(q, a) for q, a in pairs if not contaminated(q, bad)]

    def clean_conversations(conversations):
        if bad is None:
            return conversations
        return [c for c in conversations if all(not contaminated(q, bad) for q, a in c)]

    sources = {"dolly": clean(dolly_plain), "no_robots": clean(no_robots), "oasst2": clean(oasst)}
    if with_system:
        sources["dolly with context"] = clean(dolly_context)
    groups = []
    for name, fn in sources.items():
        groups.append((name, encode(name, [pair_segments(build(), q, a) for q, a in fn], tok, eos, ctx)))
    if with_system and not chat_only:
        groups.append((
            "gsm8k",
            encode(
                "gsm8k",
                [pair_segments(build(MATH_SYSTEM_PROMPT), q, a) for q, a in clean(gsm8k_pairs())],
                tok, eos, ctx,
            ),
        ))
    for name, conversations in (("no_robots multi-turn", no_robots_multi), ("oasst2 multi-turn", oasst_multi)):
        if not with_system:
            continue
        groups.append((
            name,
            encode(
                name,
                [conversation_segments(build(), [tuple(t) for t in c]) for c in clean_conversations(conversations)],
                tok, eos, ctx,
            ),
        ))
    human = flatten_groups(groups)
    ai_candidates = encode(
        "alpaca",
        [pair_segments(build(), q, a) for q, a in clean(alpaca_pairs())],
        tok, eos, ctx,
    )
    ai = cap_share(human, ai_candidates, ai_share)
    human_tokens, ai_tokens = supervised_tokens(human), supervised_tokens(ai)
    total_tokens = human_tokens + ai_tokens
    ai_share_actual = ai_tokens / total_tokens if total_tokens else 0.0
    print(
        f"AI-written examples used: {len(ai)}/{len(ai_candidates)} "
        f"| {ai_share_actual:.1%} of chat supervised tokens"
    )
    return groups + [("alpaca", ai)]


def load_examples(tok, eos, ctx, with_system, chat_only=False, decontam=True,
                  ai_share=AI_MAX_SHARE):
    return flatten_groups(
        load_example_groups(
            tok, eos, ctx, with_system, chat_only=chat_only, decontam=decontam, ai_share=ai_share
        )
    )


def format_example_groups(tok, eos, ctx, with_system, size, decontam=True,
                          ai_share=AI_MAX_SHARE):
    build = prompt_builder(with_system, 8)
    chat_groups = load_example_groups(
        tok, eos, ctx, with_system, chat_only=True, decontam=decontam, ai_share=ai_share
    )
    extra_groups = [(
        "identity/arithmetic",
        encode(
            "identity and arithmetic",
            [pair_segments(build(), q, a) for q, a in identity_pairs(size, repeat=IDENTITY_REPEAT) + arithmetic_pairs()],
            tok, eos, ctx, clean=False,
        ),
    )]
    if with_system:
        extra_groups.append((
            "variations",
            encode(
                "variations",
                [pair_segments(system, q, a) for system, q, a in variation_pairs(VARIATION_REPEAT)],
                tok, eos, ctx, clean=False,
            ),
        ))
        extra_groups.append((
            "dates",
            encode(
                "dates",
                [pair_segments(system, q, a) for system, q, a in date_pairs(DATE_COUNT)],
                tok, eos, ctx, clean=False,
            ),
        ))
    return chat_groups, extra_groups


def format_examples(tok, eos, ctx, with_system, size, decontam=True, ai_share=AI_MAX_SHARE):
    chat_groups, extra_groups = format_example_groups(
        tok, eos, ctx, with_system, size, decontam=decontam, ai_share=ai_share
    )
    return flatten_groups(chat_groups), flatten_groups(extra_groups)


def supervised_tokens(items):
    return sum(sum(mask) for _, mask in items)


def cap_share_tagged(base_tokens, extras, share, seed=0):
    validate_share("--share", share)
    budget = int(base_tokens * share / (1 - share))
    extras = list(extras)
    random.Random(seed).shuffle(extras)
    kept, used = [], 0
    for name, ex in extras:
        n = sum(ex[1])
        if used + n > budget:
            continue
        kept.append((name, ex))
        used += n
    return kept


def cap_share(base, extras, share, seed=0):
    kept = cap_share_tagged(
        supervised_tokens(base), [(None, ex) for ex in extras], share, seed=seed
    )
    return [ex for _, ex in kept]


def batch_tensors(items, eos, dev):
    xs, ys = [], []
    for ids, mask in items:
        labels = [i if m else -100 for i, m in zip(ids, mask)]
        xs.append(ids[:-1])
        ys.append(labels[1:])
    n = max(len(x) for x in xs)
    x = torch.tensor([x + [eos] * (n - len(x)) for x in xs])
    y = torch.tensor([y + [-100] * (n - len(y)) for y in ys])
    return x.to(dev), y.to(dev)


@torch.no_grad()
def evaluate_items(model, items, bs, make_batch, amp):
    model.eval()
    total_loss, total_tokens = 0.0, 0
    for k in range(0, len(items), bs):
        x, y = make_batch(items[k : k + bs])
        with amp:
            _, loss = model(x, y)
        n = int((y != -100).sum().item())
        total_loss += loss.item() * n
        total_tokens += n
    model.train()
    return total_loss / max(1, total_tokens)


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
        check_data_matches(DATA_DIR / "meta.json", cfg, train_len=len(replay_data))
        print(f"replay: {replay:.0%} of microbatches are raw windows from train.bin")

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
                print(f"epoch {ep + 1}/{epochs} | step {step:4d}/{total} | loss {step_loss:.3f} | {time.time() - t0:.0f}s")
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
