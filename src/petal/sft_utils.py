import random
import re
import sys

import torch

from petal.prompt import DEFAULT_SYSTEM_PROMPT, build_system_prompt, format_prompt
from petal.system_prompts import SYSTEM_PARAPHRASES, sample_date

DATE_SHARE = 0.9
PARAPHRASE_SHARE = 0.15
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
