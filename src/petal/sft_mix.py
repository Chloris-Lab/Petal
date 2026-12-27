from petal.decontam import contamination_set, contaminated
from petal.identity import arithmetic_pairs, identity_pairs
from petal.sft_utils import (
    cap_share,
    conversation_segments,
    encode,
    flatten_groups,
    pair_segments,
    prompt_builder,
    supervised_tokens,
    validate_share,
)
from petal.system_prompts import MATH_SYSTEM_PROMPT, date_pairs, variation_pairs

AI_MAX_SHARE = 0.15
IDENTITY_REPEAT = 15
VARIATION_REPEAT = 5
DATE_COUNT = 400


def load_example_groups(tok, eos, ctx, with_system, chat_only=False, decontam=True,
                        ai_share=AI_MAX_SHARE):
    from petal import sft as sft_module
    validate_share("--ai-share", ai_share)
    bad = contamination_set() if decontam else None
    if bad is not None:
        print(f"decontamination index: {len(bad)} n-grams (SFT)")
    build = prompt_builder(with_system, 7)
    dolly_plain, dolly_context = sft_module.dolly_pairs()
    no_robots, no_robots_multi = sft_module.no_robots_pairs()
    oasst, oasst_multi = sft_module.oasst_pairs()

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
                [pair_segments(build(MATH_SYSTEM_PROMPT), q, a) for q, a in clean(sft_module.gsm8k_pairs())],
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
        [pair_segments(build(), q, a) for q, a in clean(sft_module.alpaca_pairs())],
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
            [
                pair_segments(build(), q, a)
                for q, a in identity_pairs(size, repeat=IDENTITY_REPEAT) + arithmetic_pairs()
            ],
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
