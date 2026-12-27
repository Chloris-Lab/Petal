import random
import re

MAX_TURNS = 4
GSM8K_MAX = 4000


def dolly_pairs(load_dataset):
    ds = load_dataset("databricks/databricks-dolly-15k", split="train")
    plain, with_context = [], []
    for d in ds:
        if d["context"].strip():
            with_context.append((f"{d['context'].strip()}\n\n{d['instruction']}", d["response"]))
        else:
            plain.append((d["instruction"], d["response"]))
    return plain, with_context


def no_robots_pairs(load_dataset):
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


def oasst_pairs(load_dataset):
    ds = load_dataset("OpenAssistant/oasst2", split="train")
    ds = [d for d in ds if d["lang"] == "en" and not d["deleted"] and d["review_result"]]
    by_parent = {}
    for d in ds:
        by_parent.setdefault(d["parent_id"], []).append(d)

    def top_reply(parent_id):
        replies = [c for c in by_parent.get(parent_id, []) if c["role"] == "assistant"]
        return (
            min(replies, key=lambda r: r["rank"] if r["rank"] is not None else 999)
            if replies
            else None
        )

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


def alpaca_pairs(load_dataset):
    ds = load_dataset("yahma/alpaca-cleaned", split="train")
    return [(d["instruction"], d["output"]) for d in ds if not d["input"].strip()]


def gsm8k_pairs(load_dataset):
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
