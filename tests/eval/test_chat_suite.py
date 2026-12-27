import json
from pathlib import Path

import pytest

from petal.eval.chat import (
    extract_dates,
    extract_number,
    format_matches,
    load_chat_items,
    render_prompt,
    score_response,
)
from petal.eval.registry import load_suite
from petal.prompt import format_history, format_prompt


def suite_items(name):
    suite = load_suite("chat")
    task = next(t for t in suite.tasks if t.name == name)
    return suite, load_chat_items(task, Path("suites/chat"))


def test_chat_suite_is_frozen_and_complete():
    suite = load_suite("chat")
    assert suite.kind == "chat"
    assert suite.data_dir == "chat"
    assert suite.max_gen_toks == 128
    assert [t.name for t in suite.tasks] == [
        "identity", "format", "arithmetic", "word_problems", "dates", "uncertainty", "conversation"
    ]
    assert len(suite.data_sha256) == 64
    ids = []
    for task in suite.tasks:
        items = load_chat_items(task, Path("suites/chat"))
        ids.extend(item["id"] for item in items)
        assert items
        for item in items:
            assert item["check"]["kind"] in (
                "rules", "contains", "format", "numeric", "date", "uncertainty"
            )
    assert len(ids) == len(set(ids))


def test_rendered_prompts_match_training_format_exactly():
    _, identity = suite_items("identity")
    item = identity[0]
    assert render_prompt(item) == format_prompt(item["question"], item["system"])
    assert render_prompt(item).startswith("System: Today is ")
    assert render_prompt(item).endswith("\nUser: " + item["question"] + "\nAssistant:")

    _, conversations = suite_items("conversation")
    item = conversations[0]
    expected = format_history(
        item["system"], [tuple(turn) for turn in item["history"]] + [(item["question"], None)]
    )
    assert render_prompt(item) == expected
    assert "User: My name is Mila.\nAssistant: Nice to meet you, Mila." in expected


def test_chat_suite_prompts_are_held_out_from_training_generators():
    from petal import math_data
    from petal.identity import arithmetic_pairs, identity_pairs
    from petal.system_prompts import UNCERTAINTY_PAIRS, date_pairs, variation_pairs

    _, identity = suite_items("identity")
    train_identity = {q for q, _ in identity_pairs(150, repeat=15)}
    assert not ({item["question"] for item in identity} & train_identity)

    _, formats = suite_items("format")
    train_variations = {(s, q) for s, q, _ in variation_pairs(1)}
    assert not ({(item["system"], item["question"]) for item in formats} & train_variations)

    _, arithmetic = suite_items("arithmetic")
    train_math = {q for q, _ in math_data.synthetic_pairs(75000)}
    train_arithmetic = {q for q, _ in arithmetic_pairs()}
    assert not ({item["question"] for item in arithmetic} & (train_math | train_arithmetic))

    _, stories = suite_items("word_problems")
    train_stories = {q for q, _ in math_data.story_pairs(20000)}
    assert not ({item["question"] for item in stories} & train_stories)

    _, dates = suite_items("dates")
    train_dates = set(date_pairs(400))
    assert not ({(item["system"], item["question"]) for item in dates} & train_dates)

    _, uncertain = suite_items("uncertainty")
    trained_questions = {q for _, q, _ in UNCERTAINTY_PAIRS}
    assert not ({item["question"] for item in uncertain} & trained_questions)


def test_numeric_extraction_is_robust():
    assert extract_number("The answer is 42.") == 42
    assert extract_number("So the final result is 1,234.") == 1234
    assert extract_number("= -7") == -7
    assert extract_number("A negative number: -12.5.") == -12.5
    assert extract_number("no digits here") is None
    item = {"check": {"kind": "numeric", "value": 24}}
    assert score_response(item, "39 - 15 = 24.") == 1.0
    assert score_response(item, "I think it is 24, not 25.") == 0.0
    assert score_response(item, "no idea") == 0.0


def test_format_metric_handles_lists_words_sentences_and_code():
    bullets = {"spec": "bullets", "count": 3}
    assert format_matches("Here you go:\n- one\n- two\n- three", bullets)
    assert not format_matches("- one\n- two", bullets)
    strict = {"spec": "bullets", "count": 2, "strict": True}
    assert format_matches("- one\n- two", strict)
    assert not format_matches("Here you go:\n- one\n- two", strict)
    numbered = {"spec": "numbered", "count": 3, "strict": True}
    assert format_matches("1. one\n2. two\n3. three", numbered)
    assert not format_matches("1) one\n2) two", numbered)
    assert format_matches("Cold", {"spec": "words", "count": 1})
    assert format_matches("Water, light, soil", {"spec": "words", "count": 3})
    assert not format_matches("Water, light, soil, air", {"spec": "words", "count": 3})
    assert format_matches("Ice is light. It floats.", {"spec": "sentences", "max": 2})
    assert not format_matches("Ice is light. It floats. Water is dense.", {"spec": "sentences", "max": 2})
    code = {"spec": "code_block", "language": "python", "strict": True}
    assert format_matches("```python\nx = 1\n```", code)
    assert not format_matches("Here:\n```python\nx = 1\n```", code)
    assert not format_matches("```javascript\nx = 1\n```", code)
    loose = {"spec": "code_block", "language": "sql", "strict": False}
    assert format_matches("Query:\n```sql\nSELECT 1;\n```", loose)


def test_date_extraction_handles_common_formats():
    assert str(next(iter(extract_dates("Today is 2026-03-14.")))) == "2026-03-14"
    assert extract_dates("March 14, 2026") == extract_dates("2026-03-14")
    assert extract_dates("14 March 2026") == extract_dates("2026-03-14")
    item = {"check": {"kind": "date", "value": "2026-03-14"}}
    assert score_response(item, "Today is 2026-03-14.") == 1.0
    assert score_response(item, "It is March 14, 2026.") == 1.0
    assert score_response(item, "Today is 2026-03-15.") == 0.0


def test_uncertainty_contains_and_rules_metrics():
    uncertain = {"check": {"kind": "uncertainty"}}
    assert score_response(uncertain, "I don't know that.") == 1.0
    assert score_response(uncertain, "I don\u2019t know that.") == 1.0
    assert score_response(uncertain, "I cannot predict the future.") == 1.0
    assert score_response(uncertain, "The answer is 12.") == 0.0
    contains = {"check": {"kind": "contains", "accepted": ["teal"]}}
    assert score_response(contains, "Your favorite color is Teal.") == 1.0
    assert score_response(contains, "I forgot.") == 0.0
    rules = {"check": {"kind": "rules", "required": [r"\bno\b", "petal"], "forbidden": [r"\byes\b"]}}
    assert score_response(rules, "No, I'm Petal.") == 1.0
    assert score_response(rules, "Yes, I'm Petal.") == 0.0
    assert score_response(rules, "No, I'm GPT.") == 0.0


def test_validate_item_rejects_malformed_fields():
    from petal.eval.chat import validate_item

    base = {"id": "x", "question": "Q", "target": "T", "check": {"kind": "contains", "accepted": ["t"]}}
    validate_item(dict(base), "x:1")
    with pytest.raises(ValueError):
        validate_item({**base, "question": 3}, "x:1")
    with pytest.raises(ValueError):
        validate_item({**base, "history": [["Q", None]]}, "x:1")
    with pytest.raises(ValueError):
        validate_item({**base, "check": {"kind": "contains", "accepted": "t"}}, "x:1")
    with pytest.raises(ValueError):
        validate_item({**base, "check": {"kind": "numeric", "value": float("nan")}}, "x:1")
    with pytest.raises(ValueError):
        validate_item({**base, "check": {"kind": "date", "value": "not-a-date"}}, "x:1")


def test_build_chat_tasks_reads_frozen_files(tmp_path):
    from petal.eval.chat import build_chat_tasks

    suite = load_suite("chat")
    tasks = build_chat_tasks(suite)
    assert [task.task_name for task in tasks] == [t.name for t in suite.tasks]
    assert tasks[0].doc_to_text({"system": "S", "question": "Q", "history": []}) == "System: S\nUser: Q\nAssistant:"


def test_chat_suite_runs_through_eval_and_report_pipeline(tmp_path, tokenizer):
    torch = pytest.importorskip("torch")
    from petal.checkpoints import save_checkpoint
    from petal.config import Cfg
    from petal.eval.backend import NativeLM
    from petal.eval.registry import Model
    from petal.eval.report import build_report
    from petal.eval.runner import run_suite
    from petal.model import LLM

    torch.manual_seed(0)
    cfg = Cfg(vocab=tokenizer.get_vocab_size(), dim=32, layers=2, heads=2, ffn=64, ctx=96)
    model = LLM(cfg)
    save_checkpoint(tmp_path / "m.pt", model, cfg, kind="base")
    tokenizer.save(str(tmp_path / "tok.json"))
    lm = NativeLM.from_checkpoint(tmp_path / "m.pt", "cpu", batch_size=2, name="tiny")

    data = tmp_path / "suites" / "tiny"
    data.mkdir(parents=True)
    items = [
        {
            "id": "tiny-1",
            "system": None,
            "question": "Hi",
            "target": "Hello.",
            "check": {"kind": "contains", "accepted": ["hello"]},
        },
        {
            "id": "tiny-2",
            "system": None,
            "question": "Bye",
            "target": "Goodbye.",
            "check": {"kind": "uncertainty"},
        },
    ]
    (data / "tiny.jsonl").write_text("".join(json.dumps(item) + "\n" for item in items))
    (tmp_path / "suites" / "tiny.yaml").write_text(
        "name: tiny\nkind: chat\ndescription: Tiny test suite.\ndata_dir: tiny\n"
        "max_gen_toks: 2\nnum_fewshot: 0\nlimit: null\nbatch_size: 2\n"
        "tasks:\n  - {name: tiny, file: tiny.jsonl, primary: acc, chance: null}\n"
    )
    suite = load_suite("tiny", tmp_path / "suites")
    registered = Model(
        name="tiny",
        kind="native",
        family="tiny",
        params=100,
        non_embedding_params=80,
        tokens_seen=100,
        checkpoint="m.pt",
    )
    run_dir = run_suite(
        registered,
        suite,
        device="cpu",
        lm=lm,
        results_dir=tmp_path / "results",
        suites_dir=tmp_path / "suites",
    )
    results = json.loads((run_dir / "results.json").read_text())
    assert "acc,none" in results["results"]["tiny"]
    assert "acc_stderr,none" in results["results"]["tiny"]
    vectors = json.loads((run_dir / "vectors.json").read_text())
    assert len(vectors["tasks"]["tiny"]["items"]) == 2
    assert all(item["value"] in (0.0, 1.0) for item in vectors["tasks"]["tiny"]["items"])
    meta = json.loads((run_dir / "meta.json").read_text())
    assert meta["suite"]["data_sha256"] == suite.data_sha256
    report = build_report(
        "tiny",
        results_dir=tmp_path / "results",
        reports_dir=tmp_path / "reports",
        registry={"tiny": registered},
        suites_dir=tmp_path / "suites",
    )
    text = report.read_text()
    assert "tiny" in text
