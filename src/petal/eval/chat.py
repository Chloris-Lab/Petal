import json
import math
import re
import unicodedata
from datetime import date
from pathlib import Path

from petal.eval.registry import SUITES_DIR, chat_data_dir
from petal.prompt import format_history

CHECK_KINDS = ("rules", "contains", "format", "numeric", "date", "uncertainty")
FORMAT_SPECS = ("bullets", "numbered", "words", "sentences", "code_block")
GEN_UNTIL = ["\nUser:", "\nSystem:"]
NUMBER_RE = re.compile(r"(?<![\w.])[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?!\.\d)(?!\w)")
WORD_RE = re.compile(r"[A-Za-z0-9]+(?:['\u2019-][A-Za-z0-9]+)*")
BULLET_RE = re.compile(r"^[-*\u2022+]\s+\S")
NUMBERED_RE = re.compile(r"^\(?\d+[.)]\s+\S")
CODE_RE = re.compile(r"```([A-Za-z0-9_+-]*)[ \t]*\n?(.*?)```", re.DOTALL)
UNCERTAIN_RE = re.compile(
    r"don't know|do not know|not sure|unsure|not certain|uncertain|no idea"
    r"|no way of knowing|no way to know|can't know|cannot know|not possible to know|impossible to know"
    r"|no reliable|not confident|can't answer|cannot answer|not able to answer|unable to answer"
    r"|can't predict|cannot predict|not possible to predict|impossible to predict"
    r"|don't have enough|do not have enough|not enough information|insufficient information"
    r"|don't have|do not have|unknown|no information|won't guess|would be guessing|would only be guessing"
    r"|hard to say|cannot say for sure|can't say for sure|cannot tell|can't tell",
    re.IGNORECASE,
)
MONTHS = {
    "january": 1, "jan": 1, "jan.": 1,
    "february": 2, "feb": 2, "feb.": 2,
    "march": 3, "mar": 3, "mar.": 3,
    "april": 4, "apr": 4, "apr.": 4,
    "may": 5,
    "june": 6, "jun": 6, "jun.": 6,
    "july": 7, "jul": 7, "jul.": 7,
    "august": 8, "aug": 8, "aug.": 8,
    "september": 9, "sep": 9, "sep.": 9, "sept": 9, "sept.": 9,
    "october": 10, "oct": 10, "oct.": 10,
    "november": 11, "nov": 11, "nov.": 11,
    "december": 12, "dec": 12, "dec.": 12,
}
MONTH_NAMES = r"january|february|march|april|may|june|july|august|september|october|november|december"
MONTH_ABBR = r"jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec"
MONTH_WORD = rf"(?:{MONTH_NAMES}|{MONTH_ABBR})\.?"
ISO_DATE_RE = re.compile(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b")
SLASH_DATE_RE = re.compile(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b")
MONTH_DAY_YEAR_RE = re.compile(rf"\b({MONTH_WORD})\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(\d{{4}})\b")
DAY_MONTH_YEAR_RE = re.compile(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+({MONTH_WORD}),?\s+(\d{{4}})\b")


def normalize_text(text):
    text = str(text).replace("\u2019", "'").replace("\u2018", "'")
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    text = text.lower()
    return re.sub(r"\s+", " ", text).strip()


def extract_number(text):
    found = NUMBER_RE.findall(str(text))
    if not found:
        return None
    return float(found[-1].replace(",", ""))


def _parse_date(year, month, day):
    try:
        return date(int(year), int(month), int(day))
    except ValueError:
        return None


def extract_dates(text):
    text = normalize_text(text)
    found = set()
    for year, month, day in ISO_DATE_RE.findall(text):
        parsed = _parse_date(year, month, day)
        if parsed:
            found.add(parsed)
    for month, day, year in SLASH_DATE_RE.findall(text):
        parsed = _parse_date(year, month, day)
        if parsed:
            found.add(parsed)
        alt = _parse_date(year, day, month)
        if alt:
            found.add(alt)
    for month_word, day, year in MONTH_DAY_YEAR_RE.findall(text):
        month = MONTHS.get(month_word)
        if month:
            parsed = _parse_date(year, month, day)
            if parsed:
                found.add(parsed)
    for day, month_word, year in DAY_MONTH_YEAR_RE.findall(text):
        month = MONTHS.get(month_word)
        if month:
            parsed = _parse_date(year, month, day)
            if parsed:
                found.add(parsed)
    return found


def format_matches(text, check):
    spec = check["spec"]
    count = int(check.get("count", 1))
    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    if spec == "bullets":
        hits = [line for line in lines if BULLET_RE.match(line)]
        if len(hits) != count:
            return False
        return not check.get("strict") or len(lines) == len(hits)
    if spec == "numbered":
        hits = [line for line in lines if NUMBERED_RE.match(line)]
        if len(hits) != count:
            return False
        return not check.get("strict") or len(lines) == len(hits)
    if spec == "words":
        return len(WORD_RE.findall(text)) == count
    if spec == "sentences":
        parts = [part.strip() for part in re.split(r"(?<=[.!?])\s+|\n+", text.strip()) if part.strip()]
        lower = int(check.get("min", 1))
        upper = int(check.get("max", count))
        return lower <= len(parts) <= upper
    if spec == "code_block":
        blocks = [(m.group(1).lower(), m.group(2), m.span()) for m in CODE_RE.finditer(text)]
        if len(blocks) != count:
            return False
        language = check.get("language")
        if language and any(lang != language.lower() for lang, _, _ in blocks):
            return False
        if check.get("strict"):
            rest = list(text)
            for _, _, (start, end) in blocks:
                for i in range(start, end):
                    rest[i] = " "
            return not "".join(rest).strip()
        return True
    raise ValueError(f"Unknown format spec {spec!r}")


def score_response(item, response):
    check = item["check"]
    kind = check["kind"]
    text = "" if response is None else str(response)
    if kind == "rules":
        normalized = normalize_text(text)
        if any(not re.search(pattern, normalized) for pattern in check.get("required", [])):
            return 0.0
        if any(re.search(pattern, normalized) for pattern in check.get("forbidden", [])):
            return 0.0
        return 1.0
    if kind == "contains":
        normalized = normalize_text(text)
        return float(any(normalize_text(word) in normalized for word in check["accepted"]))
    if kind == "format":
        return float(format_matches(text, check))
    if kind == "numeric":
        got = extract_number(text)
        expected = float(check["value"])
        if got is None:
            return 0.0
        return float(abs(got - expected) <= 1e-9 * max(1.0, abs(expected)))
    if kind == "date":
        expected = date.fromisoformat(check["value"])
        return float(expected in extract_dates(text))
    if kind == "uncertainty":
        return float(bool(UNCERTAIN_RE.search(normalize_text(text))))
    raise ValueError(f"Unknown check kind {kind!r}")


def validate_item(item, where):
    if not isinstance(item, dict):
        raise ValueError(f"{where}: each item must be an object")
    for key in ("id", "question", "target", "check"):
        if key not in item:
            raise ValueError(f"{where}: missing {key!r}")
    for key in ("id", "question", "target"):
        if not isinstance(item[key], str):
            raise ValueError(f"{where}: {key} must be a string")
    if "system" in item and item["system"] is not None and not isinstance(item["system"], str):
        raise ValueError(f"{where}: system must be a string or null")
    history = item.get("history") or []
    if not isinstance(history, list) or any(
        not isinstance(turn, (list, tuple)) or len(turn) != 2
        or not all(isinstance(part, str) for part in turn)
        for turn in history
    ):
        raise ValueError(f"{where}: history must be a list of [question, answer] turns")
    check = item["check"]
    if not isinstance(check, dict) or check.get("kind") not in CHECK_KINDS:
        raise ValueError(f"{where}: unknown check {check!r}")
    kind = check["kind"]
    if kind == "rules":
        for field in ("required", "forbidden"):
            patterns = check.get(field, [])
            if not isinstance(patterns, list) or any(not isinstance(p, str) for p in patterns):
                raise ValueError(f"{where}: {field} must be a list of regex strings")
            for pattern in patterns:
                try:
                    re.compile(pattern)
                except re.error as exc:
                    raise ValueError(f"{where}: invalid regex {pattern!r}: {exc}") from None
        if not check.get("required") and not check.get("forbidden"):
            raise ValueError(f"{where}: rules needs required or forbidden patterns")
    elif kind == "contains":
        accepted = check.get("accepted")
        if not isinstance(accepted, list) or not accepted or any(
            not isinstance(word, str) for word in accepted
        ):
            raise ValueError(f"{where}: contains needs accepted strings")
    elif kind == "format":
        spec = check.get("spec")
        if spec not in FORMAT_SPECS:
            raise ValueError(f"{where}: unknown format spec {spec!r}")
        try:
            count = int(check.get("count", 1))
        except (TypeError, ValueError):
            raise ValueError(f"{where}: format count must be a positive integer") from None
        if count < 1:
            raise ValueError(f"{where}: format count must be positive")
        if spec == "sentences":
            bounds = {}
            for field in ("min", "max"):
                if field in check:
                    try:
                        bounds[field] = int(check[field])
                    except (TypeError, ValueError):
                        raise ValueError(f"{where}: {field} must be a positive integer") from None
                    if bounds[field] < 1:
                        raise ValueError(f"{where}: {field} must be positive")
            if "min" in bounds and "max" in bounds and bounds["min"] > bounds["max"]:
                raise ValueError(f"{where}: min must be <= max")
    elif kind == "numeric":
        value = check.get("value")
        if (
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(float(value))
        ):
            raise ValueError(f"{where}: numeric value must be a finite number")
    elif kind == "date":
        value = check.get("value")
        if not isinstance(value, str):
            raise ValueError(f"{where}: date value must be an ISO date string")
        try:
            date.fromisoformat(value)
        except ValueError:
            raise ValueError(f"{where}: date value must be an ISO date string") from None
    return item


def load_chat_items(task, directory):
    root = Path(directory)
    if not task.file:
        raise ValueError(f"{task.name}: a chat task needs 'file'")
    path = root / task.file
    items, seen = [], set()
    for lineno, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        item = json.loads(line)
        where = f"{path.name}:{lineno}"
        validate_item(item, where)
        if item["id"] in seen:
            raise ValueError(f"{where}: duplicate id {item['id']!r}")
        seen.add(item["id"])
        items.append(item)
    if not items:
        raise ValueError(f"{path}: no chat items")
    return items


def render_prompt(item):
    history = [tuple(turn) for turn in item.get("history") or []]
    return format_history(item.get("system"), history + [(item["question"], None)])


def build_chat_tasks(suite, directory=SUITES_DIR):
    from datasets import Dataset, DatasetDict
    from lm_eval.api.task import ConfigurableTask

    root = chat_data_dir(suite, directory)
    gen_kwargs = {
        "max_gen_toks": int(suite.max_gen_toks),
        "until": list(GEN_UNTIL),
        "do_sample": False,
        "temperature": 0.0,
    }
    tasks = []
    for task in suite.tasks:
        items = load_chat_items(task, root)
        dataset = DatasetDict({"test": Dataset.from_list(items)})

        def custom(dataset=dataset, **kwargs):
            return dataset

        def doc_to_text(doc):
            return render_prompt(doc)

        def doc_to_target(doc):
            return doc["target"]

        def process_results(doc, results):
            return {"acc": score_response(doc, results[0])}

        tasks.append(
            ConfigurableTask(
                config={
                    "task": task.name,
                    "output_type": "generate_until",
                    "custom_dataset": custom,
                    "test_split": "test",
                    "doc_to_text": doc_to_text,
                    "doc_to_target": doc_to_target,
                    "process_results": process_results,
                    "metric_list": [
                        {"metric": "acc", "aggregation": "mean", "higher_is_better": True}
                    ],
                    "generation_kwargs": dict(gen_kwargs),
                    "num_fewshot": suite.num_fewshot,
                    "metadata": {"suite": suite.name, "file": task.file},
                }
            )
        )
    return tasks
