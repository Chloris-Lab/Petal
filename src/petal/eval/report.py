import json
import math
from pathlib import Path

from petal.eval import PROTOCOL_VERSION
from petal.eval.registry import REPORTS_DIR, RESULTS_DIR, SUITES_DIR, is_pinned, load_registry, load_suite
from petal.eval.plots import (
    FALLBACK_COLORS,
    MODEL_COLORS,
    human_number,
    legend_entries,
    model_colors,
    plot_scores,
    short_name,
)


def suite_signature(suite):
    if isinstance(suite, dict):
        tasks = suite.get("tasks") or []
        base = (
            suite.get("name"),
            suite.get("num_fewshot"),
            suite.get("limit"),
            tuple((t.get("name"), t.get("primary"), t.get("chance")) for t in tasks),
        )
        if suite.get("kind", "lm") == "chat":
            return base + ("chat", suite.get("max_gen_toks"), suite.get("data_sha256"))
        return base
    base = (
        suite.name,
        suite.num_fewshot,
        suite.limit,
        tuple((t.name, t.primary, t.chance) for t in suite.tasks),
    )
    if getattr(suite, "kind", "lm") == "chat":
        return base + ("chat", suite.max_gen_toks, suite.data_sha256)
    return base


def run_provisional(meta, model):
    if "provisional" in meta:
        return bool(meta["provisional"])
    if model is None:
        return bool(meta.get("allow_unpinned"))
    return not is_pinned(model)


def latest_runs(results_dir=RESULTS_DIR, suite=None, protocol=PROTOCOL_VERSION, registry=None):
    best = {}
    for meta_path in sorted(Path(results_dir).glob("*/*/*/meta.json")):
        run = meta_path.parent
        try:
            meta = json.loads(meta_path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if protocol is not None and meta.get("protocol") != protocol:
            continue
        if suite is not None and suite_signature(meta.get("suite") or {}) != suite_signature(suite):
            continue
        key = (run.parents[1].name, run.parents[0].name)
        model = registry.get(key[0]) if registry else None
        provisional = (
            run_provisional(meta, model)
            if model
            else bool(meta.get("provisional") or meta.get("allow_unpinned"))
        )
        entry = best.setdefault(key, {"pinned": None, "provisional": None})
        entry["provisional" if provisional else "pinned"] = run
    return {key: entry["pinned"] or entry["provisional"] for key, entry in best.items()}


def number(value):
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def metric(results, task, name):
    entry = results["results"].get(task, {})
    if "," in name:
        base, specific = name.split(",", 1)
        return number(entry.get(name)), number(entry.get(f"{base}_stderr,{specific}"))
    return number(entry.get(f"{name},none")), number(entry.get(f"{name}_stderr,none"))


def load_vectors(run):
    path = Path(run) / "vectors.json"
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text()).get("tasks", {})
    except (OSError, json.JSONDecodeError):
        return {}


def collect(suite, registry, results_dir=RESULTS_DIR):
    rows = []
    runs = latest_runs(results_dir, suite=suite, registry=registry)
    for (model_name, suite_name), run in runs.items():
        if suite_name != suite.name or model_name not in registry:
            continue
        results = json.loads((run / "results.json").read_text())
        meta = json.loads((run / "meta.json").read_text())
        model = registry[model_name]
        rows.append(
            {
                "model": model,
                "meta": meta,
                "run": run.name,
                "path": run,
                "date": (meta.get("date") or "").replace("T", " "),
                "scores": {t.name: metric(results, t.name, t.primary) for t in suite.tasks},
                "vectors": load_vectors(run),
            }
        )
    order = list(registry)
    rows.sort(key=lambda r: order.index(r["model"].name))
    return rows


def eval_state(meta):
    for key in ("petal_eval", "mini_eval", "mini_llm_eval"):
        if isinstance(meta.get(key), dict):
            return meta[key]
    return {}


def consistency_warnings(rows):
    warnings = []
    for label, getter in [
        ("lm-eval version", lambda m: m["lm_eval"]),
        ("protocol version", lambda m: m["protocol"]),
        ("few-shot count", lambda m: m["suite"]["num_fewshot"]),
        ("example limit", lambda m: m["suite"]["limit"]),
        ("device", lambda m: m["device"]),
    ]:
        values = sorted({str(getter(r["meta"])) for r in rows})
        if len(values) > 1:
            warnings.append(f"Runs use different values of **{label}**: {', '.join(values)}.")
    if any(eval_state(r["meta"]).get("dirty") is not False for r in rows):
        warnings.append("Some runs come from a modified or untracked working tree.")
    if any(run_provisional(r["meta"], r.get("model")) for r in rows):
        warnings.append(
            "Some runs evaluated a local checkpoint without a sha256 pin in models.yaml "
            "(provisional numbers)."
        )
    if any(r["meta"]["suite"]["limit"] for r in rows):
        warnings.append("Some runs use only the first examples of each benchmark (limit set).")
    return warnings


def format_cell(value, stderr):
    if value is None:
        return ""
    return f"{value:.3f} ± {stderr:.3f}" if stderr is not None else f"{value:.3f}"


def markdown_table(suite, rows):
    header = ["Model", "Run date", "Non-embedding params", "Tokens seen"] + [
        f"{t.name} ({t.primary})" for t in suite.tasks
    ]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for r in rows:
        m = r["model"]
        cells = [
            m.name,
            r["date"],
            f"{m.non_embedding_params / 1e6:.1f}M",
            f"{m.tokens_seen / 1e9:.2f}B" if m.tokens_seen is not None else "unknown",
        ]
        cells += [format_cell(*r["scores"][t.name]) for t in suite.tasks]
        lines.append("| " + " | ".join(cells) + " |")
    chance = ["Random guessing", "", "", ""] + ["" if t.chance is None else f"{t.chance:.3f}" for t in suite.tasks]
    lines.append("| " + " | ".join(chance) + " |")
    return "\n".join(lines)


def paired_stats(a, b, task_name):
    va = (a.get("vectors") or {}).get(task_name)
    vb = (b.get("vectors") or {}).get(task_name)
    if not va or not vb:
        return None
    items_a = {
        item["key"]: (float(item["value"]), float(item.get("weight", 1.0)))
        for item in va.get("items", [])
    }
    items_b = {
        item["key"]: (float(item["value"]), float(item.get("weight", 1.0)))
        for item in vb.get("items", [])
    }
    shared = [key for key in items_a if key in items_b]
    if len(shared) < 2:
        return None
    diffs = [items_a[key][0] - items_b[key][0] for key in shared]
    weights = [items_a[key][1] for key in shared]
    total = sum(weights)
    if total <= 0:
        return None
    mean = sum(w * d for w, d in zip(weights, diffs)) / total
    n = len(diffs)
    variance = sum(w * (d - mean) ** 2 for w, d in zip(weights, diffs)) / total
    if n > 1:
        variance *= n / (n - 1)
    squares = sum(w * w for w in weights)
    effective = (total * total / squares) if squares else n
    stderr = math.sqrt(max(variance, 0.0) / max(effective, 1.0))
    return mean, stderr, n


def format_paired(stats):
    if stats is None:
        return ""
    diff, se, _ = stats
    return f"{diff:+.3f} ± {se:.3f}"


def paired_table(suite, rows, base_row):
    others = [r for r in rows if r is not base_row]
    if not others:
        return None
    header = ["Model"] + [f"{t.name} ({t.primary})" for t in suite.tasks]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    any_cell = False
    for r in others:
        cells = [r["model"].name]
        for t in suite.tasks:
            stats = paired_stats(r, base_row, t.name)
            any_cell = any_cell or stats is not None
            cells.append(format_paired(stats))
        lines.append("| " + " | ".join(cells) + " |")
    if not any_cell:
        return None
    return "\n".join(lines)


BASE_FORMAT_NOTE = "The assistant is evaluated in base format, not a verdict of chat quality."
CHAT_BASE_NOTE = "Every checkpoint answers the same frozen chat prompts with greedy decoding."


def write_report(suite, rows, reports_dir, stem, with_base=False):
    tokens_png = plot_scores(suite, rows, "tokens_seen", "tokens seen", reports_dir / f"{stem}_vs_tokens.png")
    params_png = plot_scores(
        suite, rows, "non_embedding_params", "non-embedding parameters", reports_dir / f"{stem}_vs_params.png"
    )
    meta = rows[0]["meta"]
    parts = [
        f"# Results: {suite.name}",
        "",
        suite.description,
        "",
        f"Protocol v{meta.get('protocol', '?')}, lm-eval {meta.get('lm_eval', '?')}, {suite.num_fewshot}-shot. "
        "Values are the primary metric of each task with their standard error, from the "
        "latest run of each model.",
        "",
    ]
    if with_base:
        note = CHAT_BASE_NOTE if getattr(suite, "kind", "lm") == "chat" else BASE_FORMAT_NOTE
        parts += [f"> {note}", ""]
    warnings = consistency_warnings(rows)
    if warnings:
        parts += ["> **Warnings**", ">"] + [f"> - {w}" for w in warnings] + [""]
    parts += [markdown_table(suite, rows), ""]
    base_row = next((r for r in rows if r["model"].base), None)
    if with_base and base_row is not None:
        table = paired_table(suite, rows, base_row)
        if table:
            parts += [
                "## Paired differences",
                "",
                f"Model minus {base_row['model'].name} on the same test items, with the paired standard error. "
                "Runs without stored per-item vectors are left blank.",
                "",
                table,
                "",
            ]
    if tokens_png:
        parts += ["## Score against tokens seen", "", f"![]({tokens_png.name})", ""]
    if params_png:
        parts += ["## Score against non-embedding parameters", "", f"![]({params_png.name})", ""]
    out = reports_dir / f"{stem}.md"
    out.write_text("\n".join(parts))
    return out


def build_report(suite_name, results_dir=RESULTS_DIR, reports_dir=REPORTS_DIR, registry=None, suites_dir=SUITES_DIR):
    registry = registry or load_registry()
    suite = load_suite(suite_name, suites_dir)
    rows_all = collect(suite, registry, results_dir)
    if not rows_all:
        raise SystemExit(f"No results for suite {suite.name!r}. Run `petal-eval run {suite.name} MODEL` first.")
    reports_dir.mkdir(parents=True, exist_ok=True)
    views = [
        ("private", rows_all),
        ("public", [r for r in rows_all if r["model"].group != "mini" or r["model"].public]),
    ]
    written = []
    for suffix, view_rows in views:
        for variant in ("with_base", "without_base"):
            rows = (
                [r for r in view_rows if not r["model"].base]
                if variant == "without_base"
                else view_rows
            )
            if not rows:
                continue
            target = reports_dir / suffix / variant
            target.mkdir(parents=True, exist_ok=True)
            has_base = any(r["model"].base for r in rows)
            written.append(write_report(suite, rows, target, f"{suite.name}_{suffix}", with_base=has_base))
    return written[0] if written else None
