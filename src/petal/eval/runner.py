import hashlib
import json
import math
import platform
import subprocess
import sys
import time
from dataclasses import asdict
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from lm_eval import simple_evaluate
from lm_eval.utils import handle_non_serializable

from petal.eval import PROTOCOL_VERSION
from petal.eval.registry import RESULTS_DIR, ROOT, SUITES_DIR, is_pinned, verify_native


def git_state(path):
    try:
        run = lambda *args: subprocess.run(
            ["git", "-C", str(path), *args], capture_output=True, text=True, check=True
        ).stdout.strip()
        status = run("status", "--porcelain", "--", ".", ":(exclude)results", ":(exclude)reports")
        return {"commit": run("rev-parse", "HEAD"), "dirty": bool(status)}
    except Exception:
        return {"commit": None, "dirty": None}


def package_version(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def package_versions():
    names = ["lm_eval", "torch", "transformers", "tokenizers", "datasets", "numpy", "safetensors"]
    return {name: package_version(name) for name in names}


def training_package_info():
    try:
        import petal
    except ImportError:
        import mini_llm as petal
    version_name = package_version("petal") or package_version("mini-llm")
    return {"version": version_name, **git_state(Path(petal.__file__).resolve().parents[2])}


def json_sha256(value):
    text = json.dumps(value, sort_keys=True, default=handle_non_serializable)
    return hashlib.sha256(text.encode()).hexdigest()


def text_sha256(text):
    return hashlib.sha256(text.encode()).hexdigest()


def build_target(model, device, batch_size, allow_unpinned):
    if model.kind == "hf":
        args = f"pretrained={model.pretrained},revision={model.revision},dtype=float32"
        if model.max_length:
            args += f",max_length={model.max_length}"
        if model.subfolder:
            args += f",subfolder={model.subfolder}"
        if model.trust_remote_code:
            args += ",trust_remote_code=True"
        return {"model": "hf", "model_args": args}, {}
    from petal.eval.backend import NativeLM

    checkpoint, fingerprints = verify_native(model, allow_unpinned)
    info = {**fingerprints, "checkpoint": model.checkpoint}
    lm = NativeLM.from_checkpoint(checkpoint, device, batch_size, name=model.name, info=info)
    return {"model": lm}, fingerprints


def metric_vector(primary, items):
    if "," in primary:
        metric, filter_name = primary.split(",", 1)
    else:
        metric, filter_name = primary, "none"
    out = []
    for item in items:
        if item.get("filter") != filter_name:
            continue
        raw = item.get(metric)
        if raw is None:
            continue
        weight = 1.0
        if metric == "bits_per_byte" and isinstance(raw, (list, tuple)) and len(raw) == 2:
            ll, count = raw
            if not count:
                continue
            value = -float(ll) / (float(count) * math.log(2))
            weight = float(count)
        elif isinstance(raw, bool):
            value = float(raw)
        elif isinstance(raw, (int, float)):
            value = float(raw)
        else:
            continue
        key = item.get("doc_hash") or f"doc:{item.get('doc_id')}"
        out.append({"key": key, "value": value, "weight": weight})
    return {"primary": primary, "metric": metric, "filter": filter_name, "items": out}


def build_vectors(suite, samples):
    tasks = {}
    for task in suite.get("tasks") or []:
        name = task.get("name")
        primary = task.get("primary")
        if not name or not primary:
            continue
        tasks[name] = metric_vector(primary, samples.get(name) or [])
    return {"tasks": tasks}


def save_run(directory, results, meta):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    data = dict(results)
    samples = data.pop("samples", {})
    (directory / "samples").mkdir()
    sample_hashes = {}
    for task, items in samples.items():
        text = "".join(json.dumps(item, default=handle_non_serializable) + "\n" for item in items)
        (directory / "samples" / f"{task}.jsonl").write_text(text)
        sample_hashes[task] = text_sha256(text)
    results_text = json.dumps(data, indent=2, default=handle_non_serializable)
    (directory / "results.json").write_text(results_text)
    vectors = build_vectors(meta.get("suite") or {}, samples)
    vectors_text = json.dumps(vectors, indent=2)
    (directory / "vectors.json").write_text(vectors_text)
    meta["artifacts"] = {
        "results_sha256": text_sha256(results_text),
        "vectors_sha256": text_sha256(vectors_text),
        "samples_sha256": sample_hashes,
    }
    (directory / "meta.json").write_text(json.dumps(meta, indent=2))


def run_suite(
    model,
    suite,
    device="cpu",
    allow_unpinned=False,
    require_clean=False,
    lm=None,
    task_manager=None,
    results_dir=RESULTS_DIR,
    suites_dir=SUITES_DIR,
):
    repo = git_state(ROOT)
    if require_clean and repo["dirty"] is not False:
        raise SystemExit("Refusing to run: the working tree must be clean and under git for reported numbers.")
    started = time.time()
    if lm is not None:
        target, fingerprints = {"model": lm}, {}
    else:
        target, fingerprints = build_target(model, device, suite.batch_size, allow_unpinned)
    if getattr(suite, "kind", "lm") == "chat":
        from petal.eval.chat import build_chat_tasks

        tasks = build_chat_tasks(suite, suites_dir)
    else:
        tasks = [t.name for t in suite.tasks]
    kwargs = dict(
        tasks=tasks,
        num_fewshot=suite.num_fewshot,
        batch_size=suite.batch_size,
        limit=suite.limit,
        device=device,
        log_samples=True,
    )
    if task_manager is not None:
        kwargs["task_manager"] = task_manager
    results = simple_evaluate(**target, **kwargs)
    provisional = (lm is not None and model.kind == "native") or not is_pinned(model)
    meta = {
        "protocol": PROTOCOL_VERSION,
        "model": asdict(model),
        "suite": asdict(suite),
        "suite_sha256": json_sha256(asdict(suite)),
        "device": device,
        "fingerprint": fingerprints,
        "allow_unpinned": allow_unpinned,
        "provisional": provisional,
        "lm_eval": package_version("lm_eval"),
        "packages": package_versions(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "petal_eval": repo,
        "petal": training_package_info(),
        "argv": list(sys.argv),
        "date": datetime.now().isoformat(timespec="seconds"),
        "duration_seconds": round(time.time() - started, 1),
    }
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    directory = Path(results_dir) / model.name / suite.name / stamp
    n = 1
    while directory.exists():
        n += 1
        directory = Path(results_dir) / model.name / suite.name / f"{stamp}-{n}"
    save_run(directory, results, meta)
    return directory
