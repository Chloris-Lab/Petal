import math

MODEL_COLORS = {
    "petal-1-150M": "#ffd21d",
    "petal-1-150M-base": "#ffe066",
    "petal-1-150M-local": "#fff3a0",
    "mini-llm-150M-base": "#d19c00",
    "gpt2-small": "#34d399",
    "SmolLM2-135M": "#fb923c",
    "pythia-160m-step143000": "#1d4ed8",
    "pythia-70m-step143000": "#60a5fa",
}
FALLBACK_COLORS = ["#f472b6", "#22d3ee", "#fb7185", "#4ade80", "#e879f9"]


def model_colors(rows):
    colors = {}
    fallback = 0
    for r in rows:
        name = r["model"].name
        if name in colors:
            continue
        colors[name] = MODEL_COLORS.get(name) or FALLBACK_COLORS[fallback % len(FALLBACK_COLORS)]
        if name not in MODEL_COLORS:
            fallback += 1
    return colors


def legend_entries(rows, colors):
    entries = []
    for r in rows:
        name = r["model"].name
        if name not in [entry[0] for entry in entries]:
            entries.append((name, colors[name]))
    return entries


def short_name(name):
    return name.replace("-step143000", "")


def human_number(n):
    n = float(n)
    for suffix, div in (("B", 1e9), ("M", 1e6), ("k", 1e3)):
        if abs(n) >= div * 0.9:
            return f"{n / div:.4g}{suffix}"
    return f"{n:.4g}"


def plot_scores(suite, rows, x_attr, xlabel, out_path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tasks = [t for t in suite.tasks if any(r["scores"][t.name][0] is not None for r in rows)]
    if not tasks:
        return None
    plt.rcParams.update(
        {
            "figure.facecolor": "#060709",
            "axes.facecolor": "#101218",
            "axes.edgecolor": "#1f242e",
            "axes.labelcolor": "#f5f3ec",
            "text.color": "#f5f3ec",
            "xtick.color": "#9a968c",
            "ytick.color": "#9a968c",
            "grid.color": "#1c1f26",
        }
    )
    colors = model_colors(rows)
    cols = min(3, len(tasks))
    nrows = -(-len(tasks) // cols)
    fig, axes = plt.subplots(nrows, cols, figsize=(5.4 * cols, 4 * nrows), squeeze=False)
    for ax, task in zip(axes.flat, tasks):
        ax.set_xscale("log")
        points = []
        known = []
        for r in rows:
            score = r["scores"][task.name]
            if score[0] is None:
                continue
            x = getattr(r["model"], x_attr)
            points.append((r["model"], x, score))
            if x is not None and x > 0:
                known.append(x)
        has_unknown = any(x is None or x <= 0 for _, x, _ in points)
        x_unknown = max(known) * 1.6 if known else 1.0
        if known:
            left = min(known) * 0.6
            right = x_unknown * 1.6 if has_unknown else max(known) * 1.5
            ticks = []
            decade = 10 ** math.floor(math.log10(left))
            while decade <= right:
                if not has_unknown or decade < x_unknown / 1.8:
                    ticks.append(decade)
                decade *= 10
            if has_unknown:
                ticks.append(x_unknown)
        else:
            left, right = x_unknown * 0.8, x_unknown * 1.2
            ticks = [x_unknown]
        ax.set_xlim(left, right)
        ax.set_xticks(ticks)
        ax.set_xticklabels(
            ["unknown" if has_unknown and t == x_unknown else human_number(t) for t in ticks],
            fontsize=8,
        )
        for model, x, score in points:
            px = x_unknown if x is None or x <= 0 else x
            ax.errorbar(
                px,
                score[0],
                yerr=score[1] or 0,
                marker="s" if x is None or x <= 0 else "o",
                color=colors[model.name],
                capsize=3,
                linestyle="none",
                markersize=6,
            )
        if task.chance is not None:
            ax.axhline(task.chance, linestyle="--", color="#d19c00", linewidth=1)
        ax.set_title(f"{task.name} ({task.primary})", fontsize=10)
        ax.set_xlabel(xlabel)
        ax.grid(alpha=0.5)
    for ax in list(axes.flat)[len(tasks) :]:
        ax.axis("off")
    from matplotlib.lines import Line2D

    entries = legend_entries(rows, colors)
    handles = [
        Line2D([0], [0], marker="o", linestyle="none", color=color, label=short_name(name))
        for name, color in entries
    ]
    fig.legend(handles=handles, loc="lower center", ncol=min(4, len(handles)), frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(out_path, dpi=130, facecolor="#060709")
    plt.close(fig)
    return out_path
