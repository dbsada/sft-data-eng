"""Figures for the talk and the report: published, trained and trace, plus four-bit arms.

The six-condition report figures are written under figures/report. On a projected slide they are
unreadable, so the talk uses simpler figures under figures/slides: same numbers, three series
per model, larger type. Four bits has its own cross-task slide.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt

from sft.figstyle import PUBLISHED, TRAINED, TRAINED_4BIT, TRACE, TRACE_4BIT, apply
from sft.config import PARAMS_B

apply()
plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
                     "figure.titlesize": 10})

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures" / "slides"
MODELS = ("smollm2-135m", "smollm2-360m", "qwen2.5-0.5b", "qwen2.5-1.5b", "qwen2.5-3b")
LABELS = ["135M", "360M", "0.5B", "1.5B", "3B"]
MODEL_COLOURS = ("#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7")
SERIES = (("published", PUBLISHED), ("trained", TRAINED), ("with traces", TRACE))


def acc(path: Path, key: str) -> float | None:
    if not path.exists():
        return None
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not rows:
        return None
    return sum(bool(row.get(key)) for row in rows) / len(rows)


def grouped(ax, values: list[list[float | None]], teacher: float | None = None) -> None:
    width = 0.26
    for index, (name, colour) in enumerate(SERIES):
        xs = [p + (index - 1) * width for p, v in enumerate(values[index]) if v is not None]
        ys = [v for v in values[index] if v is not None]
        ax.bar(xs, ys, width, color=colour, label=name)
    if teacher is not None:
        ax.axhline(teacher, ls="--", lw=1.0, color="#333333")
        ax.text(-0.35, teacher + 0.02, f"teacher {teacher:.0%}", fontsize=7, color="#333333")
    ax.set_xticks(range(len(MODELS)))
    ax.set_xticklabels(LABELS, rotation=20, ha="right")
    ax.set_ylim(0, 1.18)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])


# ---- task 1: three categories in one row ------------------------------------
def task1() -> None:
    cats = (("simple_python", "simple"), ("multiple", "multiple"), ("irrelevance", "irrelevance"))
    pairs = {"published": "{m}-base", "trained": "{m}-sft", "with traces": "{m}-trace"}
    teacher_dir = ROOT / "results" / "tool-calling" / "teacher"
    teachers = {cat: acc(teacher_dir / f"strict_{cat}.jsonl", "ok") for cat, _ in cats}
    fig, axes = plt.subplots(1, 3, figsize=(5.5, 1.8), sharey=True)
    for ax, (cat, title) in zip(axes, cats):
        values = [[acc(ROOT / "results" / "tool-calling" / "evals" / f"{pairs[name].format(m=m)}_{cat}.jsonl",
                       "ok") for m in MODELS] for name, _ in SERIES]
        grouped(ax, values, teachers[cat])
        ax.set_title(title)
    axes[0].set_ylabel("accuracy")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.05), handlelength=1.4, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(OUT / "task1_slide.png", dpi=170, bbox_inches="tight")
    plt.close(fig)
    print("task1_slide.png")


# ---- task 2: one panel -----------------------------------------------------
def task2() -> None:
    pairs = {"published": "{m}-base", "trained": "{m}+sft", "with traces": "{m}+sft+trace"}
    values = [[acc(ROOT / "results" / "financial-qa" / "evals" / f"{pairs[name].format(m=m)}_easy.jsonl", "ok")
               for m in MODELS] for name, _ in SERIES]
    teacher = acc(ROOT / "results" / "financial-qa" / "evals" / "teacher_easy.jsonl", "ok")
    fig, ax = plt.subplots(figsize=(5.4, 2.0))
    grouped(ax, values, teacher)
    ax.set_ylabel("accuracy")
    ax.legend(ncol=3, loc="upper left", bbox_to_anchor=(0.0, 1.02), handlelength=1.4, columnspacing=1.0)
    fig.tight_layout()
    fig.savefig(OUT / "task2_slide.png", dpi=170, bbox_inches="tight")
    plt.close(fig)
    print("task2_slide.png")


# ---- task 3: two kinds -----------------------------------------------------
def task3() -> None:
    kinds = ("transform", "project")

    def by_kind(label: str, kind: str) -> float | None:
        path = ROOT / "results" / "json-restructure" / "evals" / f"{label}.jsonl"
        if not path.exists():
            return None
        test = {r["id"]: r["kind"] for r in
                (json.loads(l) for l in (ROOT / "data" / "json-restructure" / "test.jsonl").read_text().splitlines())}
        rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
        part = [r for r in rows if test.get(r["id"]) == kind]
        return sum(bool(r.get("exact")) for r in part) / len(part) if part else None

    labels = {"published": "{m}-base", "trained": "{m}+sft", "with traces": "{m}+sft+trace"}
    fig, axes = plt.subplots(1, 2, figsize=(5.3, 1.8), sharey=True)
    for ax, kind in zip(axes, kinds):
        values = [[by_kind(labels[name].format(m=m), kind) for m in MODELS] for name, _ in SERIES]
        grouped(ax, values)
        ax.set_title(kind)
    axes[0].set_ylabel("exact match")
    handles, labels_ = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels_, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(OUT / "task3_slide.png", dpi=170, bbox_inches="tight")
    plt.close(fig)
    print("task3_slide.png")


def quant_footprint() -> None:
    rows = json.loads((ROOT / "results" / "measurements.json").read_text())
    by = {(r["model"], r["variant"]): r for r in rows}
    fig, axes = plt.subplots(1, 3, figsize=(5.6, 2.05), sharey=True)
    panels = (("size_mb", "Weights on disk (MB)", 100, True),
              ("peak_mb", "Peak memory (MB)", 100, True),
              ("tokens_per_s", "Speed (tokens/s)", 0, False))
    series = (("base", PUBLISHED, "published"),
              ("8bit", "#DADAEB", "8-bit"),
              ("4bit", "#9E9AC8", "4-bit"),
              ("2bit", "#54278F", "2-bit"))
    height = 0.19
    for ax, (key, title, base, log) in zip(axes, panels):
        for index, (variant, colour, label) in enumerate(series):
            ys = [i + (index - 1.5) * height for i in range(len(MODELS))]
            xs = [by[(model, variant)][key] for model in MODELS]
            ax.barh(ys, xs, height=height * 0.95, color=colour, label=label)
        if log:
            ax.set_xscale("log")
            ax.set_xlim(30, 10000)
        else:
            ax.set_xlim(0, 450)
        ax.set_yticks(range(len(MODELS)))
        ax.set_yticklabels(LABELS)
        ax.set_title(title, pad=8)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.03),
               frameon=False, handlelength=1.2, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(OUT / "quant_footprint.png", dpi=170, bbox_inches="tight")
    plt.close(fig)
    print("quant_footprint.png")


def seeds_slide() -> None:
    evals = ROOT / "results" / "json-restructure" / "evals"
    test = ROOT / "data" / "json-restructure" / "test.jsonl"
    kinds = {r["id"]: r["kind"] for r in
             (json.loads(l) for l in test.read_text().splitlines() if l.strip())}

    def exact(label: str, kind: str) -> float | None:
        path = evals / f"{label}.jsonl"
        if not path.exists():
            return None
        rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
        part = [r for r in rows if kinds.get(r["id"]) == kind]
        return sum(bool(r.get("exact")) for r in part) / len(part) if part else None

    seeded = ("smollm2-135m", "smollm2-360m", "qwen2.5-0.5b", "qwen2.5-1.5b", "qwen2.5-3b")
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 1.8), sharey=True)
    for ax, kind in zip(axes, ("transform", "project")):
        for position, model in enumerate(seeded):
            values = [exact(f"{model}+sft", kind), exact(f"{model}+sft-seed1", kind),
                      exact(f"{model}+sft-seed2", kind)]
            values = [v for v in values if v is not None]
            if not values:
                continue
            low, high = min(values), max(values)
            mean = sum(values) / len(values)
            ax.bar(position, high - low, bottom=low, width=0.20, color=TRAINED)
            ax.plot(position, mean, marker="o", color="white", markeredgecolor=TRAINED,
                    markeredgewidth=0.8, ms=3.0, zorder=3)
        ax.set_xticks(range(len(seeded)))
        ax.set_xticklabels(LABELS, rotation=20, ha="right")
        ax.set_title(kind)
    axes[0].set_ylim(0.75, 1.02)
    axes[0].set_ylabel("exact match")
    fig.tight_layout()
    fig.savefig(OUT / "seeds_slide.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("seeds_slide.png")



# ---- task 1: what each training arm adds, and seed noise -------------------
def task1_delta() -> None:
    cats = (("simple_python", "simple"), ("multiple", "multiple"), ("irrelevance", "irrelevance"))
    ev = ROOT / "results" / "tool-calling" / "evals"

    def score(label: str, cat: str) -> float | None:
        return acc(ev / f"{label}_{cat}.jsonl", "ok")

    series = (("no traces", "sft", TRAINED), ("with traces", "trace", TRACE))
    fig, axes = plt.subplots(1, 3, figsize=(5.5, 1.95), sharey=True)
    width = 0.36
    for ax, (cat, title) in zip(axes, cats):
        for index, (name, kind, colour) in enumerate(series):
            xs, ys = [], []
            for pos, model in enumerate(MODELS):
                base = score(f"{model}-base", cat)
                value = score(f"{model}-{kind}", cat)
                if base is None or value is None:
                    continue
                xs.append(pos + (index - 0.5) * width)
                ys.append((value - base) * 100)
            if xs:
                ax.bar(xs, ys, width, color=colour, label=name)
        ax.axhline(0, color="#333333", lw=0.8)
        ax.set_xticks(range(len(MODELS)))
        ax.set_xticklabels(LABELS, rotation=20, ha="right")
        ax.set_title(title)
        ax.set_ylim(-60, 80)
    axes[0].set_ylabel("points over published")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.05),
               handlelength=1.4, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(OUT / "task1_delta_slide.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("task1_delta_slide.png")


def task1_seeds() -> None:
    from sft.config import eval_label
    evals = ROOT / "results" / "tool-calling" / "evals"
    cats = (("simple_python", "simple"), ("multiple", "multiple"), ("irrelevance", "irrelevance"))
    stats = {}
    for model in MODELS:
        stats[model] = {}
        for cat, _ in cats:
            labels = [eval_label("tool-calling", model, "sft")]
            labels += [eval_label("tool-calling", model, "base", seed=n) for n in (1, 2)]
            values = [acc(evals / f"{label}_{cat}.jsonl", "ok") for label in labels]
            values = [v for v in values if v is not None]
            if values:
                stats[model][cat] = {"runs": len(values), "min": min(values), "max": max(values),
                                     "mean": sum(values) / len(values)}
    fig, axes = plt.subplots(1, 3, figsize=(5.5, 1.95), sharey=True)
    for ax, (cat, title) in zip(axes, cats):
        for pos, model in enumerate(MODELS):
            entry = stats.get(model, {}).get(cat)
            if not entry:
                continue
            low, high, mean = entry["min"], entry["max"], entry["mean"]
            ax.bar(pos, high - low, bottom=low, width=0.20, color=TRAINED)
            ax.plot(pos, mean, marker="o", color="white", markeredgecolor=TRAINED,
                    markeredgewidth=0.8, ms=3.0, zorder=3)
        ax.set_xticks(range(len(MODELS)))
        ax.set_xticklabels(LABELS, rotation=20, ha="right")
        ax.set_title(title)
        ax.set_ylim(0, 1.02)
    axes[0].set_ylabel("accuracy, min to max")
    fig.tight_layout()
    fig.savefig(OUT / "task1_seeds_slide.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("task1_seeds_slide.png")


# ---- task 2: what each training adds, and seed noise -----------------------
def task2_delta() -> None:
    ev = ROOT / "results" / "financial-qa" / "evals"
    series = (("no traces", "{m}+sft", TRAINED), ("with traces", "{m}+sft+trace", TRACE))
    fig, ax = plt.subplots(figsize=(5.5, 1.95))
    width = 0.36
    for index, (name, fmt, colour) in enumerate(series):
        xs, ys = [], []
        for pos, model in enumerate(MODELS):
            base = acc(ev / f"{model}-base_easy.jsonl", "ok")
            value = acc(ev / f"{fmt.format(m=model)}_easy.jsonl", "ok")
            if base is None or value is None:
                continue
            xs.append(pos + (index - 0.5) * width)
            ys.append((value - base) * 100)
        if xs:
            ax.bar(xs, ys, width, color=colour, label=name)
    ax.axhline(0, color="#333333", lw=0.8)
    ax.set_xticks(range(len(MODELS)))
    ax.set_xticklabels(LABELS, rotation=20, ha="right")
    ax.set_ylabel("points over published")
    ax.set_ylim(-4, 29)
    ax.legend(loc="upper left", ncol=2, handlelength=1.4, columnspacing=1.0)
    fig.tight_layout()
    fig.savefig(OUT / "task2_delta_slide.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("task2_delta_slide.png")


def task2_seeds() -> None:
    ev = ROOT / "results" / "financial-qa" / "evals"
    models = MODELS
    labels = LABELS
    fig, ax = plt.subplots(figsize=(5.3, 1.8))
    for pos, model in enumerate(models):
        values = [acc(ev / f"{model}+sft+trace_easy.jsonl", "ok"),
                  acc(ev / f"{model}+sft-trace-seed1_easy.jsonl", "ok"),
                  acc(ev / f"{model}+sft-trace-seed2_easy.jsonl", "ok")]
        values = [v for v in values if v is not None]
        if not values:
            continue
        low, high = min(values), max(values)
        mean = sum(values) / len(values)
        ax.bar(pos, high - low, bottom=low, width=0.22, color=TRACE)
        ax.plot(pos, mean, marker="o", color="white", markeredgecolor=TRACE,
                markeredgewidth=0.8, ms=3.0, zorder=3)
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels(labels)
    ax.set_ylabel("exact match")
    ax.set_ylim(0, 0.40)
    ax.set_title("Seed noise, trace arm")
    fig.tight_layout()
    fig.savefig(OUT / "task2_seeds_slide.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("task2_seeds_slide.png")


# ---- task 3: what each training adds ---------------------------------------
def task3_delta() -> None:
    ev = ROOT / "results" / "json-restructure" / "evals"
    test = ROOT / "data" / "json-restructure" / "test.jsonl"
    kinds = {r["id"]: r["kind"] for r in
             (json.loads(l) for l in test.read_text().splitlines() if l.strip())}

    def by_kind(label: str, kind: str) -> float | None:
        path = ev / f"{label}.jsonl"
        if not path.exists():
            return None
        rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
        part = [r for r in rows if kinds.get(r["id"]) == kind]
        return sum(bool(r.get("exact")) for r in part) / len(part) if part else None

    series = (("no traces", "{m}+sft", TRAINED), ("with traces", "{m}+sft+trace", TRACE))
    fig, axes = plt.subplots(1, 2, figsize=(5.3, 1.9), sharey=True)
    width = 0.36
    for ax, kind in zip(axes, ("transform", "project")):
        for index, (name, fmt, colour) in enumerate(series):
            xs, ys = [], []
            for pos, model in enumerate(MODELS):
                base = by_kind(f"{model}-base", kind)
                value = by_kind(fmt.format(m=model), kind)
                if base is None or value is None:
                    continue
                xs.append(pos + (index - 0.5) * width)
                ys.append((value - base) * 100)
            if xs:
                ax.bar(xs, ys, width, color=colour, label=name)
        ax.axhline(0, color="#333333", lw=0.8)
        ax.set_xticks(range(len(MODELS)))
        ax.set_xticklabels(LABELS, rotation=20, ha="right")
        ax.set_title(kind)
        ax.set_ylim(-5, 108)
    axes[0].set_ylabel("points over published")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.05),
               handlelength=1.4, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(OUT / "task3_delta_slide.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("task3_delta_slide.png")


# ---- cross-task figures -----------------------------------------------------

TASKS = ("function calling", "financial QA", "JSON restructuring")


def _read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _score(path: Path, key: str) -> float | None:
    rows = _read(path)
    if not rows:
        return None
    return sum(bool(row.get(key)) for row in rows) / len(rows)


def score_task1(model: str, kind: str) -> float | None:
    names = {"base": f"{model}-base", "sft": f"{model}-sft", "answers4": f"{model}-4bit",
             "trace": f"{model}-trace", "trace4": f"{model}-trace-4bit"}
    return _score(ROOT / "results" / "tool-calling" / "evals" / f"{names[kind]}_simple_python.jsonl",
                  "ok")


def score_task2(model: str, kind: str) -> float | None:
    names = {"base": f"{model}-base", "sft": f"{model}+sft", "answers4": f"{model}+sft+4bit",
             "trace": f"{model}+sft+trace", "trace4": f"{model}+sft+trace+4bit"}
    return _score(ROOT / "results" / "financial-qa" / "evals" / f"{names[kind]}_easy.jsonl", "ok")


def score_task3(model: str, kind: str) -> float | None:
    names = {"base": f"{model}-base", "sft": f"{model}+sft", "answers4": f"{model}+sft+4bit",
             "trace": f"{model}+sft+trace", "trace4": f"{model}+sft+trace+4bit"}
    return _score(ROOT / "results" / "json-restructure" / "evals" / f"{names[kind]}.jsonl", "exact")


SCORERS = (score_task1, score_task2, score_task3)


def delta(scorer, model: str, metric: str) -> float | None:
    if metric == "gain":
        a, b = scorer(model, "base"), scorer(model, "sft")
    elif metric == "trace":
        a, b = scorer(model, "sft"), scorer(model, "trace")
    elif metric == "trace_gain":
        a, b = scorer(model, "base"), scorer(model, "trace")
    elif metric == "trace4":
        a, b = scorer(model, "trace"), scorer(model, "trace4")
    else:
        a, b = scorer(model, "sft"), scorer(model, "answers4")
    if a is None or b is None:
        return None
    return (b - a) * 100


def figure(metric: str, name: str, title: str, ylabel: str, ylim: tuple[float, float],
           colour: str) -> None:
    fig, axes = plt.subplots(1, len(TASKS), figsize=(5.4, 2.05), sharey=True)
    for ax, task, scorer in zip(axes, TASKS, SCORERS):
        ys = [(position, delta(scorer, model, metric)) for position, model in enumerate(MODELS)]
        points = [(x, y) for x, y in ys if y is not None]
        if points:
            ax.bar([x for x, _ in points], [y for _, y in points], 0.62, color=colour)
        ax.axhline(0, color="#444444", lw=1)
        ax.set_xticks(range(len(MODELS)))
        ax.set_xticklabels(LABELS, rotation=0, ha="center")
        ax.set_title(task, pad=10)
        ax.set_ylim(*ylim)
        ax.set_yticks([t for t in ax.get_yticks() if ylim[0] <= t <= ylim[1]])
    axes[0].set_ylabel(ylabel)
    fig.suptitle(title, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    out = ROOT / "figures" / "slides" / name
    fig.savefig(out, dpi=160, bbox_inches="tight")
    print("figure:", out)


def train_gain() -> None:
    """Winning training arm per task: blue no-trace for tasks 1 and 3, orange trace for task 2."""
    specs = ((score_task1, TRAINED, "gain"), (score_task2, TRACE, "trace_gain"), (score_task3, TRAINED, "gain"))
    fig, axes = plt.subplots(1, len(TASKS), figsize=(5.4, 2.05), sharey=True)
    for ax, task, (scorer, colour, metric) in zip(axes, TASKS, specs):
        ys = [(position, delta(scorer, model, metric)) for position, model in enumerate(MODELS)]
        points = [(x, y) for x, y in ys if y is not None]
        if points:
            ax.bar([x for x, _ in points], [y for _, y in points], 0.62, color=colour)
        ax.axhline(0, color="#444444", lw=1)
        ax.set_xticks(range(len(MODELS)))
        ax.set_xticklabels(LABELS, rotation=0, ha="center")
        ax.set_title(task, pad=10)
        ax.set_ylim(0, 110)
    axes[0].set_ylabel("points over the published model")
    fig.suptitle("What the teacher's data adds (winning arm - base)", y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    out = OUT / "train_gain.png"
    fig.savefig(out, dpi=160, bbox_inches="tight")
    print("figure:", out)


def quant_cost() -> None:
    """Four-bit cost on the winning arm per task: no-trace for 1 and 3, trace for task 2."""
    specs = ((score_task1, TRAINED_4BIT, "answers4"), (score_task2, TRACE_4BIT, "trace4"), (score_task3, TRAINED_4BIT, "answers4"))
    fig, axes = plt.subplots(1, len(TASKS), figsize=(5.4, 2.05), sharey=True)
    for ax, task, (scorer, colour, metric) in zip(axes, TASKS, specs):
        ys = [(position, delta(scorer, model, metric)) for position, model in enumerate(MODELS)]
        points = [(x, y) for x, y in ys if y is not None]
        if points:
            ax.bar([x for x, _ in points], [y for _, y in points], 0.62, color=colour)
        ax.axhline(0, color="#444444", lw=1)
        ax.set_xticks(range(len(MODELS)))
        ax.set_xticklabels(LABELS, rotation=0, ha="center")
        ax.set_title(task, pad=10)
        ax.set_ylim(-85, 5)
    axes[0].set_ylabel("points against full precision")
    fig.suptitle("What four bits costs on the winning arm", y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    out = OUT / "quant_cost.png"
    fig.savefig(out, dpi=160, bbox_inches="tight")
    print("figure:", out)



def quant_size() -> None:
    """Winning arm per task: accuracy against measured weights on disk for full, 8, 4 and 2 bits."""
    from matplotlib.lines import Line2D
    from sft.config import eval_label

    rows = json.loads((ROOT / "results" / "measurements.json").read_text())
    sizes = {(row["model"], row["variant"]): row["size_mb"] for row in rows}
    specs = (
        ("base", "o", "full"),
        ("8bit", "s", "8-bit"),
        ("4bit", "^", "4-bit"),
        ("2bit", "v", "2-bit"),
    )
    tasks = (
        ("function calling", "tool-calling", ("sft", "8bit", "4bit", "2bit"),
         "ok", "_simple_python.jsonl"),
        ("financial QA", "financial-qa", ("trace", "trace8bit", "trace4bit", "trace2bit"),
         "ok", "_easy.jsonl"),
        ("JSON restructuring", "json-restructure", ("sft", "8bit", "4bit", "2bit"),
         "exact", ".jsonl"),
    )

    def score(task: str, model: str, condition: str, key: str, suffix: str) -> float | None:
        label = eval_label(task, model, condition)
        return _score(ROOT / "results" / task / "evals" / f"{label}{suffix}", key)

    fig, axes = plt.subplots(1, len(tasks), figsize=(5.6, 2.38))
    for ax, (title, task, conditions, key, suffix) in zip(axes, tasks):
        top = 0.0
        for colour, model in zip(MODEL_COLOURS, MODELS):
            points = []
            for (variant, marker, _), condition in zip(specs, conditions):
                size = sizes.get((model, variant))
                value = score(task, model, condition, key, suffix)
                if size is None or value is None:
                    continue
                points.append((size, value, marker))
                top = max(top, value)
            if not points:
                continue
            points.sort(key=lambda item: item[0])
            ax.plot([p[0] for p in points], [p[1] for p in points], color=colour, lw=1.6)
            for size, value, marker in points:
                ax.plot(size, value, marker=marker, ms=5.4, color=colour,
                        markeredgecolor="white", markeredgewidth=0.7, ls="none", zorder=3)
        ax.set_xscale("log")
        ax.minorticks_off()
        ax.set_title(title, pad=7, fontsize=12)
        ax.tick_params(axis="both", labelsize=10)
        ax.grid(True, color="#e8e8e8", lw=0.8)
        ax.set_axisbelow(True)
        if top:
            ax.set_ylim(0, min(1.06, max(0.15, top * 1.28)))
    axes[0].set_ylabel("accuracy", fontsize=11)
    axes[1].set_xlabel("weights on disk (MB, log scale)", fontsize=11)

    model_handles = [Line2D([0], [0], color=colour, lw=1.8, label=label)
                     for colour, label in zip(MODEL_COLOURS, LABELS)]
    marker_handles = [Line2D([0], [0], color="#333333", marker=marker, ls="none", ms=5.5, label=label)
                      for _, marker, label in specs]
    fig.legend(handles=model_handles, loc="lower left", bbox_to_anchor=(0.015, -0.01),
               ncol=5, frameon=False, handlelength=1.0, columnspacing=0.7,
               handletextpad=0.4, borderaxespad=0, fontsize=9.5)
    fig.legend(handles=marker_handles, loc="lower right", bbox_to_anchor=(0.985, -0.01),
               ncol=4, frameon=False, handlelength=0.6, columnspacing=0.6,
               handletextpad=0.35, borderaxespad=0, fontsize=9.5)
    fig.tight_layout(rect=(0, 0.095, 1, 1), w_pad=0.6)
    fig.savefig(OUT / "quant_size.png", dpi=170, bbox_inches="tight")
    plt.close(fig)
    print("quant_size.png")


def quant_memory() -> None:
    """Matched peak memory: smaller model against larger quantized model, per task."""
    from sft.config import eval_label

    specs = (
        ("function calling", "tool-calling", ("sft", "8bit", "4bit", "2bit"),
         "ok", "_simple_python.jsonl"),
        ("financial QA", "financial-qa", ("trace", "trace8bit", "trace4bit", "trace2bit"),
         "ok", "_easy.jsonl"),
        ("JSON restructuring", "json-restructure", ("sft", "8bit", "4bit", "2bit"),
         "exact", ".jsonl"),
    )
    variants = ("base", "8bit", "4bit", "2bit")
    pairs = (
        ("~0.67 GB\n0.5B 8-bit vs 1.5B 2-bit", ("qwen2.5-0.5b", "8bit"), ("qwen2.5-1.5b", "2bit")),
        ("~1.08 GB\n0.5B full vs 1.5B 4-bit", ("qwen2.5-0.5b", "base"), ("qwen2.5-1.5b", "4bit")),
        ("~1.92 GB\n1.5B 8-bit vs 3B 4-bit", ("qwen2.5-1.5b", "8bit"), ("qwen2.5-3b", "4bit")),
        ("~3.37 GB\n1.5B full vs 3B 8-bit", ("qwen2.5-1.5b", "base"), ("qwen2.5-3b", "8bit")),
    )

    def score(task: str, model: str, variant: str, conditions: tuple[str, ...],
              key: str, suffix: str) -> float | None:
        condition = dict(zip(variants, conditions))[variant]
        label = eval_label(task, model, condition)
        return _score(ROOT / "results" / task / "evals" / f"{label}{suffix}", key)

    fig, axes = plt.subplots(1, len(specs), figsize=(5.8, 2.35), sharey=True)
    for ax, (title, task, conditions, key, suffix) in zip(axes, specs):
        top = 0.0
        for row, (_, small, large) in enumerate(pairs):
            values = []
            for (model, variant), colour in ((small, "#009E73"), (large, "#8E44AD")):
                value = score(task, model, variant, conditions, key, suffix)
                if value is None:
                    continue
                values.append((value * 100, colour))
                top = max(top, value * 100)
            if not values:
                continue
            xs = [v[0] for v in values]
            ax.plot([min(xs), max(xs)], [row, row], color="#cccccc", lw=4.5,
                    solid_capstyle="round", zorder=1)
            for offset, (x, colour) in zip((-0.11, 0.11), values):
                ax.plot(x, row + offset, "o", ms=7.5, color=colour, markeredgecolor="white",
                        markeredgewidth=0.7, zorder=3)
        ax.set_title(title, pad=7, fontsize=11)
        ax.tick_params(axis="x", labelsize=9)
        ax.set_xlim(0, max(50, min(112, top * 1.15)))
        ax.grid(True, axis="x", color="#e8e8e8", lw=0.8)
        ax.set_axisbelow(True)
    axes[0].set_yticks(range(len(pairs)))
    axes[0].set_yticklabels([pair[0] for pair in pairs], fontsize=8)
    axes[0].tick_params(axis="y", pad=4)
    axes[0].invert_yaxis()
    axes[1].set_xlabel("accuracy (%)", fontsize=10)
    axes[0].plot([], [], "o", ms=7, color="#009E73", label="smaller model")
    axes[0].plot([], [], "o", ms=7, color="#8E44AD", label="larger quantized")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.01),
               ncol=2, frameon=False, handlelength=0.8, columnspacing=1.6,
               borderaxespad=0, fontsize=10)
    fig.tight_layout(rect=(0, 0.095, 1, 1), w_pad=0.5)
    fig.savefig(OUT / "quant_memory.png", dpi=170, bbox_inches="tight")
    plt.close(fig)
    print("quant_memory.png")


# ---- report figures ---------------------------------------------------------

def _report_out(task: str, name: str):
    folder = ROOT / "figures" / "report" / task
    folder.mkdir(parents=True, exist_ok=True)
    return folder / name


def _rows(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _rate(path, key):
    rows = _rows(path)
    if not rows:
        return None
    return sum(bool(r.get(key)) for r in rows) / len(rows)


def _report_tools():
    cats = ("simple_python", "multiple", "irrelevance")
    kinds = ("base", "base4bit", "sft", "4bit", "trace", "trace4bit")
    styles = {
        "base": ("published", "#bdbdbd", "o"),
        "base4bit": ("published, 4-bit", "#e6e6e6", "s"),
        "sft": ("no traces", "#1f77b4", "o"),
        "4bit": ("no traces, 4-bit", "#9ecae1", "s"),
        "trace": ("with traces", "#d95f02", "o"),
        "trace4bit": ("with traces, 4-bit", "#fdb87d", "s"),
    }
    evals = ROOT / "results" / "tool-calling" / "evals"
    teacher_dir = ROOT / "results" / "tool-calling" / "teacher"
    from sft.config import eval_label
    scores = {}
    for model in MODELS:
        scores[model] = {kind: {cat: _rate(evals / f"{eval_label('tool-calling', model, kind)}_{cat}.jsonl", "ok")
                                for cat in cats} for kind in kinds}
    # teacher files on same cases
    teacher = {}
    for cat in cats:
        ref = {r["id"] for r in _rows(evals / f"{eval_label('tool-calling', MODELS[0], 'sft')}_{cat}.jsonl")}
        rows = _rows(teacher_dir / f"strict_{cat}.jsonl")
        selected = [r for r in rows if r["id"] in ref] if ref else rows
        teacher[cat] = (sum(bool(r.get("ok")) for r in selected) / len(selected)
                        if selected else None)

    # summary: five conditions per student + teacher line
    fig, axes = plt.subplots(1, len(cats), figsize=(14.5, 5.0), sharey=True)
    width = 0.16
    shown = ("base", "sft", "4bit", "trace", "trace4bit")
    for ax, cat in zip(axes, cats):
        for index, kind in enumerate(shown):
            xs, ys = [], []
            for pos, model in enumerate(MODELS):
                v = scores[model][kind][cat]
                if v is not None:
                    xs.append(pos + (index - 2) * width); ys.append(v)
            if xs:
                ax.bar(xs, ys, width, label=styles[kind][0], color=styles[kind][1])
        if teacher[cat] is not None:
            ax.axhline(teacher[cat], ls="--", lw=1.2, color="#333333")
            ax.text(-0.45, teacher[cat] + 0.015, f"teacher {teacher[cat]:.0%}", color="#333333")
        ax.set_title(cat); ax.set_xticks(range(len(MODELS)))
        ax.set_xticklabels(MODELS, rotation=25, ha="right"); ax.set_ylim(0, 1.05)
        ax.grid(True, axis="y", color="#e8e8e8", lw=0.8); ax.set_axisbelow(True)
    axes[0].set_ylabel("accuracy on BFCL")
    axes[0].legend(frameon=False, ncol=5, loc="lower center", bbox_to_anchor=(1.2, -0.34),
                   handlelength=1.4, columnspacing=1.1)
    fig.suptitle("Function calling: five conditions per student")
    fig.tight_layout()
    fig.savefig(_report_out("tool-calling", "summary.png"), dpi=150, bbox_inches="tight"); plt.close(fig)

    # ladder
    fig, axes = plt.subplots(1, len(cats), figsize=(13.5, 4.4), sharey=True)
    for ax, cat in zip(axes, cats):
        for kind in kinds:
            label, colour, marker = styles[kind]
            xs, ys = [], []
            for model in MODELS:
                v = scores[model][kind][cat]
                if v is not None:
                    xs.append(PARAMS_B[model]); ys.append(v)
            if xs:
                ax.plot(xs, ys, marker=marker, ms=4, lw=1.4, color=colour, label=label)
        if teacher[cat] is not None:
            ax.axhline(teacher[cat], ls="--", lw=1.1, color="#333333")
            ax.text(0.13, teacher[cat] + 0.02, f"teacher {teacher[cat]:.0%}", color="#333333")
        ax.set_xscale("log"); ax.minorticks_off()
        ax.set_xticks([PARAMS_B[m] for m in MODELS]); ax.set_xticklabels(LABELS)
        ax.set_title(cat); ax.set_xlabel("model size, log scale"); ax.set_ylim(0, 1.05)
        ax.grid(True, color="#e8e8e8", lw=0.8)
    axes[0].set_ylabel("accuracy on BFCL")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=6, loc="lower center",
               bbox_to_anchor=(0.5, -0.03))
    fig.suptitle("Where each condition saturates")
    fig.tight_layout()
    fig.savefig(_report_out("tool-calling", "summary-ladder.png"), dpi=150, bbox_inches="tight"); plt.close(fig)

    # delta over published
    fig, axes = plt.subplots(1, len(cats), figsize=(13.5, 4.4), sharey=True)
    delta_kinds = ("sft", "4bit", "trace", "trace4bit")
    width = 0.2
    for ax, cat in zip(axes, cats):
        for index, kind in enumerate(delta_kinds):
            xs, ys = [], []
            for pos, model in enumerate(MODELS):
                base, value = scores[model]["base"][cat], scores[model][kind][cat]
                if base is not None and value is not None:
                    xs.append(pos + (index - 1.5) * width); ys.append(value - base)
            if xs:
                ax.bar(xs, ys, width, label=styles[kind][0], color=styles[kind][1])
        ax.axhline(0, color="#444444", lw=1)
        ax.set_xticks(range(len(MODELS))); ax.set_xticklabels(MODELS, rotation=25, ha="right")
        ax.set_title(cat); ax.grid(True, axis="y", color="#e8e8e8", lw=0.8)
    axes[0].set_ylabel("points over the published model")
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, ncol=4,
               loc="lower center", bbox_to_anchor=(0.5, -0.03))
    fig.suptitle("What each condition gains over the published weights")
    fig.tight_layout()
    fig.savefig(_report_out("tool-calling", "summary-delta.png"), dpi=150, bbox_inches="tight"); plt.close(fig)

    # four-bit cost isolated
    arms = (("base", "base4bit", "published", "#bdbdbd"),
            ("sft", "4bit", "trained, no traces", "#1f77b4"),
            ("trace", "trace4bit", "with traces", "#d95f02"))
    fig, axes = plt.subplots(1, len(cats), figsize=(13.5, 4.2), sharey=True)
    width = 0.26
    for ax, cat in zip(axes, cats):
        for index, (full, quant, label, colour) in enumerate(arms):
            xs, ys = [], []
            for pos, model in enumerate(MODELS):
                a, b = scores[model][full][cat], scores[model][quant][cat]
                if a is not None and b is not None:
                    xs.append(pos + (index - 1) * width); ys.append(a - b)
            if xs:
                ax.bar(xs, ys, width, label=label, color=colour)
        ax.axhline(0, color="#444444", lw=1)
        ax.set_xticks(range(len(MODELS))); ax.set_xticklabels(MODELS, rotation=25, ha="right")
        ax.set_title(cat); ax.grid(True, axis="y", color="#e8e8e8", lw=0.8)
    axes[0].set_ylabel("points lost to 4 bits")
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, ncol=3,
               loc="lower center", bbox_to_anchor=(0.5, -0.03))
    fig.suptitle("What four bits cost, separated by training target")
    fig.tight_layout()
    fig.savefig(_report_out("tool-calling", "summary-quant.png"), dpi=150, bbox_inches="tight"); plt.close(fig)

    # seeds: sft main + seed1/2 (no-trace arm)
    seed_stats = {}
    for model in MODELS:
        seed_stats[model] = {}
        for cat in cats:
            vals = [_rate(evals / f"{eval_label('tool-calling', model, 'sft')}_{cat}.jsonl", "ok")]
            vals += [_rate(evals / f"{eval_label('tool-calling', model, 'base', seed=n)}_{cat}.jsonl", "ok")
                     for n in (1, 2)]
            vals = [v for v in vals if v is not None]
            if vals:
                seed_stats[model][cat] = {"min": min(vals), "max": max(vals),
                                          "mean": sum(vals) / len(vals)}
    fig, axes = plt.subplots(1, len(cats), figsize=(13.0, 4.2), sharey=True)
    for ax, cat in zip(axes, cats):
        for pos, model in enumerate(MODELS):
            s = seed_stats[model].get(cat)
            if not s:
                continue
            ax.plot([pos, pos], [s["min"], s["max"]], color="#1f77b4", lw=2)
            ax.plot([pos - 0.12, pos + 0.12], [s["min"], s["min"]], color="#1f77b4", lw=2)
            ax.plot([pos - 0.12, pos + 0.12], [s["max"], s["max"]], color="#1f77b4", lw=2)
            ax.plot(pos, s["mean"], marker="o", color="#1f77b4", ms=6)
        ax.set_xticks(range(len(MODELS))); ax.set_xticklabels(MODELS, rotation=20, ha="right")
        ax.set_title(cat); ax.set_ylim(0, 1.05); ax.grid(True, axis="y", color="#e8e8e8", lw=0.8)
    axes[0].set_ylabel("accuracy on BFCL")
    fig.suptitle("Spread across training seeds, arm without traces")
    fig.tight_layout()
    fig.savefig(_report_out("tool-calling", "seeds.png"), dpi=150, bbox_inches="tight"); plt.close(fig)

    print("report figures: tools")


def _report_financial_qa():
    evals = ROOT / "results" / "financial-qa" / "evals"
    conditions = ("base", "base4bit", "sft", "4bit", "trace", "trace4bit")
    colours = {"base": "#bdbdbd", "base4bit": "#e6e6e6", "sft": "#1f77b4", "4bit": "#9ecae1",
               "trace": "#d95f02", "trace4bit": "#fdb87d"}
    labels = {"base": "published", "base4bit": "published, 4-bit", "sft": "answers only",
              "4bit": "answers, 4-bit", "trace": "with reasoning", "trace4bit": "reasoning, 4-bit"}
    markers = {"base": "o", "base4bit": "s", "sft": "o", "4bit": "s", "trace": "o", "trace4bit": "s"}
    from sft.config import eval_label
    scores = {c: {} for c in conditions}
    for c in conditions:
        for m in MODELS:
            scores[c][m] = _rate(evals / f"{eval_label('financial-qa', m, c)}_easy.jsonl", "ok")
    teacher = _rate(evals / "teacher_easy.jsonl", "ok")

    # summary (full-precision answer/trace conditions, single column)
    summary_conditions = ("base", "sft", "trace")
    summary_labels = {"base": "published", "sft": "answers", "trace": "trace"}
    fig, ax = plt.subplots(figsize=(3.05, 2.05))
    width = 0.26
    for index, c in enumerate(summary_conditions):
        xs, ys = [], []
        for pos, m in enumerate(MODELS):
            v = scores[c][m]
            if v is not None:
                xs.append(pos + (index - 1) * width); ys.append(v)
        if xs:
            ax.bar(xs, ys, width, label=summary_labels[c], color=colours[c])
    if teacher is not None:
        ax.axhline(teacher, ls="--", lw=1.0, color="#333333")
        ax.text(-0.42, teacher + 0.012, f"teacher {teacher:.0%}", fontsize=7.5, color="#333333")
    ax.set_xticks(range(len(MODELS)))
    ax.set_xticklabels(LABELS, rotation=30, ha="right", fontsize=8)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
    ax.tick_params(axis="y", labelsize=8)
    ax.set_ylim(0, max(0.45, (teacher or 0) * 1.08))
    ax.set_ylabel("accuracy (easy split)", fontsize=8.5)
    ax.grid(True, axis="y", color="#e8e8e8", lw=0.7); ax.set_axisbelow(True)
    handles, labels_ = ax.get_legend_handles_labels()
    fig.legend(handles, labels_, loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 0.0), handlelength=1.2, columnspacing=1.0, fontsize=7.5)
    fig.tight_layout(rect=(0, 0.16, 1, 1))
    fig.savefig(_report_out("financial-qa", "summary.png"), dpi=180, bbox_inches="tight"); plt.close(fig)

    # ladder
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    for c in conditions:
        xs, ys = [], []
        for m in MODELS:
            v = scores[c][m]
            if v is not None:
                xs.append(PARAMS_B[m]); ys.append(v)
        if xs:
            ax.plot(xs, ys, marker=markers[c], ms=5, lw=1.6, color=colours[c], label=labels[c])
    if teacher is not None:
        ax.axhline(teacher, ls="--", lw=1.2, color="#333333")
        ax.text(0.13, teacher + 0.01, f"teacher {teacher:.0%}", color="#333333")
    ax.set_xscale("log"); ax.minorticks_off()
    ax.set_xticks([PARAMS_B[m] for m in MODELS]); ax.set_xticklabels(LABELS)
    ax.set_xlabel("model size, log scale"); ax.set_ylabel("accuracy on FinanceReasoning (easy)")
    ax.set_ylim(0, max(0.45, (teacher or 0) * 1.15)); ax.grid(True, color="#e8e8e8", lw=0.8)
    ax.legend(frameon=False, ncol=3); ax.set_title("Where each condition saturates", pad=12)
    fig.tight_layout()
    fig.savefig(_report_out("financial-qa", "ladder.png"), dpi=150, bbox_inches="tight"); plt.close(fig)

    # deltas
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    width = 0.26
    series = (("dataset", "sft", "base", "#1f77b4"), ("4 bits", "4bit", "sft", "#9ecae1"),
              ("reasoning", "trace", "sft", "#d95f02"))
    for index, (name, after, before, colour) in enumerate(series):
        xs, ys = [], []
        for pos, m in enumerate(MODELS):
            a, b = scores[before][m], scores[after][m]
            if a is not None and b is not None:
                xs.append(pos + (index - 1) * width); ys.append((b - a) * 100)
        if xs:
            bars = ax.bar(xs, ys, width, label=name, color=colour)
            ax.bar_label(bars, fmt="%.1f", padding=2)
    ax.axhline(0, color="#444444", lw=1)
    ax.set_xticks(range(len(MODELS))); ax.set_xticklabels(MODELS, rotation=20, ha="right")
    ax.set_ylabel("points against the previous condition")
    ax.grid(True, axis="y", color="#e8e8e8", lw=0.8); ax.legend(frameon=False, ncol=3)
    ax.set_title("Cost and gain of each change", pad=12)
    fig.tight_layout()
    fig.savefig(_report_out("financial-qa", "deltas.png"), dpi=150, bbox_inches="tight"); plt.close(fig)

    # seeds (trace arm, single column)
    from sft.config import eval_label
    fig, ax = plt.subplots(figsize=(3.05, 2.05))
    for pos, m in enumerate(MODELS):
        vals = [_rate(evals / f"{eval_label('financial-qa', m, 'trace')}_easy.jsonl", "ok")]
        vals += [_rate(evals / f"{eval_label('financial-qa', m, 'trace', seed=n)}_easy.jsonl", "ok")
                 for n in (1, 2)]
        vals = [v for v in vals if v is not None]
        if not vals:
            continue
        low, high, mean = min(vals), max(vals), sum(vals) / len(vals)
        ax.bar(pos, high - low, bottom=low, width=0.30, color="#d95f02")
        ax.plot(pos, mean, marker="o", color="white", markeredgecolor="#d95f02",
                markeredgewidth=0.8, ms=4.5, zorder=3)
    ax.set_xticks(range(len(MODELS)))
    ax.set_xticklabels(LABELS, rotation=25, ha="right", fontsize=8)
    ax.set_yticks([0, 0.1, 0.2, 0.3, 0.4])
    ax.tick_params(axis="y", labelsize=8)
    ax.set_ylim(0, 0.45)
    ax.set_ylabel("accuracy (easy split)", fontsize=8.5)
    ax.grid(True, axis="y", color="#e8e8e8", lw=0.7); ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(_report_out("financial-qa", "seeds.png"), dpi=180, bbox_inches="tight"); plt.close(fig)

    # quant isolated
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    series = (("published", "base", "base4bit", "#bdbdbd"),
              ("answers", "sft", "4bit", "#1f77b4"),
              ("with reasoning", "trace", "trace4bit", "#d95f02"))
    for index, (name, full, quant, colour) in enumerate(series):
        xs, ys = [], []
        for pos, m in enumerate(MODELS):
            a, b = scores[full][m], scores[quant][m]
            if a is not None and b is not None:
                xs.append(pos + (index - 1) * 0.26); ys.append((b - a) * 100)
        if xs:
            bars = ax.bar(xs, ys, 0.26, label=name, color=colour)
            ax.bar_label(bars, fmt="%.1f", padding=2)
    ax.axhline(0, color="#444444", lw=1)
    ax.set_xticks(range(len(MODELS))); ax.set_xticklabels(MODELS, rotation=20, ha="right")
    ax.set_ylabel("points lost to four bits")
    ax.grid(True, axis="y", color="#e8e8e8", lw=0.8); ax.legend(frameon=False)
    ax.set_title("The price of four bits, isolated", pad=12)
    fig.tight_layout()
    fig.savefig(_report_out("financial-qa", "quant.png"), dpi=150, bbox_inches="tight"); plt.close(fig)
    print("report figures: financial-qa")


def _report_json():
    evals = ROOT / "results" / "json-restructure" / "evals"
    test_path = ROOT / "data" / "json-restructure" / "test.jsonl"
    kinds = {r["id"]: r["kind"] for r in _rows(test_path)}
    from sft.config import eval_label
    condition_labels = {"base": "base", "base4bit": "base, 4-bit", "sft": "sft",
                        "4bit": "sft, 4-bit", "trace": "trace", "trace4bit": "trace, 4-bit"}
    colours = {"base": "#bdbdbd", "base4bit": "#e6e6e6", "sft": "#1f77b4",
               "4bit": "#9ecae1", "trace": "#d95f02", "trace4bit": "#fdb87d"}
    label = {"base": "published", "base4bit": "published, 4-bit", "sft": "trained",
             "4bit": "trained, 4-bit", "trace": "with traces", "trace4bit": "with traces, 4-bit"}
    markers = {"base": "o", "base4bit": "s", "sft": "o", "4bit": "s", "trace": "o", "trace4bit": "s"}

    def load(cond):
        out = {}
        for m in MODELS:
            rows = _rows(evals / f"{eval_label('json-restructure', m, cond)}.jsonl")
            by_kind = {}
            for kind in ("transform", "project"):
                part = [r for r in rows if kinds.get(r["id"]) == kind]
                if part:
                    by_kind[kind] = {
                        "cases": len(part),
                        "exact": sum(bool(r.get("exact")) for r in part) / len(part),
                        "fields": sum(float(r.get("fields") or 0) for r in part) / len(part),
                    }
            if rows:
                out[m] = {"exact": sum(bool(r.get("exact")) for r in rows) / len(rows),
                          "by_kind": by_kind}
        return out

    data = {c: load(c) for c in condition_labels}
    kk = ("transform", "project")

    # summary (full-precision training conditions, single column per kind)
    summary_conditions = ("base", "sft", "trace")
    summary_labels = {"base": "published", "sft": "answers", "trace": "trace"}
    for kind in kk:
        fig, ax = plt.subplots(figsize=(3.05, 1.95))
        width = 0.22
        for index, c in enumerate(summary_conditions):
            xs, ys = [], []
            for pos, m in enumerate(MODELS):
                s = data[c].get(m, {}).get("by_kind", {}).get(kind)
                if s:
                    xs.append(pos + (index - 1) * width); ys.append(s["exact"])
            if xs:
                ax.bar(xs, ys, width, color=colours[c], label=summary_labels[c])
        ax.set_title(kind, fontsize=10); ax.set_ylim(0, 1.02)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.tick_params(axis="y", labelsize=8)
        ax.set_ylabel("exact match", fontsize=8.5)
        ax.set_xticks(range(len(MODELS)))
        ax.set_xticklabels(LABELS, rotation=25, ha="right", fontsize=8)
        ax.grid(True, axis="y", color="#e8e8e8", lw=0.7); ax.set_axisbelow(True)
        handles, legend_labels = ax.get_legend_handles_labels()
        fig.legend(handles, legend_labels, frameon=False, ncol=3, loc="lower center",
                   bbox_to_anchor=(0.5, 0.0), handlelength=1.2, columnspacing=1.0,
                   fontsize=7.5)
        fig.tight_layout(rect=(0, 0.125, 1, 1))
        fig.savefig(_report_out("json-restructure", f"{kind}.png"), dpi=180, bbox_inches="tight"); plt.close(fig)

    # ladder
    fig, axes = plt.subplots(1, len(kk), figsize=(13, 5), sharey=True)
    for ax, kind in zip(axes, kk):
        for c in condition_labels:
            xs, ys = [], []
            for m in MODELS:
                s = data[c].get(m, {}).get("by_kind", {}).get(kind)
                if s:
                    xs.append(PARAMS_B[m]); ys.append(s["exact"])
            if xs:
                ax.plot(xs, ys, marker=markers[c], ms=5, lw=1.6,
                        color=colours[c], label=label[c])
        ax.set_xscale("log"); ax.minorticks_off()
        ax.set_xticks([PARAMS_B[m] for m in MODELS]); ax.set_xticklabels(LABELS)
        ax.set_title(kind); ax.set_ylim(0, 1.02); ax.grid(True, color="#e8e8e8", lw=0.8)
    axes[0].set_ylabel("exact match")
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, ncol=4,
               loc="lower center", bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("JSON restructuring: where each kind stops climbing", y=0.99)
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    fig.savefig(_report_out("json-restructure", "ladder.png"), dpi=150, bbox_inches="tight"); plt.close(fig)

    # deltas
    changes = (("dataset", "base", "sft", "#1f77b4"), ("traces", "sft", "trace", "#d95f02"),
               ("4 bits", "sft", "4bit", "#9ecae1"), ("4 bits on traces", "trace", "trace4bit", "#fdb87d"))
    fig, axes = plt.subplots(1, len(kk), figsize=(13, 4.6), sharey=True)
    width = 0.8 / len(changes)
    for ax, kind in zip(axes, kk):
        for index, (name, before, after, colour) in enumerate(changes):
            xs, ys = [], []
            for pos, m in enumerate(MODELS):
                a = data[before].get(m, {}).get("by_kind", {}).get(kind)
                b = data[after].get(m, {}).get("by_kind", {}).get(kind)
                if a and b:
                    xs.append(pos + (index - 1.5) * width); ys.append((b["exact"] - a["exact"]) * 100)
            if xs:
                ax.bar(xs, ys, width, color=colour, label=name)
        ax.axhline(0, color="#444444", lw=1)
        ax.set_xticks(range(len(MODELS))); ax.set_xticklabels(MODELS, rotation=20, ha="right")
        ax.set_title(kind); ax.grid(True, axis="y", color="#e8e8e8", lw=0.8)
    axes[0].set_ylabel("points against the previous condition")
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, ncol=4,
               loc="lower center", bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("What each change is worth, per kind", y=0.99)
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    fig.savefig(_report_out("json-restructure", "deltas.png"), dpi=150, bbox_inches="tight"); plt.close(fig)

    # quant isolated
    fig, axes = plt.subplots(1, len(kk), figsize=(13, 4.4), sharey=True)
    series = (("trained, 4-bit", "sft", "4bit", "#9ecae1"),
              ("published, 4-bit", "base", "base4bit", "#bdbdbd"))
    width = 0.4
    for ax, kind in zip(axes, kk):
        for index, (name, full, quant, colour) in enumerate(series):
            xs, ys = [], []
            for pos, m in enumerate(MODELS):
                a = data[full].get(m, {}).get("by_kind", {}).get(kind)
                b = data[quant].get(m, {}).get("by_kind", {}).get(kind)
                if a and b:
                    xs.append(pos + (index - 0.5) * width); ys.append((b["exact"] - a["exact"]) * 100)
            if xs:
                ax.bar(xs, ys, width, color=colour, label=name)
        ax.axhline(0, color="#444444", lw=1)
        ax.set_xticks(range(len(MODELS))); ax.set_xticklabels(MODELS, rotation=20, ha="right")
        ax.set_title(kind); ax.grid(True, axis="y", color="#e8e8e8", lw=0.8)
    axes[0].set_ylabel("points lost to four bits")
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, ncol=2,
               loc="lower center", bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("The price of four bits, isolated", y=0.99)
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    fig.savefig(_report_out("json-restructure", "quant.png"), dpi=150, bbox_inches="tight"); plt.close(fig)

    # seeds
    runs = {}
    for m in MODELS:
        vals = [_rate(evals / f"{eval_label('json-restructure', m, 'sft')}.jsonl", "exact")]
        vals += [_rate(evals / f"{eval_label('json-restructure', m, 'base', seed=n)}.jsonl", "exact")
                 for n in (1, 2)]
        vals = [v for v in vals if v is not None]
        if vals:
            runs[m] = vals
    fig, ax = plt.subplots(figsize=(3.05, 2.05))
    for pos, (m, vals) in enumerate(runs.items()):
        low, high, mean = min(vals), max(vals), sum(vals) / len(vals)
        ax.bar(pos, high - low, bottom=low, width=0.30, color="#1f77b4")
        ax.plot(pos, mean, marker="o", color="white", markeredgecolor="#1f77b4",
                markeredgewidth=0.8, ms=4.5, zorder=3)
    ax.set_xticks(range(len(runs)))
    ax.set_xticklabels(LABELS, rotation=25, ha="right", fontsize=8)
    ax.set_yticks([0.8, 0.9, 1.0])
    ax.tick_params(axis="y", labelsize=8)
    ax.set_ylim(0.75, 1.02)
    ax.set_ylabel("exact match", fontsize=8.5)
    ax.grid(True, axis="y", color="#e8e8e8", lw=0.7); ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(_report_out("json-restructure", "seeds.png"), dpi=180, bbox_inches="tight"); plt.close(fig)
    print("report figures: json-restructure")


def _report_quant() -> None:
    """Single-column accuracy-vs-size and matched-memory figures."""
    from matplotlib.lines import Line2D
    from sft.config import eval_label

    rows = json.loads((ROOT / "results" / "measurements.json").read_text())
    sizes = {(row["model"], row["variant"]): row["size_mb"] for row in rows}
    specs = (("base", "o", "full"), ("8bit", "s", "8-bit"),
             ("4bit", "^", "4-bit"), ("2bit", "v", "2-bit"))
    tasks = (
        ("function calling", "tool-calling", ("sft", "8bit", "4bit", "2bit"),
         "ok", "_simple_python.jsonl"),
        ("financial QA", "financial-qa", ("trace", "trace8bit", "trace4bit", "trace2bit"),
         "ok", "_easy.jsonl"),
        ("JSON restructuring", "json-restructure", ("sft", "8bit", "4bit", "2bit"),
         "exact", ".jsonl"),
    )
    evals = ROOT / "results"

    def score(task: str, model: str, condition: str, key: str, suffix: str) -> float | None:
        label = eval_label(task, model, condition)
        return _score(evals / task / "evals" / f"{label}{suffix}", key)

    fig, axes = plt.subplots(3, 1, figsize=(2.9, 3.7), sharex=True)
    for ax, (title, task, conditions, key, suffix) in zip(axes, tasks):
        top = 0.0
        for colour, model in zip(MODEL_COLOURS, MODELS):
            points = []
            for (variant, marker, _), condition in zip(specs, conditions):
                size = sizes.get((model, variant))
                value = score(task, model, condition, key, suffix)
                if size is None or value is None:
                    continue
                points.append((size, value, marker))
                top = max(top, value)
            if not points:
                continue
            points.sort(key=lambda item: item[0])
            ax.plot([p[0] for p in points], [p[1] for p in points], color=colour, lw=1.5)
            for size, value, marker in points:
                ax.plot(size, value, marker=marker, ms=5.0, color=colour,
                        markeredgecolor="white", markeredgewidth=0.7, ls="none", zorder=3)
        ax.set_xscale("log")
        ax.minorticks_off()
        ax.set_title(title, loc="left", pad=3, fontsize=10)
        ax.tick_params(axis="both", labelsize=8.5)
        ax.grid(True, color="#e8e8e8", lw=0.7)
        ax.set_axisbelow(True)
        if top:
            ax.set_yticks([0, 0.5, 1.0] if top <= 1.01 else [0, 0.2, 0.4])
            ax.set_yticklabels(["0", "0.5", "1"] if top <= 1.01 else ["0", "0.2", "0.4"])
            ax.set_ylim(0, min(1.06, max(0.15, top * 1.28)))
    axes[1].set_ylabel("accuracy", fontsize=9)
    axes[-1].set_xlabel("weights on disk (MB, log scale)", fontsize=9)

    model_handles = [Line2D([0], [0], color=colour, lw=1.6, label=label)
                     for colour, label in zip(MODEL_COLOURS, LABELS)]
    marker_handles = [Line2D([0], [0], color="#333333", marker=marker, ls="none", ms=4.8, label=label)
                      for _, marker, label in specs]
    fig.legend(handles=model_handles, loc="lower center", bbox_to_anchor=(0.5, 0.055),
               ncol=5, frameon=False, handlelength=0.8, columnspacing=0.4,
               handletextpad=0.25, borderaxespad=0, fontsize=8)
    fig.legend(handles=marker_handles, loc="lower center", bbox_to_anchor=(0.5, 0.0),
               ncol=4, frameon=False, handlelength=0.5, columnspacing=0.5,
               handletextpad=0.3, borderaxespad=0, fontsize=8)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.savefig(_report_out("quantization", "size.png"), dpi=200, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)

    variants = ("base", "8bit", "4bit", "2bit")
    pairs = (
        (("qwen2.5-0.5b", "0.5B 8-bit"), ("qwen2.5-1.5b", "1.5B 2-bit"), "0.67 GB"),
        (("qwen2.5-0.5b", "0.5B full"), ("qwen2.5-1.5b", "1.5B 4-bit"), "1.08 GB"),
        (("qwen2.5-1.5b", "1.5B 8-bit"), ("qwen2.5-3b", "3B 4-bit"), "1.92 GB"),
        (("qwen2.5-1.5b", "1.5B full"), ("qwen2.5-3b", "3B 8-bit"), "3.37 GB"),
    )
    pair_variants = (("8bit", "2bit"), ("base", "4bit"), ("8bit", "4bit"), ("base", "8bit"))
    metrics = (
        ("function calling", "tool-calling", ("sft", "8bit", "4bit", "2bit"),
         "ok", "_simple_python.jsonl", 105, (0, 50, 100)),
        ("financial QA", "financial-qa", ("trace", "trace8bit", "trace4bit", "trace2bit"),
         "ok", "_easy.jsonl", 52, (0, 20, 40)),
        ("JSON restructuring", "json-restructure", ("sft", "8bit", "4bit", "2bit"),
         "exact", ".jsonl", 105, (0, 50, 100)),
    )
    fig, axes = plt.subplots(3, 1, figsize=(2.9, 4.8), sharex=True)
    for ax, (title, task, conditions, key, suffix, ymax, yticks) in zip(axes, metrics):
        by_variant = dict(zip(variants, conditions))
        for pos, ((small, _), (large, _), _), (sv, lv) in zip(
            range(len(pairs)), pairs, pair_variants
        ):
            vals = []
            for model, variant, offset, colour in (
                (small, sv, -0.10, "#009E73"), (large, lv, 0.10, "#8E44AD")
            ):
                value = score(task, model, by_variant[variant], key, suffix)
                if value is None:
                    continue
                vals.append((pos + offset, value * 100, colour))
            if len(vals) == 2:
                ax.plot([pos, pos], [vals[0][1], vals[1][1]], color="#cccccc", lw=3,
                        solid_capstyle="round", zorder=1)
            for x, y, colour in vals:
                ax.plot(x, y, "o", ms=6.0, color=colour,
                        markeredgecolor="white", markeredgewidth=0.7, zorder=3)
        ax.set_title(title, loc="left", pad=3, fontsize=10)
        ax.set_ylim(0, ymax)
        ax.set_yticks(yticks)
        ax.tick_params(axis="both", labelsize=8.5)
        ax.set_xlim(-0.5, len(pairs) - 0.5)
        ax.set_xticks([])
        ax.grid(True, axis="y", color="#e8e8e8", lw=0.7)
        ax.set_axisbelow(True)
    axes[1].set_ylabel("accuracy (%)", fontsize=9)
    for pos, ((small, small_label), (large, large_label), memory) in enumerate(pairs):
        trans = axes[-1].get_xaxis_transform()
        axes[-1].text(pos, -0.20, small_label, transform=trans, ha="center", va="top",
                      fontsize=7.0, color="#009E73")
        axes[-1].text(pos, -0.37, large_label, transform=trans, ha="center", va="top",
                      fontsize=7.0, color="#8E44AD")
        axes[-1].text(pos, -0.54, memory, transform=trans, ha="center", va="top",
                      fontsize=6.8, color="#555555")
    fig.tight_layout(rect=(0, 0.16, 1, 1))
    fig.savefig(_report_out("quantization", "memory.png"), dpi=200,
                bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("report figures: quantization")


def report_figures(task: str | None = None) -> None:
    if task in (None, "tool-calling"):
        _report_tools()
    if task in (None, "financial-qa"):
        _report_financial_qa()
    if task in (None, "json-restructure"):
        _report_json()
    if task in (None, "quantization"):
        _report_quant()



def slides_figures() -> None:
    task1(); task2(); task3(); quant_footprint(); seeds_slide()
    task1_delta(); task1_seeds(); task2_delta(); task2_seeds(); task3_delta()
    train_gain()
    figure("trace", "trace_effect.png", "What a reasoning trace adds or costs (trace - sft)",
           "points against the answer arm", (-50, 30), TRACE)
    quant_cost()
    quant_size()
    quant_memory()


if __name__ == "__main__":
    report_figures()
    slides_figures()
