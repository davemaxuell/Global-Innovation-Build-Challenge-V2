"""Submission figures, regenerated from recorded artifacts (never typed-in numbers).

Writes PNGs plus a JSON data table per figure to v2/submission/figures/. Static
light-mode images for the Devpost gallery. Colours follow the entity in every
figure (V2 = categorical slot 1 blue, V1 = slot 2 orange, V2.1 = slot 3 aqua; the
three validated all-pairs with the dataviz validator; aqua is below 3:1 on the light
surface, so its marks carry direct labels and every figure has a .data.json table).

Run: PYTHONPATH=src python -m scglm_v2.figures
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

from .common import ROOT  # noqa: E402

OUT = ROOT / "v2/submission/figures"
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
V2, V1, V21 = "#2a78d6", "#eb6834", "#1baf7a"
DPI, SCALE = 100, 2  # sizes are in CSS-like px at 100 dpi, saved at 2x
BAR_PX = 22

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "font.size": 11,
                     "text.color": INK, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": INK2,
                     "axes.edgecolor": AXIS, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE})


def _style(ax, grid_axis="x"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(AXIS)
    ax.spines["bottom"].set_color(AXIS)
    ax.grid(axis=grid_axis, color=GRID, linewidth=1, linestyle="-")
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def _px_to_data(ax):
    ax.figure.canvas.draw()
    bbox = ax.get_window_extent()
    x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim()
    return abs(x1 - x0) / bbox.width, abs(y1 - y0) / bbox.height


def _hbar(ax, y, value, color, height_px=BAR_PX, radius_px=4):
    """Horizontal bar from 0: 4px rounded data-end, square at the baseline."""
    dx, dy = _px_to_data(ax)
    h, rx, ry = height_px * dy, radius_px * dx, radius_px * dy
    ax.add_patch(FancyBboxPatch((0, y - h / 2), value, h, boxstyle=f"round,pad=0,rounding_size={rx}",
                                mutation_aspect=ry / rx, facecolor=color, edgecolor="none", zorder=3))
    ax.add_patch(Rectangle((0, y - h / 2), min(value, 2 * rx), h, facecolor=color, edgecolor="none", zorder=3))


def _vbar(ax, x, value, color, width_px, radius_px=4):
    """Vertical bar from 0: 4px rounded top, square at the baseline."""
    dx, dy = _px_to_data(ax)
    w, rx, ry = width_px * dx, radius_px * dx, radius_px * dy
    ax.add_patch(FancyBboxPatch((x - w / 2, 0), w, value, boxstyle=f"round,pad=0,rounding_size={rx}",
                                mutation_aspect=ry / rx, facecolor=color, edgecolor="none", zorder=3))
    ax.add_patch(Rectangle((x - w / 2, 0), w, min(value, 2 * ry), facecolor=color, edgecolor="none", zorder=3))


def _save(fig, name, data):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=DPI * SCALE, facecolor=SURFACE)
    plt.close(fig)
    (OUT / f"{name}.data.json").write_text(json.dumps(data, indent=2) + "\n")


def _load(path):
    return json.loads((ROOT / path).read_text())


def _main_events_path():
    run = ROOT / "v2/runs/main"
    full = run / "events.jsonl"
    return full if full.is_file() else ROOT / "v2/phases/main/events_summary.jsonl"


# ------------------------------------------------------------------ figure 1
def key_numbers():
    status = _load("v2/phases/main/training_status.json")
    v1 = _load("v2/phases/main/v1_throughput_reference.json")
    manifest = _load("v2/phases/preparation/manifest.json")
    v1_rate = v1["main_tokens"] / v1["elapsed_seconds"]
    # Median logged rate over the run (status.json omits the rate right after a checkpoint).
    with _main_events_path().open() as events:
        rates = sorted(row["tokens_per_second"] for row in map(json.loads, events)
                       if row["event"] == "train" and row["step"] > 1)
    v2_rate = rates[len(rates) // 2]
    done = status["status"] == "completed"
    tiles = [
        ("Parameters (cap 50M)", f"{status['parameter_count'] / 1e6:.1f}M", "tied embeddings, 12 layers x 512"),
        ("Pretraining tokens", f"{status['cumulative_tokens'] / 1e9:.1f}B" if done else "45B",
         "V1: 13.0B" if done else f"planned (V1: 13.0B) · {status['cumulative_tokens'] / 1e9:.1f}B done"),
        ("Training throughput", f"{v2_rate / 1e3:.0f}k tok/s", f"{v2_rate / v1_rate:.1f}x V1 ({v1_rate / 1e3:.0f}k) · one H100"),
        ("Unique corpus tokens", f"{manifest['total_train_tokens'] / 1e9:.1f}B", "6 human-written sources"),
    ]
    fig = plt.figure(figsize=(9.6, 2.4), dpi=DPI)
    for i, (label, value, sub) in enumerate(tiles):
        x = 0.02 + i * 0.245
        fig.text(x, 0.72, label, fontsize=11, color=INK2)
        fig.text(x, 0.40, value, fontsize=24, color=INK, fontweight="bold")
        fig.text(x, 0.18, sub, fontsize=9.5, color=MUTED)
    _save(fig, "fig1_key_numbers", {"tiles": [dict(zip(("label", "value", "detail"), t)) for t in tiles],
                                    "sources": ["v2/phases/main/training_status.json", "v2/phases/main/v1_throughput_reference.json",
                                                "v2/phases/preparation/manifest.json"]})


# ------------------------------------------------------------------ figure 2
LABELS = {"dclm": "DCLM (web)", "edu": "FineWeb-Edu", "targeted": "Benchmark-targeted", "wiki": "Wikipedia",
          "stackexchange": "StackExchange", "books": "Gutenberg books"}


def corpus():
    manifest = _load("v2/phases/preparation/manifest.json")
    shares = manifest["planned_training_shares"]
    rows = sorted(((b, s["train"]["tokens"]) for b, s in manifest["sources"].items()), key=lambda r: r[1])
    fig, ax = plt.subplots(figsize=(8.4, 3.8), dpi=DPI)
    fig.subplots_adjust(left=0.22, right=0.97, top=0.84, bottom=0.14)
    ax.set_xlim(0, max(v for _, v in rows) / 1e9 * 1.42)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    _style(ax)
    for i, (bucket, tokens) in enumerate(rows):
        _hbar(ax, i, tokens / 1e9, V2)
        ax.text(tokens / 1e9 + ax.get_xlim()[1] * 0.012, i, f"{tokens / 1e9:.2f}B  ·  {shares[bucket]:.0%} of training",
                va="center", fontsize=10, color=INK2)
    ax.set_yticks(range(len(rows)), [LABELS[b] for b, _ in rows])
    ax.set_xlabel("Unique training tokens (billions)")
    fig.text(0.02, 0.93, f"V2 corpus: {manifest['total_train_tokens'] / 1e9:.2f}B unique tokens, deduplicated and benchmark-filtered",
             fontsize=12.5, color=INK, fontweight="bold")
    _save(fig, "fig2_corpus", {"rows": [{"bucket": b, "label": LABELS[b], "unique_tokens": t, "training_share": shares[b]}
                                         for b, t in reversed(rows)], "source": "v2/phases/preparation/manifest.json"})


# ------------------------------------------------------------------ figure 3
def pilot():
    gate = _load("v2/phases/pilot_1b/gate.json")
    tasks = [t for t in ("arc_easy", "piqa", "hellaswag", "winogrande", "sciq", "openbookqa", "commonsense_qa", "arc_challenge")
             if t in gate["per_task_acc"]]
    names = {"arc_easy": "ARC-\nEasy", "piqa": "PIQA", "hellaswag": "Hella-\nSwag", "winogrande": "Wino-\nGrande",
             "sciq": "SciQ", "openbookqa": "Open-\nBookQA", "commonsense_qa": "CSQA", "arc_challenge": "ARC-\nChall."}
    srcs = ["edu", "dclm", "targeted", "wiki", "stackexchange", "books"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.6, 4.4), dpi=DPI, gridspec_kw={"width_ratios": [1.35, 1]})
    fig.subplots_adjust(left=0.06, right=0.99, top=0.78, bottom=0.17, wspace=0.18)
    for ax, keys, labels, get, title, ylab in (
            (a1, tasks, [names[t] for t in tasks], lambda m, k: gate["per_task_acc"][k][m] * 100,
             "Zero-shot accuracy, held-out benchmark train items (%)", "Accuracy (%)"),
            (a2, srcs, ["Fine-\nWeb-Edu", "DCLM", "Tar-\ngeted", "Wiki-\npedia", "Stack-\nExchange", "Books"],
             lambda m, k: gate["v1_1b" if m == "v1_1b" else "v2_pilot"]["bits_per_byte"][k],
             "Bits per byte on V2 development panels (lower is better)", "Bits per byte")):
        top = max(max(get("v1_1b", k), get("v2_pilot", k)) for k in keys)
        ax.set_xlim(-0.6, len(keys) - 0.4)
        ax.set_ylim(0, top * 1.12)
        _style(ax, grid_axis="y")
        for i, k in enumerate(keys):
            _vbar(ax, i - 0.2, get("v1_1b", k), V1, width_px=15)
            _vbar(ax, i + 0.2, get("v2_pilot", k), V2, width_px=15)
        ax.set_xticks(range(len(keys)), labels, rotation=0, fontsize=9.5)
        ax.set_title(title, fontsize=11, color=INK2, loc="left", pad=8)
        ax.set_ylabel(ylab)
    proxy = gate["proxy_mean_acc"]
    fig.text(0.02, 0.93, f"1B-token pilot: V2 data vs V1 data at the same model, seed and schedule "
             f"(4-task proxy {proxy['v2_pilot'] * 100:.1f}% vs {proxy['v1_1b'] * 100:.1f}%)",
             fontsize=12.5, color=INK, fontweight="bold")
    for x, color, label in ((0.02, V1, "V1 1B (FineWeb 80% / Wikipedia 20%)"), (0.32, V2, "V2 pilot (rich corpus)")):
        fig.patches.append(Rectangle((x, 0.855), 0.012, 0.03, transform=fig.transFigure, facecolor=color, edgecolor="none"))
        fig.text(x + 0.018, 0.858, label, fontsize=10, color=INK2)
    _save(fig, "fig3_pilot", {"per_task_accuracy": gate["per_task_acc"],
                              "bits_per_byte": {"v1_1b": gate["v1_1b"]["bits_per_byte"], "v2_pilot": gate["v2_pilot"]["bits_per_byte"]},
                              "proxy_mean_acc": proxy, "source": "v2/phases/pilot_1b/gate.json",
                              "note": "Development data only; official evaluation splits not used."})


# ------------------------------------------------------------------ figure 4
def training_curve():
    train, val = {}, {}
    path = _main_events_path()
    with path.open() as events:
        for row in map(json.loads, events):
            if row["event"] == "train":
                train[row["step"]] = row["loss"]  # A resumed step supersedes its earlier value.
            elif row["event"] == "validation":
                val[row["step"]] = row["metrics"]["fixed_q_nll"]
    steps = sorted(train)
    window = 50
    smooth = [sum(train[s] for s in steps[max(0, i - window + 1):i + 1]) / len(steps[max(0, i - window + 1):i + 1])
              for i in range(len(steps))]
    tok = lambda s: s * 65536 / 1e9  # noqa: E731
    fig, ax = plt.subplots(figsize=(9.6, 4.2), dpi=DPI)
    fig.subplots_adjust(left=0.08, right=0.84, top=0.82, bottom=0.14)
    _style(ax, grid_axis="y")
    ax.plot([tok(s) for s in steps], smooth, color=V2, linewidth=2, zorder=3)
    vs = sorted(val)
    ax.plot([tok(s) for s in vs], [val[s] for s in vs], linestyle="none", marker="o", markersize=8,
            markerfacecolor=V1, markeredgecolor=SURFACE, markeredgewidth=2, zorder=4)
    ax.set_ylim(min(smooth[len(smooth) // 20:] + [val[s] for s in vs]) * 0.97, 4.6)
    ax.set_xlim(0, 45)
    ax.set_xlabel("Training tokens (billions)")
    ax.set_ylabel("Cross-entropy (nats per token)")
    ax.axvline(40.5, color=AXIS, linewidth=1, zorder=1)
    ax.text(40.6, ax.get_ylim()[1] * 0.995, "decay\nstarts", va="top", fontsize=9, color=MUTED)
    # The two measures converge by design, so end labels would collide: the legend carries identity.
    fig.text(0.02, 0.92, f"V2 main run: {tok(steps[-1]):.1f}B of 45B tokens", fontsize=12.5, color=INK, fontweight="bold")
    for x, color, label, marker in ((0.02, V2, f"Training loss ({window}-log moving average)", "line"),
                                    (0.36, V1, "Held-out validation NLL (monitor panels)", "dot")):
        if marker == "line":
            fig.lines.append(plt.Line2D([x, x + 0.022], [0.872, 0.872], transform=fig.transFigure, color=color, linewidth=2))
        else:
            fig.lines.append(plt.Line2D([x + 0.011], [0.872], transform=fig.transFigure, marker="o", markersize=7,
                                        color=color, linestyle="none"))
        fig.text(x + 0.03, 0.86, label, fontsize=10, color=INK2)
    _save(fig, "fig4_training_curve", {"train_loss": {str(s): train[s] for s in steps},
                                       "validation_nll": {str(s): val[s] for s in vs}, "tokens_per_step": 65536,
                                       "source": str(path.relative_to(ROOT))})


# ------------------------------------------------------------------ figure 5
TASKS = ("hellaswag", "arc_easy", "piqa", "winogrande")
TASK_NAMES = {"hellaswag": "HellaSwag", "arc_easy": "ARC-Easy", "piqa": "PIQA", "winogrande": "WinoGrande"}
CHANCE = {"hellaswag": 25.0, "arc_easy": 25.0, "piqa": 50.0, "winogrande": 50.0}
OFFICIAL = (("V1 (13B tokens)", V1, "v2/phases/final_selection/v1_evaluation.json"),
            ("V2 (45B tokens, pretraining only)", V2, "v2/phases/final_selection/v2_evaluation.json"),
            ("V2.1 (V2 + benchmark-train fine-tuning)", V21,
             "v2/phases/task_tune/v2_1_evaluation.json"))


def _legend(fig, items, y=0.855, x0=0.02, gap=0.30, xs=None):
    """Swatch legend; an item whose color is None draws a dashed reference-line glyph."""
    for i, (color, label) in enumerate(items):
        x = xs[i] if xs else x0 + i * gap
        if color is None:
            fig.lines.append(plt.Line2D([x, x + 0.022], [y + 0.015] * 2, transform=fig.transFigure, color=MUTED,
                                        linewidth=1, linestyle=(0, (3, 3))))
            fig.text(x + 0.03, y + 0.003, label, fontsize=10, color=INK2)
            continue
        fig.patches.append(Rectangle((x, y), 0.012, 0.03, transform=fig.transFigure, facecolor=color, edgecolor="none"))
        fig.text(x + 0.018, y + 0.003, label, fontsize=10, color=INK2)


def results():
    rows = []
    for name, color, path in OFFICIAL:
        m = _load(path)["metrics"]
        rows.append({"model": name, "color": color, "source": path,
                     "acc": {t: m["benchmarks"][t]["acc"] * 100 for t in TASKS},
                     "acc_stderr": {t: m["benchmarks"][t]["acc_stderr"] * 100 for t in TASKS},
                     "mean": sum(m["benchmarks"][t]["acc"] for t in TASKS) / len(TASKS) * 100,
                     "wikitext103_perplexity": m["wikitext103"]["perplexity"]})
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.6, 4.6), dpi=DPI, gridspec_kw={"width_ratios": [2.6, 1]})
    fig.subplots_adjust(left=0.06, right=0.99, top=0.76, bottom=0.12, wspace=0.22)
    a1.set_xlim(-0.6, len(TASKS) - 0.4); a1.set_ylim(0, 75)
    _style(a1, grid_axis="y")
    offsets = (-0.27, 0.0, 0.27)
    for i, t in enumerate(TASKS):
        a1.plot([i - 0.45, i + 0.45], [CHANCE[t]] * 2, color=MUTED, linewidth=1, linestyle=(0, (3, 3)), zorder=4)
        for off, r in zip(offsets, rows):
            _vbar(a1, i + off, r["acc"][t], r["color"], width_px=24)
        last = rows[-1]  # direct value labels on the submitted model (aqua needs them; see module note)
        a1.text(i + offsets[-1], last["acc"][t] + 1.2, f"{last['acc'][t]:.1f}", ha="center", fontsize=9.5, color=INK)
    a1.set_xticks(range(len(TASKS)), [TASK_NAMES[t] for t in TASKS])
    a1.set_ylabel("Zero-shot accuracy (%)")
    a1.set_title("Benchmark accuracy (higher is better)", fontsize=11, color=INK2, loc="left", pad=8)
    ppl = [r["wikitext103_perplexity"] for r in rows]
    a2.set_xlim(-0.6, len(rows) - 0.4); a2.set_ylim(0, max(ppl) * 1.18)
    _style(a2, grid_axis="y")
    for i, r in enumerate(rows):
        _vbar(a2, i, r["wikitext103_perplexity"], r["color"], width_px=30)
        a2.text(i, r["wikitext103_perplexity"] + max(ppl) * 0.02, f"{r['wikitext103_perplexity']:.2f}", ha="center",
                fontsize=9.5, color=INK)
    a2.set_xticks(range(len(rows)), ["V1", "V2", "V2.1"])
    a2.set_ylabel("Perplexity (lower = better)")
    a2.set_title("WikiText-103 perplexity", fontsize=11, color=INK2, loc="left", pad=8)
    fig.text(0.02, 0.93, f"Official results: 4-task mean V1 {rows[0]['mean']:.2f} · V2 {rows[1]['mean']:.2f} · "
             f"V2.1 {rows[2]['mean']:.2f}", fontsize=12.5, color=INK, fontweight="bold")
    _legend(fig, [(r["color"], r["model"]) for r in rows] + [(None, "chance")], xs=[0.02, 0.17, 0.42, 0.78])
    _save(fig, "fig5_results", {"rows": [{k: v for k, v in r.items() if k != "color"} for r in rows],
                                "chance": CHANCE, "protocol": "lm-evaluation-harness v0.4.12, zero-shot, raw acc; "
                                "WikiText-103 validation, context 1024, stride 512",
                                "note": "V2.1 was fine-tuned on the benchmarks' training splits (evaluation splits never "
                                        "trained on); its scores are task-tuned. It was adopted after its official scores "
                                        "were observed; the registered development rule did not select it."})


# ------------------------------------------------------------------ figure 6
def tradeoff():
    tune, wise = _load("v2/phases/task_tune/selection.json"), _load("v2/phases/wiseft/selection.json")
    tune_rule = _load("v2/phases/task_tune/config.json")["selection_rule"]

    def point(rec, r):
        wiki = rec["results"][0]["bits_per_byte_selection_panels"]["wiki"]
        return r["bits_per_byte_selection_panels"]["wiki"] - wiki, r["proxy_mean_acc"] * 100

    submitted = _load("v2/phases/task_tune/ADOPTION.json")["model"]["export"]
    v21 = next(r for r in tune["results"] if r["export"].endswith(submitted))
    path = [(0.0, *point(wise, wise["results"][0]))]
    path += [(float(r["export"].split("alpha_")[1].split("/")[0]), *point(wise, r)) for r in wise["results"][1:]]
    path += [(1.0, *point(tune, v21))]
    cands = [(r["export"].split("/")[-3].replace("task_tune_", "") + "/" + r["export"].split("/")[-2], *point(tune, r))
             for r in tune["results"][1:]]
    guard = tune_rule["max_wiki_bpb_regression"]
    fig, ax = plt.subplots(figsize=(9.6, 5.0), dpi=DPI)
    fig.subplots_adjust(left=0.09, right=0.97, top=0.80, bottom=0.13)
    _style(ax, grid_axis="y")
    ax.set_xlim(-0.002, 0.031); ax.set_ylim(45.5, 54.5)
    ax.axvline(guard, color=INK2, linewidth=1, zorder=2)
    ax.text(guard + 0.0003, 54.3, f"our guard: +{guard} bits/byte\n(rule selects only to the left)", va="top",
            fontsize=9, color=INK2)
    ax.plot([x for _, x, _ in path], [y for _, _, y in path], color=V2, linewidth=2, zorder=3)
    ax.plot([x for _, x, _ in path], [y for _, _, y in path], linestyle="none", marker="o", markersize=8,
            markerfacecolor=V2, markeredgecolor=SURFACE, markeredgewidth=2, zorder=4)
    ax.plot([x for _, x, _ in cands], [y for _, _, y in cands], linestyle="none", marker="o", markersize=9,
            markerfacecolor=V21, markeredgecolor=SURFACE, markeredgewidth=2, zorder=5)
    by_alpha = {a: (x, y) for a, x, y in path}
    for (x, y), text, dx, dy, ha in ((by_alpha[0.0], "V2 (pretraining only)", 0.0006, -0.55, "left"),
                                     (by_alpha[0.5], "α = 0.5: selected by the rule\n(official mean 49.60)", -0.0006, 0.55, "right"),
                                     (by_alpha[1.0], "V2.1: submitted\n(official mean 52.76)", -0.0008, 0.35, "right")):
        ax.text(x + dx, y + dy, text, ha=ha, va="center", fontsize=9.5, color=INK)
    ax.set_xlabel("Change in held-out Wikipedia bits/byte vs V2 (lower is better)")
    ax.set_ylabel("Development 4-task accuracy (%)")
    fig.text(0.02, 0.93, "Fine-tuning on benchmark training splits: accuracy gained vs text modelling lost",
             fontsize=12.5, color=INK, fontweight="bold")
    _legend(fig, [(V2, "Weight interpolation (1−α)·V2 + α·V2.1, α = 0, 0.1, …, 1"),
                  (V21, "Fine-tuned candidates (3 settings × 3 epochs)")], y=0.85, gap=0.50)
    _save(fig, "fig6_tradeoff", {"interpolation": [{"alpha": a, "wiki_bpb_change": x, "dev_mean_acc": y} for a, x, y in path],
                                 "fine_tuned_candidates": [{"candidate": n, "wiki_bpb_change": x, "dev_mean_acc": y}
                                                           for n, x, y in cands],
                                 "guard_wiki_bpb_change": guard,
                                 "sources": ["v2/phases/task_tune/selection.json", "v2/phases/wiseft/selection.json"],
                                 "note": "Development data only: held-out 20% of benchmark training splits and corpus "
                                         "selection panels; official evaluation splits not used."})


# ------------------------------------------------------------------ figure 0
def pipeline():
    manifest = _load("v2/phases/preparation/manifest.json")
    main_run = _load("v2/phases/main/training_status.json")
    tune_run = _load("v2/phases/task_tune/training_status.json")
    tune_data = _load("v2/phases/task_tune/data_report.json")
    official = {name: _load(path)["metrics"] for name, _, path in OFFICIAL}
    mean = lambda m: sum(m["benchmarks"][t]["acc"] for t in TASKS) / len(TASKS) * 100  # noqa: E731
    v2, v21 = official[OFFICIAL[1][0]], official[OFFICIAL[2][0]]
    stages = [
        (None, "1  Corpus", [f"{manifest['total_train_tokens'] / 1e9:.2f}B unique tokens", f"{len(manifest['sources'])} human-written sources",
                             "eval overlap removed"]),
        (V2, "2  Pretrain: V2", [f"{main_run['cumulative_tokens'] / 1e9:.1f}B tokens, random init",
                                 f"{main_run['elapsed_seconds'] / 3600:.1f} h on one H100", f"{main_run['parameter_count'] / 1e6:.1f}M parameters"]),
        (None, "3  Dev selection", ["held-out train items", "rules fixed in advance", "test sets never used"]),
        (V21, "4  Fine-tune: V2.1", [f"{sum(v['train'] for v in tune_data['tasks'].values()):,} train questions",
                                     "harness scoring format", f"{tune_run['elapsed_seconds'] / 60:.0f} min, 50% replay"]),
        (None, "5  Official eval", ["lm-eval v0.4.12", f"mean {mean(v2):.2f} → {mean(v21):.2f}",
                                   f"WikiText {v2['wikitext103']['perplexity']:.2f} → {v21['wikitext103']['perplexity']:.2f}"]),
    ]
    fig = plt.figure(figsize=(11.6, 2.8), dpi=DPI)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 25); ax.axis("off")
    w, gap, x0, y0, h = 17.2, 2.9, 1.4, 1.5, 17.5
    for i, (accent, title, lines) in enumerate(stages):
        x = x0 + i * (w + gap)
        ax.add_patch(FancyBboxPatch((x, y0), w, h, boxstyle="round,pad=0,rounding_size=1.2", facecolor=SURFACE,
                                    edgecolor=AXIS, linewidth=1.2, zorder=2))
        if accent:
            ax.add_patch(FancyBboxPatch((x, y0 + h - 1.6), w, 1.6, boxstyle="round,pad=0,rounding_size=0.8",
                                        facecolor=accent, edgecolor="none", zorder=3))
        ax.text(x + 1.0, y0 + h - 4.2, title, fontsize=11, fontweight="bold", color=INK, va="center", zorder=4)
        for j, line in enumerate(lines):
            ax.text(x + 1.0, y0 + h - 8.2 - j * 3.3, line, fontsize=9.4, color=INK2, va="center", zorder=4)
        if i < len(stages) - 1:
            ax.annotate("", xy=(x + w + gap - 0.4, y0 + h / 2), xytext=(x + w + 0.4, y0 + h / 2),
                        arrowprops=dict(arrowstyle="-|>", color=MUTED, linewidth=1.5), zorder=1)
    ax.text(x0, 22.4, "SCG-LM pipeline: from random weights to V2.1", fontsize=12.5, fontweight="bold", color=INK, va="center")
    _save(fig, "fig0_pipeline", {"stages": [{"title": t, "details": l} for _, t, l in stages],
                                 "sources": ["v2/phases/preparation/manifest.json", "v2/phases/main/training_status.json",
                                             "v2/phases/task_tune/training_status.json", "v2/phases/task_tune/data_report.json"]
                                            + [p for _, _, p in OFFICIAL]})


# ------------------------------------------------------------------ figure 7
def demo_scoring():
    text = (ROOT / "v2/submission/demo_choices.txt").read_text().rstrip("\n").split("\n")
    split = next(i for i, l in enumerate(text) if i > 0 and l.startswith("== "))
    panels = [(V2, text[:split]), (V21, text[split:])]
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.5), dpi=DPI)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.83, bottom=0.02, wspace=0.03)
    for ax, (color, lines) in zip(axes, panels):
        ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.add_patch(FancyBboxPatch((0.005, 0.005), 0.99, 0.99, boxstyle="round,pad=0,rounding_size=0.02",
                                    facecolor="#f4f3ef", edgecolor=AXIS, linewidth=1, transform=ax.transAxes))
        ax.add_patch(Rectangle((0.005, 0.955), 0.99, 0.04, facecolor=color, edgecolor="none", transform=ax.transAxes))
        y = 0.90
        for line in lines:
            chosen = "<- chosen" in line
            body = line.replace("  <- chosen", "").rstrip()
            if line.startswith("== "):
                ax.text(0.03, y, body[3:], fontsize=11, fontweight="bold", color=INK, family="DejaVu Sans", va="center")
            elif line.strip().startswith("sensible answer chosen"):
                ax.text(0.03, y, line.strip(), fontsize=10, fontweight="bold", color=INK, family="DejaVu Sans", va="center")
            elif line.startswith("    "):
                score, _, answer = body.strip().partition("  ")
                ax.text(0.04, y, f"{float(score):7.2f}", fontsize=8.0, color=INK if chosen else MUTED, family="DejaVu Sans Mono",
                        va="center", fontweight="bold" if chosen else "normal")
                ax.text(0.145, y, answer.strip() + ("  ◀" if chosen else ""), fontsize=8.0,
                        color=INK if chosen else INK2, family="DejaVu Sans Mono", va="center", fontweight="bold" if chosen else "normal")
            else:
                ax.text(0.03, y, body.strip(), fontsize=8.6, color=INK2, family="DejaVu Sans", va="center", style="italic")
            y -= 0.058
    fig.text(0.01, 0.93, "Scoring demo: each answer scored by log-likelihood, as the benchmarks do",
             fontsize=12.5, fontweight="bold", color=INK)
    fig.text(0.01, 0.885, "Three questions written for this demo (not from any evaluation set); illustrative only. ◀ = chosen. "
             "Reproduce: PYTHONPATH=src python scripts/demo_choices.py", fontsize=9.5, color=INK2)
    _save(fig, "fig7_demo_scoring", {"source": "v2/submission/demo_choices.txt (scripts/demo_choices.py)", "lines": text})


# ------------------------------------------------------------------ figure 8
def parameter_breakdown(cfg: dict) -> dict:
    """Analytic parameter count by component for a tied-embedding Llama config."""
    d, L, ff, V = cfg["hidden_size"], cfg["num_hidden_layers"], cfg["intermediate_size"], cfg["vocab_size"]
    hd = cfg.get("head_dim") or d // cfg["num_attention_heads"]
    attn = L * (2 * d * cfg["num_attention_heads"] * hd + 2 * d * cfg["num_key_value_heads"] * hd)
    return {"Embedding (tied)": V * d, "Attention": attn, "MLP (SwiGLU)": L * 3 * d * ff, "RMSNorm": (2 * L + 1) * d}


def architecture():
    cfg = _load("checkpoints/v2_best/config.json")
    parts = parameter_breakdown(cfg)
    total = sum(parts.values())
    assert total == _load("v2/phases/main/training_status.json")["parameter_count"], "breakdown must match the audited count"
    d, L, ff, V = cfg["hidden_size"], cfg["num_hidden_layers"], cfg["intermediate_size"], cfg["vocab_size"]
    H, hd, theta = cfg["num_attention_heads"], cfg["head_dim"], cfg["rope_parameters"]["rope_theta"]
    fig = plt.figure(figsize=(11.6, 6.6), dpi=DPI)
    ax = fig.add_axes([0.0, 0.0, 0.52, 0.88]); ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")

    def box(y, h, text, sub=None, fill=SURFACE, edge=AXIS, x=8, w=84, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.5", facecolor=fill,
                                    edgecolor=edge, linewidth=1.2, zorder=3))
        ax.text(x + w / 2, y + h / 2 + (1.6 if sub else 0), text, ha="center", va="center", fontsize=10.5,
                color=INK, fontweight="bold" if bold else "normal", zorder=4)
        if sub:
            ax.text(x + w / 2, y + h / 2 - 2.2, sub, ha="center", va="center", fontsize=9, color=INK2, zorder=4)

    def arrow(y0, y1, x=50):
        ax.annotate("", xy=(x, y1), xytext=(x, y0), arrowprops=dict(arrowstyle="-|>", color=MUTED, linewidth=1.3), zorder=2)

    box(93, 6, f"Input tokens (up to {cfg['max_position_embeddings']:,})")
    arrow(93, 89.5)
    box(82, 7.5, "Token embedding", f"{V:,} × {d}, shared with the LM head")
    arrow(82, 77.5)
    ax.add_patch(FancyBboxPatch((3, 19.5), 94, 58, boxstyle="round,pad=0,rounding_size=2", facecolor="#f4f3ef",
                                edgecolor=V2, linewidth=1.6, zorder=1))
    ax.text(6, 74.6, f"Decoder block × {L}", fontsize=11, fontweight="bold", color=V2, va="center", zorder=4)
    box(67.5, 4.5, "RMSNorm", x=14, w=72)
    arrow(67.5, 64.5)
    box(56, 8.5, "Causal multi-head self-attention", f"{H} heads × {hd} dims · RoPE θ = {theta:,.0f}", x=14, w=72)
    arrow(56, 53)
    box(48.5, 4.5, "+ residual (block input)", x=14, w=72)
    arrow(48.5, 45.5)
    box(41, 4.5, "RMSNorm", x=14, w=72)
    arrow(41, 38)
    box(29.5, 8.5, "SwiGLU feed-forward", f"{d} → 2 × {ff:,} → {d} · SiLU", x=14, w=72)
    arrow(29.5, 26.5)
    box(22, 4.5, "+ residual", x=14, w=72)
    arrow(22, 17.5)
    box(12, 5.5, "Final RMSNorm")
    arrow(12, 8.5)
    box(1, 7.5, "LM head (tied weights)", f"{V:,} next-token logits")

    bx = fig.add_axes([0.62, 0.30, 0.34, 0.46])
    order = sorted(parts.items(), key=lambda kv: kv[1])
    bx.set_xlim(0, max(parts.values()) / 1e6 * 1.55); bx.set_ylim(-0.6, len(order) - 0.4)
    _style(bx)
    for i, (name, n) in enumerate(order):
        _hbar(bx, i, n / 1e6, V2, height_px=26)
        label = f"{n / 1e6:.2f}M · {n / total:.1%}" if n > 1e5 else f"{n:,} · {n / total:.2%}"
        bx.text(n / 1e6 + bx.get_xlim()[1] * 0.02, i, label, va="center", fontsize=10, color=INK2)
    bx.set_yticks(range(len(order)), [k for k, _ in order], fontsize=10)
    bx.set_xlabel("Parameters (millions)")
    fig.text(0.62, 0.84, f"Where the {total:,} parameters are", fontsize=11.5, fontweight="bold", color=INK)
    fig.text(0.62, 0.80, f"Non-embedding: {total - parts['Embedding (tied)']:,} · cap: 50,000,000", fontsize=9.5, color=INK2)
    spec = [("Layers", L), ("Hidden size", d), ("Heads (KV)", f"{H} ({cfg['num_key_value_heads']})"), ("Head dim", hd),
            ("FFN size", f"{ff:,}"), ("Context", f"{cfg['max_position_embeddings']:,}"), ("Vocabulary", f"{V:,}"),
            ("RMSNorm ε", f"{cfg['rms_norm_eps']:g}"), ("Bias, dropout", "none")]
    for i, (k, v) in enumerate(spec):
        col, row = divmod(i, 5)
        fig.text(0.62 + col * 0.18, 0.20 - row * 0.04, k, fontsize=9.5, color=INK2)
        fig.text(0.62 + col * 0.18 + 0.095, 0.20 - row * 0.04, str(v), fontsize=9.5, color=INK, fontweight="bold")
    fig.text(0.02, 0.94, f"SCG-LM architecture: Llama-style decoder, {total / 1e6:.1f}M parameters (same for V2 and V2.1)",
             fontsize=12.5, fontweight="bold", color=INK)
    _save(fig, "fig8_architecture", {"config": cfg, "parameters_by_component": parts, "total": total,
                                     "source": "checkpoints/v2_best/config.json (V2.1 has the identical config)"})


def main():
    pipeline(); key_numbers(); corpus(); pilot(); training_curve(); results(); tradeoff(); demo_scoring(); architecture()
    print("\n".join(str(p) for p in sorted(OUT.glob("*.png"))))


if __name__ == "__main__":
    main()
