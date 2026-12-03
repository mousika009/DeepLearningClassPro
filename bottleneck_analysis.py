import argparse
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ============================================================
# 0. COMMAND LINE OPTIONS
# ============================================================

parser = argparse.ArgumentParser(
    description="Find the bottleneck in a request trace"
)

parser.add_argument(
    "traces",
    nargs="+",
    help="one or more trace JSON files"
)

parser.add_argument(
    "--price",
    type=float,
    default=None,
    help="price of the machine per hour"
)

parser.add_argument(
    "--keep-first",
    action="store_true",
    help="keep the first run instead of skipping warm-up"
)

parser.add_argument(
    "--out",
    default="docs",
    help="folder for the report and chart"
)

args = parser.parse_args()

if args.price is not None and args.price <= 0:
    parser.error("--price must be greater than zero")

out_dir = Path(args.out)
out_dir.mkdir(parents=True, exist_ok=True)


# ============================================================
# 1. CATEGORIES
# ============================================================

CATEGORIES = [
    "Serving / I/O",
    "CPU preprocessing",
    "Memory transfer",
    "Compute",
    "Postprocessing"
]

ALL_CATEGORIES = CATEGORIES + ["Unclassified"]

COLOURS = {
    "Serving / I/O": "#888780",
    "CPU preprocessing": "#378ADD",
    "Memory transfer": "#EF9F27",
    "Compute": "#1D9E75",
    "Postprocessing": "#7F77DD",
    "Unclassified": "#D3D3D3"
}

BY_NAME = {
    "receive upload": "Serving / I/O",
    "decode image": "CPU preprocessing",
    "letterbox resize": "CPU preprocessing",
    "to tensor": "CPU preprocessing",
    "host to device": "Memory transfer",
    "model forward": "Compute",
    "NMS": "Postprocessing",
    "rescale boxes": "Postprocessing",
    "serialise response": "Serving / I/O"
}

KEYWORDS = [
    ("receive", "Serving / I/O"),
    ("serialis", "Serving / I/O"),
    ("decode", "CPU preprocessing"),
    ("letterbox", "CPU preprocessing"),
    ("tensor", "CPU preprocessing"),
    ("device", "Memory transfer"),
    ("forward", "Compute"),
    ("nms", "Postprocessing"),
    ("rescale", "Postprocessing")
]


# ============================================================
# 2. REPORT FUNCTION
# ============================================================

report = []


def say(line=""):
    print(line)
    report.append(line)


# ============================================================
# 3. CLASSIFY PROCESSING STAGES
# ============================================================

def classify(name):

    """Classify a stage using its exact name or keywords."""

    if name in BY_NAME:
        return BY_NAME[name]

    for word, category in KEYWORDS:

        if word in name.lower():
            return category

    return "Unclassified"


# ============================================================
# 4. LOAD JSON TRACE FILES
# ============================================================

def load_runs(path):

    data = json.loads(
        Path(path).read_text(encoding="utf-8")
    )

    return data if isinstance(data, list) else [data]


# ============================================================
# 5. ANALYSE ONE TRACE
# ============================================================

def analyse(path):

    runs = load_runs(path)

    if not runs:
        raise ValueError("Trace file contains no runs")

    skipped = 0

    # Skip first run because it normally includes warm-up

    if len(runs) > 1 and not args.keep_first:

        runs = runs[1:]
        skipped = 1

    if not runs:
        raise ValueError("No runs available after warm-up")

    first = runs[0]

    # Collect stage timings

    ms_by_stage = {}

    for run in runs:

        for stage in run["stages"]:

            name = stage["name"]
            ms = float(stage["ms"])

            if ms < 0:
                raise ValueError("Stage time cannot be negative")

            ms_by_stage.setdefault(name, []).append(ms)

    # Calculate median time for each stage

    rows = [
        (
            name,
            classify(name),
            statistics.median(values)
        )
        for name, values in ms_by_stage.items()
    ]

    # Preserve original stage order

    total = sum(ms for _, _, ms in rows)

    if total <= 0:
        raise ValueError("Total stage time must be greater than zero")

    recorded = statistics.median(
        [
            float(run["total_ms"])
            for run in runs
            if "total_ms" in run
        ] or [total]
    )

    # Calculate category totals

    by_category = {
        category: sum(
            ms
            for _, cat, ms in rows
            if cat == category
        )
        for category in ALL_CATEGORIES
    }

    # ========================================================
    # DISPLAY TRACE DETAILS
    # ========================================================

    say(f"\n=== {path} ===")

    say(
        f"Source : {first.get('source', 'not stated')}"
    )

    say(
        f"Device : {first.get('device', '?')} | "
        f"runs used: {len(runs)}"
        + (
            " (first run skipped as warm-up)"
            if skipped else ""
        )
    )

    say(
        f"\n{'#':>2}  "
        f"{'stage':<20}"
        f"{'category':<19}"
        f"{'ms':>8}  "
        f"{'share':>6}"
    )

    for i, (name, category, ms) in enumerate(rows, 1):

        share = ms / total

        bar = "#" * round(share * 40)

        say(
            f"{i:>2}  "
            f"{name:<20}"
            f"{category:<19}"
            f"{ms:>8.2f}  "
            f"{share:>6.1%}  "
            f"{bar}"
        )

    say(
        f"\nSum of stage times: {total:.2f} ms "
        f"(recorded total {recorded:.2f} ms)"
    )

    # ========================================================
    # CATEGORY-WISE ANALYSIS
    # ========================================================

    say("\nBy category:")

    for category in ALL_CATEGORIES:

        ms = by_category[category]

        if ms == 0 and category == "Unclassified":
            continue

        share = ms / total

        bar = "#" * round(share * 40)

        say(
            f"  {category:<19}"
            f"{ms:>8.2f} ms  "
            f"{share:>6.1%}  "
            f"{bar}"
        )

    # ========================================================
    # IDENTIFY BOTTLENECK
    # ========================================================

    name, category, ms = max(
        rows,
        key=lambda row: row[2]
    )

    bottleneck_share = ms / total

    say(
        f"\nLargest stage: {name} ({category}), "
        f"{ms:.2f} ms = {bottleneck_share:.1%} "
        f"of the measured time"
    )

    say(
        f"PROFILE FIRST: {name}. "
        "Any saving in the largest stage has the largest "
        "possible effect."
    )

    # ========================================================
    # RULES OF THUMB
    # ========================================================

    hints = []

    if str(first.get("device", "")).lower() == "cpu":

        hints.append(
            "This ran on the CPU, so 'host to device' costs "
            "almost nothing. On a GPU machine it will not be "
            "zero, and the compute stage should shrink."
        )

    if by_category["CPU preprocessing"] / total > 0.25:

        hints.append(
            "CPU preprocessing is over 25% of the time. "
            "A fast GPU would sit waiting for it. Look at "
            "decoding, resizing and tensor conversion before "
            "tuning the model."
        )

    if by_category["Memory transfer"] / total > 0.10:

        hints.append(
            "Memory transfer is over 10% of the time. "
            "Check for avoidable copies."
        )

    if by_category["Compute"] / total > 0.50:

        hints.append(
            "Compute is over half of the time. Faster precision "
            "(FP16, INT8), TensorRT and a GPU are the levers "
            "(Sessions 13 and 14)."
        )

    if by_category["Postprocessing"] / total > 0.15:

        hints.append(
            "Postprocessing is over 15% of the time. "
            "NMS cost grows with the number of candidate boxes."
        )

    if len(runs) == 1 and not skipped:

        hints.append(
            "This is a single run, so it may include warm-up. "
            "Use collect_trace.py to measure repeated runs."
        )

    hints.append(
        "Not measured here: time waiting in a queue and "
        "network time. They appear when a server such as "
        "Triton is added."
    )

    say("\nRules of thumb applied to this trace:")

    for hint in hints:
        say(f"  - {hint}")

    # ========================================================
    # AMDahl's LAW: WHAT IF THE BOTTLENECK IS FASTER?
    # ========================================================

    say(
        f"\nWhat if '{name}' were faster? "
        "(other stages unchanged)"
    )

    for factor in (2, 10):

        new_total = total - ms + ms / factor

        say(
            f"  {factor:>2}x faster -> "
            f"{new_total:7.2f} ms total, "
            f"overall speed-up {total / new_total:.2f}x"
        )

    floor = total - ms

    if floor > 0:

        say(
            f"  free (0 ms)  -> {floor:7.2f} ms total, "
            f"overall speed-up {total / floor:.2f}x "
            "<- the limit"
        )

    else:

        say(
            "  free (0 ms) -> 0 ms total "
            "<- no other measured stages"
        )

    # ========================================================
    # THROUGHPUT AND COST
    # ========================================================

    per_second = 1000 / total

    say(
        f"\nThroughput for one request at a time: "
        f"{per_second:.2f} images per second"
    )

    if args.price is not None:

        cost = (recorded / 1000 / 3600) * args.price

        per_price = per_second * 3600 / args.price

        say(
            f"Estimated cost per request: {cost:.8f}"
        )

        say(
            f"At a price of {args.price} per hour: "
            f"{per_second:.2f} x 3600 / {args.price} "
            f"= {per_price:,.0f} images per unit of price"
        )

    # Return analysis results for comparison and charts

    return {
        "path": str(path),
        "rows": rows,
        "total": total,
        "recorded": recorded,
        "by_category": by_category,
        "device": first.get("device", "?"),
        "bottleneck": name
    }


# ============================================================
# 6. MAIN PROGRAM: ANALYSE ALL TRACES
# ============================================================

results = []

for trace in args.traces:

    try:

        result = analyse(trace)

        results.append(result)

    except (
        FileNotFoundError,
        json.JSONDecodeError,
        KeyError,
        TypeError,
        ValueError
    ) as error:

        say(f"\nError processing {trace}: {error}")


# ============================================================
# 7. COMPARE MULTIPLE TRACES
# ============================================================

if len(results) > 1:

    say("\n=== COMPARISON: share of time by category ===")

    say(
        f"{'category':<19}"
        + "".join(
            f"{Path(r['path']).stem[:18]:>20}"
            for r in results
        )
    )

    for category in CATEGORIES:

        say(
            f"{category:<19}"
            + "".join(
                f"{r['by_category'][category] / r['total']:>20.1%}"
                for r in results
            )
        )

    say(
        f"{'total (ms)':<19}"
        + "".join(
            f"{r['total']:>20.2f}"
            for r in results
        )
    )

    say(
        "\nThe bottleneck moves when the hardware changes. "
        "Optimise the stage that is largest on the machine "
        "you will actually serve from."
    )


# ============================================================
# 8. GENERATE COMBINED LATENCY CHART
# ============================================================

if results:

    fig, axes = plt.subplots(
        1,
        len(results),
        figsize=(6.5 * len(results), 4.2),
        squeeze=False
    )

    for ax, result in zip(axes[0], results):

        names = [
            name
            for name, _, _ in result["rows"]
        ][::-1]

        values = [
            ms
            for _, _, ms in result["rows"]
        ][::-1]

        colours = [
            COLOURS.get(category, "#cccccc")
            for _, category, _ in result["rows"]
        ][::-1]

        ax.barh(
            names,
            values,
            color=colours
        )

        for y, value in enumerate(values):

            ax.text(
                value,
                y,
                f" {value:.2f}" if value < 1 else f" {value:.1f}",
                va="center",
                fontsize=8
            )

        ax.set_xlim(
            0,
            max(values) * 1.15
        )

        ax.set_title(
            f"{Path(result['path']).stem} "
            f"({result['device']}, {result['total']:.0f} ms)",
            fontsize=10
        )

        ax.set_xlabel("milliseconds")

    handles = [
        plt.Rectangle(
            (0, 0),
            1,
            1,
            color=COLOURS[category]
        )
        for category in CATEGORIES
    ]

    fig.legend(
        handles,
        CATEGORIES,
        loc="lower center",
        ncol=5,
        fontsize=8,
        frameon=False
    )

    plt.tight_layout(
        rect=(0, 0.07, 1, 1)
    )

    chart_path = out_dir / "latency_breakdown.png"

    plt.savefig(
        chart_path,
        dpi=110
    )

    plt.close()

    say(f"\nChart saved: {chart_path}")


# ============================================================
# 9. SAVE FINAL MARKDOWN REPORT
# ============================================================

report_path = out_dir / "bottleneck_report.md"

report_path.write_text(
    "\n".join(report) + "\n",
    encoding="utf-8"
)

say(
    f"\nSaved: {report_path}"
)

print("\nAnalysis completed successfully.")