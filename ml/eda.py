"""Week 1 exploration: what drives a long stay (not adopted after 100 days)?

Writes charts to reports/figures/ and key numbers to reports/eda_stats.json.
Run: uv run python ml/eda.py
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from features import CLASS_LABELS, FIGURES, LONG_STAY, REPORTS, derived_features, load_labels, load_train

# Reference palette (light mode): categorical slots 1-2, text inks, recessive grid.
BLUE, ORANGE = "#257de0", "#f47230"
TEXT, TEXT2, GRID, REF = "#191919", "#666666", "#e6e6e6", "#9c9c9c"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.titlecolor": TEXT,
    "axes.titlesize": 11, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "figure.dpi": 130, "savefig.bbox": "tight",
})


def long_stay_rate(df: pd.DataFrame, by: pd.Series) -> pd.DataFrame:
    g = df.assign(_k=by, _ls=(df.AdoptionSpeed == LONG_STAY)).groupby("_k", observed=True)["_ls"]
    return pd.DataFrame({"rate": g.mean() * 100, "n": g.size()})


def bar_panel(ax, table: pd.DataFrame, title: str, overall: float) -> None:
    x = np.arange(len(table))
    ax.bar(x, table["rate"], width=0.62, color=BLUE, edgecolor="white", linewidth=2)
    ax.axhline(overall, color=REF, linewidth=1.2, linestyle=(0, (4, 3)), zorder=0.5)
    for xi, (rate, n) in zip(x, table[["rate", "n"]].itertuples(index=False)):
        ax.text(xi, rate + 1.2, f"{rate:.0f}%", ha="center", va="bottom", fontsize=8.5, color=TEXT,
                bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none"))
    ax.set_xticks(x, [f"{i}\nn={n:,}" for i, n in zip(table.index, table["n"])], fontsize=8)
    ax.set_ylim(0, 75)
    ax.set_title(title, loc="left")


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    df = load_train()
    d = derived_features(df)
    labels = load_labels()
    overall = (df.AdoptionSpeed == LONG_STAY).mean() * 100

    # Figure 1: how long pets wait, dogs vs cats (share within species).
    share = (pd.crosstab(df.Type.map({1: "Dogs", 2: "Cats"}), df.AdoptionSpeed, normalize="index") * 100)
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    x = np.arange(5)
    w = 0.36
    for i, (sp, color) in enumerate([("Dogs", BLUE), ("Cats", ORANGE)]):
        vals = share.loc[sp].values
        ax.bar(x + (i - 0.5) * w, vals, width=w, color=color, edgecolor="white", linewidth=2, label=sp)
    for xi in [4]:
        for i, sp in enumerate(["Dogs", "Cats"]):
            v = share.loc[sp].iloc[xi]
            ax.text(xi + (i - 0.5) * w, v + 0.8, f"{v:.0f}%", ha="center", fontsize=8.5, color=TEXT)
    ax.set_xticks(x, CLASS_LABELS)
    ax.set_ylabel("% of listings")
    ax.set_xlabel("Time until adoption")
    ax.set_title("Dogs are more likely than cats to wait 100+ days", loc="left")
    ax.legend(frameon=False, loc="upper left")
    fig.savefig(FIGURES / "01_wait_by_species.png")
    plt.close(fig)

    # Figure 2: long-stay rate across listing features (small multiples, one hue).
    panels = [
        ("Age", pd.cut(df.Age, [-1, 2, 5, 12, 36, 300],
                       labels=["0-2 mo", "3-5 mo", "6-12 mo", "1-3 y", "3 y+"])),
        ("Photos", pd.cut(df.PhotoAmt, [-1, 0, 2, 5, 100], labels=["0", "1-2", "3-5", "6+"])),
        ("Pure vs mixed breed", d.is_mixed_breed.map({0: "pure", 1: "mixed"})),
        ("Sterilized", df.Sterilized.map({1: "yes", 2: "no", 3: "unsure"})),
        ("Pets in listing", pd.cut(df.Quantity, [0, 1, 3, 30], labels=["1", "2-3", "4+"])),
        ("Description length", pd.cut(d.desc_words, [-1, 20, 60, 150, 5000],
                                      labels=["<=20 w", "21-60", "61-150", "150+"])),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.0), sharey=True)
    tables = {}
    for ax, (title, by) in zip(axes.flat, panels):
        t = long_stay_rate(df, by)
        tables[title] = t.round(1).reset_index(names="group").to_dict("records")
        bar_panel(ax, t, title, overall)
    for ax in axes[:, 0]:
        ax.set_ylabel("% not adopted after 100 days")
    fig.suptitle(f"Long-stay rate by listing feature (dashed line = overall {overall:.0f}%)",
                 x=0.01, ha="left", color=TEXT, fontsize=12)
    fig.tight_layout()
    fig.savefig(FIGURES / "02_long_stay_drivers.png")
    plt.close(fig)

    # Figure 3: long-stay rate by state (states with >= 100 listings).
    st = long_stay_rate(df, df.State.map(labels["state"]))
    st = st[st.n >= 100].sort_values("rate")
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    y = np.arange(len(st))
    ax.barh(y, st.rate, height=0.6, color=BLUE, edgecolor="white", linewidth=2)
    ax.axvline(overall, color=REF, linewidth=1.2, linestyle=(0, (4, 3)), zorder=0.5)
    for yi, rate in zip(y, st["rate"]):
        ax.text(rate - 0.6, yi, f"{rate:.0f}%", ha="right", va="center", fontsize=8.5, color="white")
    ax.set_yticks(y, [f"{s}  (n={n:,})" for s, n in zip(st.index, st["n"])])
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.set_xlim(0, 60)
    ax.set_xlabel("% not adopted after 100 days")
    ax.set_title("Long-stay rate by state (states with 100+ listings)", loc="left")
    fig.savefig(FIGURES / "03_long_stay_by_state.png")
    plt.close(fig)

    rescuer_n = df.RescuerID.value_counts()
    stats = {
        "n_listings": len(df),
        "overall_long_stay_pct": round(overall, 1),
        "class_counts": df.AdoptionSpeed.value_counts().sort_index().to_dict(),
        "long_stay_pct_by_species": (df.groupby("Type").AdoptionSpeed
                                     .apply(lambda s: round((s == LONG_STAY).mean() * 100, 1))
                                     .rename({1: "dog", 2: "cat"}).to_dict()),
        "rescuers": int(rescuer_n.size),
        "rescuers_with_1_listing": int((rescuer_n == 1).sum()),
        "listings_from_top10_rescuers_pct": round(rescuer_n.head(10).sum() / len(df) * 100, 1),
        "panels": tables,
        "states": st.round(1).reset_index(names="state").to_dict("records"),
    }
    (REPORTS / "eda_stats.json").write_text(json.dumps(stats, indent=2, default=int))
    print(json.dumps({k: v for k, v in stats.items() if k not in ("panels", "states")}, indent=2, default=int))
    for k, v in tables.items():
        print(k, [(r["group"], r["rate"], r["n"]) for r in v])


if __name__ == "__main__":
    main()
