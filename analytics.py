"""
analytics.py — Chart generation for MindReframer analytics dashboard.
Uses matplotlib + seaborn (100% free, open-source).
Save this file in the ROOT of your project folder.
"""

import io
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend — required for Streamlit
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

# ── Design tokens (match app.py palette) ──────────────────────────────
BG_COLOR       = "#0F1117"
CARD_BG        = "#1A1D27"
ACCENT_RED     = "#E53E3E"
ACCENT_GREEN   = "#38A169"
ACCENT_BLUE    = "#4299E1"
ACCENT_YELLOW  = "#ECC94B"
ACCENT_PURPLE  = "#805AD5"
TEXT_PRIMARY   = "#E2E8F0"
TEXT_SECONDARY = "#718096"
GRID_COLOR     = "#2D3748"

DISTORTION_COLORS = {
    "Catastrophizing":        ACCENT_RED,
    "All-or-Nothing Thinking": ACCENT_YELLOW,
    "Overgeneralization":     ACCENT_PURPLE,
    "Emotional Reasoning":    ACCENT_BLUE,
    "Should Statements":      "#ED8936",  # orange
}

def _apply_dark_style(fig, ax):
    fig.patch.set_facecolor(BG_COLOR)
    ax.set_facecolor(CARD_BG)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=9)
    ax.xaxis.label.set_color(TEXT_SECONDARY)
    ax.yaxis.label.set_color(TEXT_SECONDARY)
    ax.title.set_color(TEXT_PRIMARY)
    for spine in ax.spines.values():
        spine.set_edgecolor(GRID_COLOR)
    ax.yaxis.grid(True, color=GRID_COLOR, linewidth=0.5, linestyle="--")
    ax.set_axisbelow(True)


def fig_to_bytes(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    buf.seek(0)
    return buf.read()


# ── Chart 1: Distortion frequency bar chart ──────────────────────────

def chart_distortion_frequency(freq_dict: dict) -> bytes:
    """
    freq_dict: {distortion_name: count}
    Returns PNG bytes.
    """
    if not freq_dict:
        return _empty_chart("No distortions recorded yet.")

    labels = list(freq_dict.keys())
    counts = list(freq_dict.values())
    colors = [DISTORTION_COLORS.get(l, ACCENT_BLUE) for l in labels]

    fig, ax = plt.subplots(figsize=(7, 3.5))
    bars = ax.barh(labels, counts, color=colors, height=0.55, zorder=3)

    # Value labels on bars
    for bar, count in zip(bars, counts):
        ax.text(
            bar.get_width() + 0.1, bar.get_y() + bar.get_height() / 2,
            str(count), va="center", ha="left",
            color=TEXT_PRIMARY, fontsize=9, fontweight="bold"
        )

    ax.set_xlabel("Times detected", fontsize=9)
    ax.set_title("Distortion Frequency (Last 30 Days)", fontsize=11, fontweight="bold", pad=12)
    ax.invert_yaxis()
    _apply_dark_style(fig, ax)
    plt.tight_layout()
    data = fig_to_bytes(fig)
    plt.close(fig)
    return data


# ── Chart 2: Daily journaling activity line chart ────────────────────

def chart_daily_activity(daily_counts: list) -> bytes:
    """
    daily_counts: [(date_str, count), ...]
    Returns PNG bytes.
    """
    if not daily_counts:
        return _empty_chart("No journal history to display.")

    dates, counts = zip(*daily_counts)
    df = pd.DataFrame({"date": pd.to_datetime(dates), "entries": counts})

    fig, ax = plt.subplots(figsize=(7, 3))
    ax.fill_between(df["date"], df["entries"], alpha=0.25, color=ACCENT_BLUE)
    ax.plot(df["date"], df["entries"], color=ACCENT_BLUE, linewidth=2, marker="o", markersize=4)

    ax.set_ylabel("Entries", fontsize=9)
    ax.set_title("Daily Journaling Activity", fontsize=11, fontweight="bold", pad=12)
    plt.xticks(rotation=30, ha="right", fontsize=8)
    _apply_dark_style(fig, ax)
    plt.tight_layout()
    data = fig_to_bytes(fig)
    plt.close(fig)
    return data


# ── Chart 3: Distortion distribution pie chart ───────────────────────

def chart_distortion_pie(freq_dict: dict) -> bytes:
    if not freq_dict:
        return _empty_chart("No data for pie chart.")

    labels = list(freq_dict.keys())
    sizes  = list(freq_dict.values())
    colors = [DISTORTION_COLORS.get(l, ACCENT_BLUE) for l in labels]

    fig, ax = plt.subplots(figsize=(5, 4))
    wedges, texts, autotexts = ax.pie(
        sizes,
        labels=None,
        colors=colors,
        autopct="%1.0f%%",
        startangle=140,
        pctdistance=0.75,
        wedgeprops=dict(width=0.6, edgecolor=BG_COLOR, linewidth=2),
    )
    for at in autotexts:
        at.set_color(TEXT_PRIMARY)
        at.set_fontsize(9)

    legend_patches = [mpatches.Patch(color=c, label=l) for c, l in zip(colors, labels)]
    ax.legend(
        handles=legend_patches, loc="lower center", bbox_to_anchor=(0.5, -0.18),
        ncol=2, fontsize=8, frameon=False,
        labelcolor=TEXT_SECONDARY
    )
    ax.set_title("Distortion Breakdown", fontsize=11, fontweight="bold", pad=12, color=TEXT_PRIMARY)
    fig.patch.set_facecolor(BG_COLOR)
    plt.tight_layout()
    data = fig_to_bytes(fig)
    plt.close(fig)
    return data


# ── Chart 4: Mood trend line chart ───────────────────────────────────

def chart_mood_trend(daily_moods: list) -> bytes:
    """
    daily_moods: [(date_str, avg_mood), ...]
    Returns PNG bytes.
    """
    if not daily_moods:
        return _empty_chart("No mood data recorded yet.\nRate your mood before analyzing an entry.")

    dates, moods = zip(*daily_moods)
    df = pd.DataFrame({"date": pd.to_datetime(dates), "mood": moods})

    fig, ax = plt.subplots(figsize=(7, 3))

    # Colour the fill by mood level (green = high, red = low)
    ax.fill_between(df["date"], df["mood"], 1, alpha=0.20, color=ACCENT_GREEN)
    ax.plot(df["date"], df["mood"], color=ACCENT_GREEN, linewidth=2, marker="o", markersize=5)

    # Annotate each point
    for _, row in df.iterrows():
        ax.text(row["date"], row["mood"] + 0.1, f"{row['mood']:.1f}",
                ha="center", va="bottom", color=TEXT_PRIMARY, fontsize=8)

    ax.set_ylim(0.5, 5.5)
    ax.set_yticks([1, 2, 3, 4, 5])
    ax.set_yticklabels(["1 😞", "2 😕", "3 😐", "4 🙂", "5 😊"], fontsize=9)
    ax.set_ylabel("Mood", fontsize=9)
    ax.set_title("Daily Mood Trend", fontsize=11, fontweight="bold", pad=12)
    plt.xticks(rotation=30, ha="right", fontsize=8)
    _apply_dark_style(fig, ax)
    plt.tight_layout()
    data = fig_to_bytes(fig)
    plt.close(fig)
    return data


# ── Fallback empty chart ──────────────────────────────────────────────

def _empty_chart(message: str) -> bytes:
    fig, ax = plt.subplots(figsize=(6, 2.5))
    ax.text(0.5, 0.5, message, ha="center", va="center",
            color=TEXT_SECONDARY, fontsize=10, transform=ax.transAxes)
    ax.set_axis_off()
    _apply_dark_style(fig, ax)
    data = fig_to_bytes(fig)
    plt.close(fig)
    return data