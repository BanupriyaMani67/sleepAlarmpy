"""
analytics.py
------------
Matplotlib chart generation and PDF / CSV report export.
"""

import os
import csv
import io
from datetime import datetime, timedelta
from typing import List, Dict, Tuple

import matplotlib
matplotlib.use("Agg")          # headless backend — no separate window
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.figure import Figure

import database as db

REPORTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reports")


# ── Colour palette ─────────────────────────────────────────────────────────────
PALETTE = {
    "awake":    "#4CAF50",
    "drowsy":   "#FF9800",
    "sleeping": "#F44336",
    "absent":   "#9E9E9E",
    "bg":       "#0F1117",
    "surface":  "#1A1D2E",
    "accent":   "#4FC3F7",
    "text":     "#E0E0E0",
}


def _apply_dark_style(fig: Figure, axes):
    """Apply dark futuristic theme to figure."""
    fig.patch.set_facecolor(PALETTE["bg"])
    if not hasattr(axes, "__iter__"):
        axes = [axes]
    for ax in axes:
        ax.set_facecolor(PALETTE["surface"])
        ax.tick_params(colors=PALETTE["text"], labelsize=8)
        ax.xaxis.label.set_color(PALETTE["text"])
        ax.yaxis.label.set_color(PALETTE["text"])
        ax.title.set_color(PALETTE["accent"])
        for spine in ax.spines.values():
            spine.set_edgecolor("#333344")


# ── Chart builders ─────────────────────────────────────────────────────────────

def weekly_bar_chart(width: int = 640, height: int = 320) -> bytes:
    """Return PNG bytes of weekly sleep/drowsy events bar chart."""
    data = db.get_weekly_chart_data()

    days        = [r["day"] for r in data]
    sleep_mins  = [round((r["sleep_sec"] or 0) / 60, 1) for r in data]
    drowsy_cnts = [r["drowsy_cnt"] or 0 for r in data]

    # Fill missing days in the last 7 days
    today = datetime.now().date()
    all_days = [(today - timedelta(days=6 - i)).isoformat() for i in range(7)]
    sm_map  = {d: s for d, s in zip(days, sleep_mins)}
    dc_map  = {d: c for d, c in zip(days, drowsy_cnts)}
    sleep_mins  = [sm_map.get(d, 0) for d in all_days]
    drowsy_cnts = [dc_map.get(d, 0) for d in all_days]
    labels = [d[5:] for d in all_days]  # MM-DD

    dpi = 96
    fig, ax = plt.subplots(figsize=(width / dpi, height / dpi), dpi=dpi)
    _apply_dark_style(fig, ax)

    x  = range(len(labels))
    b1 = ax.bar([i - 0.2 for i in x], sleep_mins,  0.38,
                label="Sleep (min)", color=PALETTE["sleeping"], alpha=0.85)
    b2 = ax.bar([i + 0.2 for i in x], drowsy_cnts, 0.38,
                label="Drowsy events", color=PALETTE["drowsy"],  alpha=0.85)

    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_title("Last 7 Days — Sleep & Drowsiness", fontsize=10, pad=8)
    ax.set_ylabel("Value", fontsize=8)
    ax.legend(handles=[b1, b2], facecolor=PALETTE["surface"],
              labelcolor=PALETTE["text"], fontsize=8)
    ax.grid(axis="y", color="#2a2a40", linewidth=0.5)

    fig.tight_layout(pad=1.2)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=fig.get_facecolor())
    plt.close(fig)
    return buf.getvalue()


def daily_pie_chart(width: int = 320, height: int = 320) -> bytes:
    """Return PNG bytes of today's event-type pie chart."""
    summary = db.get_daily_summary()

    labels = []
    sizes  = []
    colors = []
    for etype, clr in [("sleeping", PALETTE["sleeping"]),
                        ("drowsy",   PALETTE["drowsy"]),
                        ("absent",   PALETTE["absent"])]:
        cnt = summary.get(etype, {}).get("cnt", 0)
        if cnt > 0:
            labels.append(etype.capitalize())
            sizes.append(cnt)
            colors.append(clr)

    dpi = 96
    fig, ax = plt.subplots(figsize=(width / dpi, height / dpi), dpi=dpi)
    _apply_dark_style(fig, ax)

    if sizes:
        ax.pie(sizes, labels=labels, colors=colors,
               autopct="%1.0f%%", startangle=140,
               textprops={"color": PALETTE["text"], "fontsize": 9},
               wedgeprops={"edgecolor": PALETTE["bg"], "linewidth": 1.5})
        ax.set_title("Today's Events", fontsize=10, pad=6)
    else:
        ax.text(0.5, 0.5, "No events today 🎉",
                ha="center", va="center",
                color=PALETTE["accent"], fontsize=11,
                transform=ax.transAxes)
        ax.set_title("Today's Events", fontsize=10)
        ax.axis("off")

    fig.tight_layout(pad=0.8)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=fig.get_facecolor())
    plt.close(fig)
    return buf.getvalue()


def ear_history_chart(ear_values: List[float], threshold: float = 0.25,
                      width: int = 640, height: int = 200) -> bytes:
    """Return PNG bytes of live EAR history line chart."""
    dpi = 96
    fig, ax = plt.subplots(figsize=(width / dpi, height / dpi), dpi=dpi)
    _apply_dark_style(fig, ax)

    x = list(range(len(ear_values)))
    ax.plot(x, ear_values, color=PALETTE["accent"], linewidth=1.2, alpha=0.9)
    ax.axhline(threshold, color=PALETTE["sleeping"], linewidth=1.0,
               linestyle="--", alpha=0.7, label=f"Threshold ({threshold})")
    ax.fill_between(x, ear_values, threshold,
                    where=[e < threshold for e in ear_values],
                    color=PALETTE["sleeping"], alpha=0.20)
    ax.set_ylim(0, 0.5)
    ax.set_title("EAR History", fontsize=9, pad=4)
    ax.set_ylabel("EAR", fontsize=8)
    ax.set_xlabel("Frames", fontsize=8)
    ax.legend(facecolor=PALETTE["surface"], labelcolor=PALETTE["text"], fontsize=8)
    ax.grid(color="#2a2a40", linewidth=0.4)

    fig.tight_layout(pad=0.8)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=fig.get_facecolor())
    plt.close(fig)
    return buf.getvalue()


# ── Export helpers ────────────────────────────────────────────────────────────

def export_csv(days: int = 7) -> str:
    """Write a CSV report; return the file path."""
    os.makedirs(REPORTS_DIR, exist_ok=True)
    events   = db.get_events(days=days)
    filename = os.path.join(
        REPORTS_DIR,
        f"sleep_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    )
    with open(filename, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["ID", "Type", "Started At", "Ended At",
                         "Duration (s)", "EAR", "Head Angle", "Alarm"])
        for e in events:
            writer.writerow([
                e["id"], e["event_type"], e["started_at"], e["ended_at"] or "",
                round(e["duration_sec"] or 0, 2), round(e["ear_value"] or 0, 4),
                round(e["head_angle"] or 0, 2), "Yes" if e["alarm_triggered"] else "No"
            ])
    return filename


def export_pdf(days: int = 7) -> str:
    """Generate a PDF report; return the file path."""
    os.makedirs(REPORTS_DIR, exist_ok=True)
    try:
        from fpdf import FPDF
    except ImportError:
        raise ImportError("fpdf2 not installed. Run: pip install fpdf2")

    summary  = db.get_daily_summary()
    events   = db.get_events(days=days)
    sessions = db.get_recent_sessions(7)

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    # ── Header ────────────────────────────────────────────────────────────────
    pdf.set_fill_color(15, 17, 23)
    pdf.set_text_color(79, 195, 247)
    pdf.set_font("Helvetica", "B", 18)
    pdf.cell(0, 14, "AI Smart Sleep Alarm — Report", ln=True, align="C")
    pdf.set_text_color(180, 180, 180)
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(0, 8, f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}   |   Period: last {days} day(s)",
             ln=True, align="C")
    pdf.ln(4)

    # ── Daily summary ─────────────────────────────────────────────────────────
    pdf.set_text_color(60, 60, 60)
    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(0, 10, "Today's Summary", ln=True)
    pdf.set_font("Helvetica", "", 10)

    for etype in ("sleeping", "drowsy", "absent"):
        info = summary.get(etype, {})
        cnt  = info.get("cnt", 0)
        dur  = round((info.get("total_dur") or 0) / 60, 1)
        pdf.cell(0, 8, f"  {etype.capitalize():12s}  events: {cnt:3d}   total duration: {dur} min", ln=True)

    pdf.ln(3)

    # ── Events table ─────────────────────────────────────────────────────────
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 10, f"Events (last {days} day(s))", ln=True)
    pdf.set_font("Helvetica", "B", 9)
    col_w = [12, 22, 38, 38, 22, 18]
    headers = ["ID", "Type", "Started", "Ended", "Dur(s)", "Alarm"]
    for c, hw in zip(headers, col_w):
        pdf.cell(hw, 7, c, border=1, align="C")
    pdf.ln()

    pdf.set_font("Helvetica", "", 8)
    for e in events[:60]:
        row = [
            str(e["id"]),
            e["event_type"],
            (e["started_at"] or "")[:16],
            (e["ended_at"]   or "")[:16],
            str(round(e["duration_sec"] or 0, 1)),
            "Y" if e["alarm_triggered"] else "N",
        ]
        for val, hw in zip(row, col_w):
            pdf.cell(hw, 6, str(val), border=1, align="C")
        pdf.ln()

    filename = os.path.join(
        REPORTS_DIR,
        f"sleep_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
    )
    pdf.output(filename)
    return filename


def compute_quality_score() -> float:
    """
    Score 0–100 for today.
    Penalty: 15 per sleep event, 5 per drowsy event, 2 per absent.
    """
    s   = db.get_daily_summary()
    pen = (s.get("sleeping", {}).get("cnt", 0) * 15 +
           s.get("drowsy",   {}).get("cnt", 0) *  5 +
           s.get("absent",   {}).get("cnt", 0) *  2)
    return max(0.0, round(100.0 - pen, 1))


def ai_suggestions(quality: float) -> List[str]:
    """Return simple rule-based improvement suggestions."""
    tips = []
    if quality < 50:
        tips += [
            "🚨 Multiple sleep events detected — consider a short nap or coffee break.",
            "💡 Ensure your workspace is well-lit to reduce drowsiness.",
            "🌬️ Open a window or step outside for fresh air.",
        ]
    elif quality < 75:
        tips += [
            "⚠️ Occasional drowsiness noted — try the 20-20-20 eye-rest rule.",
            "🧘 Take a 5-minute break every hour to stay alert.",
        ]
    else:
        tips += [
            "✅ Great focus today! Keep up the healthy habits.",
            "💧 Stay hydrated — even mild dehydration causes fatigue.",
        ]
    tips.append("🛏️ Aim for 7–9 hours of sleep per night for optimal performance.")
    return tips
