"""Regenerate the paper's vector figure from analysis.py output (ReportLab)."""
import csv
import json
from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.pdfgen import canvas


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "output"
ink, slate, teal, rust, grid = "#13253B", "#47607C", "#007264", "#A63D26", "#D6DFE5"


def figure():
    summary = json.loads((DATA / "summary.json").read_bytes())
    chat = {**summary["chat"], "pooled": summary["k8_audit"]["pooled"]}
    with (DATA / "frontier.csv").open(encoding="utf-8") as f:
        values = [(int(r["patches"]), float(r["modeled_tps"])) for r in csv.DictReader(f)
                  if r["scenario"] == "median" and int(r["patches"]) <= 120]
    c = canvas.Canvas(str(ROOT / "paper" / "comparison.pdf"), pagesize=(536, 181), invariant=1)
    c.setTitle("Chat delivery and the conditional copy frontier")

    def text(x, y, value, size=10, color=ink, bold=False, align="left"):
        c.setFillColor(HexColor(color))
        c.setFont("Helvetica-Bold" if bold else "Helvetica", size)
        {"left": c.drawString, "right": c.drawRightString, "mid": c.drawCentredString}[
            align](x, y, str(value))

    def line(x1, y1, x2, y2, color=grid, width=0.6, dash=()):
        c.setDash(dash)
        c.setStrokeColor(HexColor(color))
        c.setLineWidth(width)
        c.line(x1, y1, x2, y2)

    text(1, 165, "A   Measured delivery", 12, bold=True)
    text(1, 149, "Forty chat prompts, experts per token shown", 10, slate)
    text(278, 165, "B   Modeled delivery", 12, bold=True)
    text(278, 149, "Forty fixed traces, one pointer per round", 10, slate)
    x = lambda t: 78 + t * 7.55
    for tick in (0, 5, 10, 15, 20):
        line(x(tick), 30, x(tick), 129)
        text(x(tick), 17, tick, 9, slate, align="mid")
    rows = [("w0", "14 serial"), ("policy", "14 adaptive"),
            ("policy-k10", "10 adaptive"), ("policy-k10-repeat", "10 repeat"),
            ("w0-k8", "8 serial"), ("policy-k8", "8 adaptive"),
            ("policy-k8-repeat", "8 repeat"), ("pooled", "8 pooled")]
    line(x(19.23), 30, x(19.23), 129, rust, 1.1, (3, 2))
    for i, (key, label) in enumerate(rows):
        value, y = chat[key]["tps"], 118 - i * 12.5
        color = ink if key == "pooled" else (teal if key.startswith("policy") else slate)
        text(72, y + 1, label, 10, color, key == "pooled", "right")
        c.setFillColor(HexColor(color))
        c.rect(x(0), y, x(value) - x(0), 10, stroke=0, fill=1)
        text(x(value) - 4, y + 1.6, f"{value:.2f}", 9, "#FFFFFF", True, "right")
    text(x(19.23), 132, "19.23", 9, rust, True, "mid")
    text(153, 2, "Delivered tokens/s", 10, ink, align="mid")

    x = lambda e: 307 + e * 1.79
    y = lambda t: 30 + (t - 17) * 28
    for tick in (17, 18, 19, 20):
        line(x(0), y(tick), x(120), y(tick))
        text(300, y(tick) - 3, tick, 9, slate, align="right")
    for tick in range(0, 121, 20):
        text(x(tick), 17, tick, 9, slate, align="mid")
    line(x(0), y(19.23), x(120), y(19.23), rust, 1.1, (3, 2))
    text(x(0), y(19.23) + 5, "19.23 tokens/s", 9, rust, True)
    cross = next((e, v) for e, v in values if v >= 19.23)
    line(x(cross[0]), 30, x(cross[0]), y(cross[1]), teal, 1, (2, 2))
    for (e0, v0), (e1, v1) in zip(values, values[1:]):
        line(x(e0), y(v0), x(e1), y(v0), teal, 1.7)
        line(x(e1), y(v0), x(e1), y(v1), teal, 1.7)
    c.setFillColor(HexColor(teal))
    c.circle(x(cross[0]), y(cross[1]), 2.7, stroke=0, fill=1)
    text(x(cross[0]) + 6, 68, f"{cross[0]} patches", 10, teal, True)
    text(414, 2, "Correct draft substitutions", 10, ink, align="mid")
    c.save()


if __name__ == "__main__":
    figure()
