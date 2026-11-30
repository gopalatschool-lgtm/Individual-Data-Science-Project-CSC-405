"""Create report/final_report.pdf. Run: python src/build_report.py"""
import json
from pathlib import Path
from xml.sax.saxutils import escape

import matplotlib
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

import content as c

fonts = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
pdfmetrics.registerFont(TTFont("DV", str(fonts / "DejaVuSans.ttf")))
pdfmetrics.registerFont(TTFont("DVB", str(fonts / "DejaVuSans-Bold.ttf")))
pdfmetrics.registerFontFamily("DV", normal="DV", bold="DVB", italic="DV", boldItalic="DVB")
styles = getSampleStyleSheet()
for st in styles.byName.values():
    if hasattr(st, "fontName"):
        st.fontName = "DVB" if st.name.startswith(("Heading", "Title")) else "DV"
body = ParagraphStyle("b", parent=styles["BodyText"], fontSize=9.5, leading=13.5)
small = ParagraphStyle("s", parent=body, fontSize=7.5, leading=9.5)
WIDTH = 6.7 * inch


def para(text, style=body):
    return Paragraph(escape(str(text)).replace("\n", "<br/>"), style)


def fmt(v):
    if isinstance(v, float):
        return f"{v:,.0f}" if abs(v) >= 1000 else f"{v:,.4g}"
    return f"{v:,}" if isinstance(v, int) else str(v)


def table(frame):
    rows = [list(frame.columns)] + [[fmt(v) for v in r] for r in
                                    frame.astype(object).itertuples(index=False)]
    sizes = [min(max(len(str(r[i])) for r in rows), 40) + 3 for i in range(len(rows[0]))]
    t = Table([[para(v, small) for v in r] for r in rows], repeatRows=1,
              colWidths=[WIDTH * s / sum(sizes) for s in sizes])
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                           ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dde6f0")),
                           ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    return t


def short(text, n):
    text = (text or "(not recorded)").strip()
    return text if len(text) <= n else text[:n].rstrip() + "..."


def ai_section(ai, wanted, root):
    """Build the AI-assisted analysis section and print warnings about weak entries."""
    story = [PageBreak(), para("7. AI-assisted analysis and critical evaluation",
                               styles["Heading1"]),
             para("These interactions were run inside the Streamlit app through LangChain and "
                  "the Groq API. For each topic the report shows what Groq recommended, whether "
                  "the recommendation was accepted, modified or rejected, the evidence checked, "
                  "and the reasoning. The latest saved entry per topic is shown; the full log "
                  "is in report/ai_log.json. Claude (Anthropic) was also used, outside the app, "
                  "to help plan the project and to draft code and report text.")]
    missing = [t for t in wanted if t not in {e["topic"] for e in ai}]
    if missing:
        print("WARNING: no AI log entry for:", ", ".join(missing))
    counts = {k: sum(e["decision"] == k for e in ai) for k in ("Accepted", "Modified", "Rejected")}
    if ai and counts["Accepted"] == len(ai):
        print("WARNING: every AI recommendation was accepted. Re-check whether any should "
              "have been modified or rejected.")
    for e in ai:
        for p in c.ai_problems(e):
            print(f"WARNING [{e['topic']}]: {p}")
    if ai:
        overview = pd.DataFrame(
            [(e["topic"].replace("_", " "), e["decision"], short(e.get("action"), 110))
             for e in ai], columns=["Topic", "Decision", "Change made to the project"])
        story += [para(f"Summary of decisions: {len(ai)} interactions. Accepted: "
                       f"{counts['Accepted']}; modified: {counts['Modified']}; rejected: "
                       f"{counts['Rejected']}."), Spacer(1, 6), table(overview), Spacer(1, 8)]
    reflection = root / "report" / "ai_reflection.txt"
    if reflection.exists():
        story += [para("Overall reflection", styles["Heading2"]),
                  para(reflection.read_text(encoding="utf-8").strip())]
    for e in ai:
        text = e["response"]
        if len(text) > 2200:
            text = text[:2200] + " [excerpt; full response in report/ai_log.json]"
        story += [para(e["topic"].replace("_", " ").title(), styles["Heading2"]),
                  para(f"Model: {e['model']} · {e['time']}", small),
                  para("Prompt:\n" + e["prompt"][:900], small), Spacer(1, 5),
                  para("Groq response:\n" + text.replace("**", ""), small), Spacer(1, 5),
                  para("What Groq recommended (my summary): " + short(e.get("summary"), 700)),
                  para(f"Decision: {e['decision']}."),
                  para("Evidence checked: " + short(e.get("evidence"), 900)),
                  para("Reasoning: " + short(e["justification"], 1200)),
                  para("Change made to the project: " + short(e.get("action"), 700)),
                  Spacer(1, 8)]
    return story


def main():
    log_path = c.ROOT / "report" / "ai_log.json"
    log = json.loads(log_path.read_text(encoding="utf-8")) if log_path.exists() else []
    latest = {e["topic"]: e for e in log}
    story = [Spacer(1, 2 * inch), para(c.TITLE, styles["Title"]), Spacer(1, 20),
             para("Gopal Vulli\nCSC 405 Data Science, Fall 2026\nIndividual Project"),
             Spacer(1, 20), para(c.QUESTION), PageBreak()]
    ai, wanted, number = [], [], 0
    for title, blocks in c.build():
        story.append(para(title, styles["Heading1"]))
        for block in blocks:
            kind = block[0]
            if kind == "p":
                story.append(para(block[1]))
            elif kind == "h":
                story.append(para(block[1], styles["Heading2"]))
            elif kind == "table":
                story += [table(block[1]), Spacer(1, 8)]
            elif kind == "fig":
                number += 1
                w, h = ImageReader(block[1]).getSize()
                story.append(KeepTogether([
                    Image(block[1], width=WIDTH, height=WIDTH * h / w),
                    para(f"Figure {number}. {block[2]}", small),
                    para("Interpretation: " + block[3]), Spacer(1, 8)]))
            elif kind == "ai":
                wanted.append(block[1])
                if block[1] in latest:
                    ai.append(latest[block[1]])
    story += ai_section(ai, wanted, c.ROOT)
    story.append(para("8. References", styles["Heading1"]))
    for ref in [f"Fronkon Games. Steam Games Dataset. Kaggle. {c.URL}",
                "Kruskal, W. H., & Wallis, W. A. (1952). Use of ranks in one-criterion variance "
                "analysis. JASA, 47, 583-621.",
                "Spearman, C. (1904). The proof and measurement of association between two "
                "things. American Journal of Psychology, 15, 72-101.",
                "Bonett, D. G., & Wright, T. A. (2000). Sample size requirements for estimating "
                "Pearson, Kendall and Spearman correlations. Psychometrika, 65, 23-28.",
                "Cohen, J. (1988). Statistical power analysis for the behavioral sciences "
                "(2nd ed.). Lawrence Erlbaum.",
                "Breiman, L. (2001). Random forests. Machine Learning, 45, 5-32.",
                "Friedman, J. H. (2001). Greedy function approximation: A gradient boosting "
                "machine. Annals of Statistics, 29, 1189-1232.",
                "Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. JMLR, "
                "12, 2825-2830.",
                "Virtanen, P., et al. (2020). SciPy 1.0. Nature Methods, 17, 261-272."]:
        story.append(para(ref))
    out = c.ROOT / "report" / "final_report.pdf"
    out.parent.mkdir(exist_ok=True)
    SimpleDocTemplate(str(out), pagesize=letter, leftMargin=0.9 * inch,
                      rightMargin=0.9 * inch).build(story)
    print(f"Saved {out}")
    print("AI topics included:", ", ".join(e["topic"] for e in ai) or "none")


if __name__ == "__main__":
    main()