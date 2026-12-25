"""One-page PDF report for a scan."""
import io
from xml.sax.saxutils import escape
import cv2
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

TINT = {"PASS": "#15803d", "FAIL": "#b91c1c", "REVIEW": "#a16207"}


def mark(img, findings, ppm):
    out = img.copy()
    for i, f in enumerate(findings, 1):
        x0, y0, x1, y1 = (int(v * ppm) for v in f["box"])
        if x1 <= x0: continue
        col = (40, 40, 220) if f["certain"] else (0, 170, 240)
        cv2.rectangle(out, (x0 - 8, y0 - 8), (x1 + 8, y1 + 8), col, 5)
        cv2.putText(out, str(i), (x0 - 8, max(y0 - 16, 34)), cv2.FONT_HERSHEY_SIMPLEX, 1.4, col, 4, cv2.LINE_AA)
    return out


def build(scan, card_name, image, ppm=20):
    buf, st = io.BytesIO(), getSampleStyleSheet()
    doc = SimpleDocTemplate(buf, pagesize=A4, margins=18 * mm, title=f"INSPECTRA report {scan['id']}")
    result = scan["final"] or "REVIEW"
    el = [Paragraph("INSPECTRA inspection report", st["Title"]),
          Paragraph(f'<font size="20" color="{TINT[result]}"><b>{result}</b></font>', st["Normal"]), Spacer(1, 7 * mm)]
    rows = [["Card", card_name], ["Serial number", scan["serial"] or "-"], ["Date", scan["time"].replace("T", " ")], ["Test", scan["info"].get("test", "visual")],
            ["Checks used", ", ".join(scan["info"].get("checks", []))]]
    if scan["simulated"]: rows.append(["Note", "SIMULATED - not a real card"])
    t = Table([[Paragraph(escape(str(c)), st["Normal"]) for c in r] for r in rows], colWidths=[38 * mm, 122 * mm])
    t.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, -1), .3, colors.lightgrey)])); el += [t, Spacer(1, 5 * mm)]
    if image is not None:
        if scan["info"].get("test") != "thermal": image = mark(image, scan["findings"], ppm)
        h, w = image.shape[:2]; s = min(160 * mm / w, 105 * mm / h)
        el += [Image(io.BytesIO(cv2.imencode(".jpg", image)[1].tobytes()), w * s, h * s), Spacer(1, 5 * mm)]
    body = [["No.", "Finding", "Found by", "Operator"]]
    for i, f in enumerate(scan["findings"]):
        d = scan["decisions"].get(i, {}).get("decision")
        body.append([str(i + 1), Paragraph(escape(f["text"]), st["Normal"]), ", ".join([f["source"], *f["support"]]), {"defect": "Defect", "ok": "Acceptable"}.get(d, "-")])
    if len(body) == 1: el.append(Paragraph("No faults found by the checks listed above.", st["Normal"]))
    else:
        t = Table(body, colWidths=[12 * mm, 88 * mm, 35 * mm, 25 * mm], repeatRows=1)
        t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e5e7eb")), ("LINEBELOW", (0, 0), (-1, -1), .3, colors.lightgrey), ("VALIGN", (0, 0), (-1, -1), "MIDDLE")])); el.append(t)
    doc.build(el)
    return buf.getvalue()
