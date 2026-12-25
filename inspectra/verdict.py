"""Combines the checks into one result: PASS, FAIL or REVIEW."""

FAMILIES = {"difference", "anomaly", "yolo"}


def _overlap(a, b, grow=.6):
    return a[0] - grow < b[2] and a[2] + grow > b[0] and a[1] - grow < b[3] and a[3] + grow > b[1]


def fuse(findings, cfg):
    """Design, copper and thermal findings stand alone. The other three must support each other.

    A lone difference or anomaly goes to the operator. A lone YOLO result is used only
    when it is confident, because the public training pictures are not of your card.
    """
    c = cfg["checks"]
    firm = [f for f in findings if f.source not in FAMILIES]
    soft = [f for f in findings if f.source in FAMILIES]
    order = {"difference": 0, "anomaly": 1, "yolo": 2}
    soft.sort(key=lambda f: (order[f.source], -f.score))
    kept = []
    for f in soft:
        parent = next((k for k in firm if k.certain and k.source == "design" and _overlap(k.box, f.box, 1.2)), None) \
            or next((k for k in kept if _overlap(k.box, f.box)), None)
        if parent is None:
            kept.append(f)
            continue
        if f.source != parent.source and f.source not in parent.support: parent.support.append(f.source)
        if f.source == "yolo" and parent.kind in ("difference", "anomaly"):
            parent.kind, parent.text = f.kind, f"{f.kind.replace('_', ' ').capitalize()} (named by YOLO, {f.score:.0%})"
    for f in kept:
        f.certain = bool(f.support)
    kept = [f for f in kept if f.source != "yolo" or f.score >= c["yolo_alone_conf"]]
    result = firm + kept
    verdict = "FAIL" if any(f.certain for f in result) else "REVIEW" if result else "PASS"
    return verdict, sorted(result, key=lambda f: (not f.certain, -f.score))
