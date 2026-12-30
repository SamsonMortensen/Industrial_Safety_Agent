"""I compare measurements only after identifying what each number describes."""

import re
from decimal import Decimal

if __package__:
    from .verify_claims import has, quantities
else:
    from verify_claims import has, quantities


def operand(report, obs):
    for value, unit, lo, hi in quantities(report):
        # I read the words next to each number. A roof can be 25 feet high
        # while someone stands 4 feet from its edge. Only one is a distance to the edge.
        before = re.split(r"(?<!\d)[.;!?\n]|\.(?!\d)|\b(?:and|but)\b", report[:lo], flags=re.I)[-1]
        after = report[hi:]
        kind = "untyped"
        if unit == "in" and has(r"\b(?:guardrail|top rail|top edge)\b", before):
            if not has(r"width|thick|wide|gap|diameter|length|spacing", before + " " + after[:20]):
                kind = "rail height"
        if unit == "ft":
            if has(r"^\s+from (?:the )?(?:roof )?edge\b", after):
                kind = "edge distance"
            elif has(r"roof|elevation|above", before) or has(r"^\s+(?:above|high)\b", after):
                kind = "elevation"
            elif has(r"\b(?:line|catenary)\b", before):
                kind = "line proximity"
            elif has("overhang", before):
                kind = "overhang"
        if unit == "wire" and has(r"^\s+in one (?:rope )?lay\b", after):
            kind = "wire count per lay"
        if unit == "h" and has("consecutive hours", report[lo:hi]):
            kind = "consecutive duty"
        qualifier = "as written"
        if has(r"(?:within|up to|at most|less than|under)\s*$", before):
            qualifier = "upper bound"
        elif has(r"(?:at least|over|above|more than|greater than)\s*$", before):
            qualifier = "lower bound"
        elif has(
            r"(?:less|more|at most|at least|approximately|almost|about|around|roughly|nearly|not|never|maybe|estimated|uncertain)\b|[<>≈]",
            before,
        ):
            qualifier = "uncertain"
        if has(r"^\s+or (?:more|less|greater|higher|lower)\b", after):
            qualifier = "qualified range"
        yield dict(
            quantity=kind,
            value=value,
            unit=unit,
            origin="reported",
            offsets=[lo, hi],
            qualifier=qualifier,
        )
    if has(
        "train employee|hours.of.duty|duty record|covered service|on duty|switch employee", report
    ) and obs.get("Operator_Shift_Hours"):
        yield dict(
            quantity="shift length",
            value=str(obs["Operator_Shift_Hours"]),
            unit="h",
            origin="shift field",
            qualifier="as written",
        )


def criteria(text):
    # I keep the wording and its position so I can trace a number back to the source.
    for value, unit, lo, hi in quantities(text):
        before = text[max(0, lo - 135) : lo]
        after = text[hi : hi + 95]
        snippet = text[lo:hi]
        kind = op = None
        if unit == "h" and has(r"consecutive hours", snippet) and has(r"in excess of\s*$", before):
            kind, op = "consecutive duty", ">"
        elif (
            unit == "ft" and has(r"^\s+from the roof edge", after) and has(r"less than\s*$", before)
        ):
            kind, op = "edge distance", "<"
        elif (
            unit == "wire"
            and has(r"randomly distributed broken wires", snippet)
            and has(r"^ in one rope lay", after)
        ):
            kind, op = "wire count per lay", "count reference"
        elif unit == "in" and has(r"top edge height of top rails[^.]{0,100}\bare\s*$", before):
            kind, op = "rail height", "nominal height"
        if kind:
            tol = (
                re.match(r"\s*(?:\([^)]*\),?\s*)?plus or minus (\d+(?:\.\d+)?) inches", after, re.I)
                if unit == "in"
                else None
            )
            end = hi + tol.end() if tol else hi
            yield dict(
                quantity=kind,
                operator=op,
                value=value,
                unit=unit,
                offsets=[lo, end],
                source_text=text[lo:end],
                tolerance=tol.group(1) if tol else None,
            )


def reconcile(observation, threshold):
    if observation["quantity"] != threshold["quantity"] or observation["unit"] != threshold["unit"]:
        return "different quantity", None
    if observation["qualifier"] != "as written":
        return "qualified measurement", None
    left, right = Decimal(observation["value"]), Decimal(threshold["value"])
    relation = "equal" if left == right else "above" if left > right else "below"
    comparison = {">": left > right, "<": left < right}.get(threshold["operator"])
    return relation, comparison


def compare_case(case):
    obs = case["observed"]
    checks = []
    for item in operand(obs["Reported_Incident"], obs):
        rows = []
        for e in case["excerpts"]:
            for threshold in criteria(e["text"]):
                if threshold["unit"] != item["unit"]:
                    continue
                relation, value = reconcile(item, threshold)
                interval = None
                if threshold.get("tolerance") and relation in ("equal", "above", "below"):
                    v, t = Decimal(threshold["value"]), Decimal(threshold["tolerance"])
                    interval = dict(
                        low=str(v - t),
                        high=str(v + t),
                        within=v - t <= Decimal(item["value"]) <= v + t,
                    )
                rows.append(
                    dict(
                        section=e["section"],
                        rank=e["rank"],
                        threshold=threshold,
                        interval=interval,
                        relation=relation,
                        inequality_only=value,
                    )
                )
        checks.append(
            dict(measurement=item, candidates=rows, eligibility="scope and exceptions unresolved")
        )
    return checks
