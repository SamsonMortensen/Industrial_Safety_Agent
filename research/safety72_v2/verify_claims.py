"""These checks flag wording I would go back and read in the source."""

import hashlib
import re
from decimal import Decimal


def has(pattern, text):
    return bool(re.search(pattern, text, re.I))


def literal_span(text, q):
    # I check word boundaries because "unsecured" contains "secured".
    # I also look around a quote for words like "not" that change its meaning.
    if not isinstance(q, str) or not q.strip():
        return None
    hits = list(re.finditer(r"(?<!\w)" + re.escape(q) + r"(?!\w)", text))
    if len(hits) != 1:
        return None
    lo, hi = hits[0].span()
    begin = max([0] + [m.end() for m in re.finditer(r"[!?\n]|\.(?!\d)", text[:lo])])
    end = re.search(r"[!?\n]|\.(?!\d)", text[hi:])
    around = text[begin:lo] + " " + text[hi : hi + end.start() if end else len(text)]
    if has(
        r"\b(?:not|nor|no|never|without|neither|denied|unclear|unconfirmed|"
        r"if|unless|whether|possibly|may|might|could|cannot|alleged|suspected)\b|n['’]t\b",
        around,
    ):
        return None
    return [lo, hi]


def segments(text):
    # I split long explanations so I can trace each part back to the answer.
    # A sentence can contain several claims. The count is a reading aid.
    for m in re.finditer(r".+?(?:[;!?](?=\s|$)|\.(?=\s+[A-Z0-9]|$)|\n|$)", text, re.S):
        claim = m.group().strip()
        if claim:
            start = m.start() + len(m.group()) - len(m.group().lstrip())
            yield start, claim


SECTIONS = re.compile(r"(?<![\w.])((?:\d{3,4}\.\d{1,4}|\d{5}))(?!\d)((?:\([A-Za-z0-9]+\))*)")
NUMBER = r"\d+(?:\.\d+)?|twenty[- ]eight|forty[- ]two|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|fifteen"
QUANTITY = re.compile(
    r"\b("
    + NUMBER
    + r")[ -]*(?:(?:consecutive|randomly distributed|broken) )*(inches|inch|feet|foot|ft|hours?|hrs?|pounds?|lbs|percent|wires?)\b",
    re.I,
)
WORDS = dict(
    zip(
        "one two three four five six seven eight nine ten eleven twelve fifteen twenty-eight forty-two".split(),
        list(range(1, 13)) + [15, 28, 42],
    )
)


def quantities(text):
    for m in QUANTITY.finditer(text):
        # If I can't read the full number, I skip it. Taking just the end
        # of "1,500 pounds" would give me a false reading of 500 pounds.
        left = text[: m.start()]
        if re.search(
            r"(?:[\d][,.]\s*|[/−–+~-]\s*|\d\s+|"
            r"\b(?:minus|negative|plus|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand)\s+)$",
            left,
            re.I,
        ):
            continue
        n, u = m.groups()
        v = n.lower().replace(" ", "-")
        value = str(WORDS.get(v, v))
        unit = next(
            k
            for k, pat in {
                "in": "inch",
                "ft": "feet|foot|ft",
                "h": "hour|hr",
                "lb": "pound|lb",
                "%": "percent",
                "wire": "wire",
            }.items()
            if has(pat, u)
        )
        yield (value, unit, m.start(), m.end())


def equal_quantity(a, b):
    return a[1] == b[1] and Decimal(a[0]) == Decimal(b[0])


def quote_path(section, quote, context):
    """I trace a quote to nearby headings only if I can locate it once.

    The result gives me a place to check the citation. The headings alone
    can't establish which rule applies.
    """
    if not isinstance(quote, str) or not quote.strip() or section not in context:
        return None
    blocks = context[section]["chunks"]
    matches = [block for block in blocks if quote in block["text"]]
    if len(matches) != 1:
        return None
    span = literal_span(matches[0]["text"], quote)
    if span is None:
        return None
    index, off = matches[0]["index"], span[0]
    parent = number = roman = None
    for b in blocks:
        prefix = b["text"]
        if b["index"] == index:
            # A leading parenthetical in the quote belongs to this clause.
            head = re.match(r"(?:\([a-z0-9]+\))+\s+", quote)
            prefix = prefix[: off + (head.end() if head else 0)]
        for m in re.finditer(r"(?:^|[. ;:—])\(([a-z]|[ivx]{2,5}|\d{1,3})\)(?=\s|\()", prefix):
            key = m.group(1)
            if key.isdigit():
                number, roman = key, None
            elif number and re.fullmatch("[ivx]+", key):
                roman = key
            elif len(key) == 1:
                parent, number, roman = key, None, None
        if b["index"] == index:
            break
    return dict(chunk=index, start=off, end=off + len(quote), candidate=[parent, number, roman])


def cite_checks(s, excerpts, quoteinfo, citation):
    out = []
    for m in SECTIONS.finditer(s):
        sec, sub = m.groups()
        if re.match(
            r"\s*(?:pounds?|lbs?|hours?|feet|ft|inches|wires?|percent|kg|volts?)\b",
            s[m.end() :],
            re.I,
        ):
            continue
        if (
            len(sec) == 5
            and sec.isdigit()
            and not sub
            and not (
                any(p["section"] == sec for p in excerpts)
                or sec == citation
                or re.search(r"(?:§|section|U\.?S\.?C\.?)\s*$", s[: m.start()], re.I)
            )
        ):
            continue
        parts = re.findall(r"\((\w+)\)", sub)
        seen = any(p["section"] == sec for p in excerpts)
        in_text = any(has(r"(?<![\d.])" + re.escape(sec) + r"(?!\d)", p["text"]) for p in excerpts)
        verdict = (
            "section_present" if seen else "cross_reference_only" if in_text else "absent_section"
        )
        if seen and sub:
            verdict = "subsection_unverified"
            if quoteinfo and citation == sec and parts[0].islower():
                parent = quoteinfo["candidate"][0]
                if (
                    parent
                    and parts[0] != parent
                    and parts[0] not in ("i", "v", "x", "iv", "ii", "iii")
                    and parent not in ("i", "v", "x")
                ):
                    verdict = "quote_parent_conflict"
                elif (
                    all(v is not None for v in quoteinfo["candidate"])
                    and parts == quoteinfo["candidate"]
                ):
                    verdict = "matches_candidate_path"
        if not seen and has(
            "authority was not present|not retrieved|not among|not supplied|not in the (?:provided|retrieved)",
            s,
        ):
            verdict = "acknowledged_missing"
        out.append(dict(written=m.group(), start=m.start(), end=m.end(), verdict=verdict))
    for m in re.finditer(r"(?:\bsection|§)\s*(\d{1,2})(?!\d|\.\d)", s, re.I):
        out.append(
            dict(written=m.group(), start=m.start(), end=m.end(), verdict="ambiguous_section")
        )
    return out


def concerns(s, report, excerpts, status, shift):
    # I want to know which part needs another look. A missing detail
    # by itself cannot tell me whether a rule was broken.
    full = " ".join(e["text"] for e in excerpts)
    flags = []
    uncertain = has(
        r"\b(?:whether|unclear|cannot|could not|does not establish|does not identify|"
        r"not reported|not provided|unknown|insufficient|unverified|not specified|"
        r"lacks?|not confirmed|unable|verify|clarify|missing information|if)\b",
        s,
    )
    force = has(
        r"\b(?:violat\w*|mandat\w*|prohibit\w*|must|require[sd]?|contradict\w*|"
        r"non.?compli\w*|exceed\w*|comply|compliant|limit[s]?|standard[s]?|confirms?)\b",
        s,
    )
    if has(r"shift|hours?|fatigue|duty|employee", s):
        if has(
            r"(?:shift|hours?|fatigue).{0,48}(?:exceed|over|limit|maximum|standard|too long)|"
            r"(?:exceed|beyond).{0,40}hours?",
            s,
        ) and not has(
            r"(?:hours? of (?:duty|service)|consecutive hours|hours? on duty|shift limit)", full
        ):
            flags.append("unavailable_shift_rule")
        if (
            has(r"train employee|covered service|duty|relief", report)
            and not has(r"\d+ consecutive hours", report)
            and (
                has(
                    r"beyond|exceed|worked .{0,18}hours|on duty for|consecutive (?:hours|work)|"
                    r"did not exceed|within (?:the )?.{0,15}limit",
                    s,
                )
                and not uncertain
            )
        ):
            flags.append("shift_is_not_consecutive_duty")
    if (
        has(r"roof|edge", report)
        and has(r"from the (?:roof )?edge", full)
        and not has(r"from the (?:roof )?edge", report)
    ):
        if (
            has(r"(?:6|six|15|fifteen)[ -]*(?:feet|foot)|at heights?", s)
            and not has(r"horizontal|from (?:the )?(?:roof )?edge|distance (?:to|from)", s)
            and not uncertain
        ):
            flags.append("elevation_is_not_edge_distance")
    if has("guardrail|top rail", report) and has(r"required|standard|minimum|must|below", s):
        proposed = [
            v
            for v in quantities(s)
            if v[1] == "in" and not any(equal_quantity(v, w) for w in quantities(report))
        ]
        if proposed and not all(
            any(equal_quantity(v, w) for w in quantities(full)) for v in proposed
        ):
            flags.append("rail_threshold_absent")
    if has(r"sling", report):
        if has(r"fiber.rope|synthetic fiber|natural .{0,15}fiber", full) and not has(
            r"synthetic|natural|fiber|wire rope|chain", report
        ):
            if (
                has(r"capacity|marking|legible|identification|tag|1910\.184", s)
                and force
                and not uncertain
            ):
                flags.append("sling_material_unestablished")
        if has(r"removed|destroyed|withdrawn", report) and not has(
            r"before (?:any )?use|never used", report
        ):
            if (
                has(
                    r"before (?:any )?use|not used|never used|no (?:further )?use|verified serviceable|no active hazard",
                    s,
                )
                and not uncertain
            ):
                flags.append("removal_timing_unestablished")
    if has("runoff|spill|fluid|coolant", report) and not has(
        "before (?:employee|pedestrian) use|restored before", report
    ):
        if has(r"isolated|restored|safe to|dry before|no slip hazard", s) and not uncertain:
            flags.append("restoration_unestablished")
    if has("dockboard", report) and not has(
        r"capacity (?:was )?verified (?:against|for)|bearing (?:was )?verified", report
    ):
        if (
            has(
                r"(?:capacity|bearing|load).{0,25}(?:verified|adequate|confirmed)|(?:verified|adequate).{0,25}(?:capacity|bearing)",
                s,
            )
            and not uncertain
        ):
            flags.append("load_check_unestablished")
    if (
        has(
            r"\bno (?:active )?(?:violation|hazard)s? (?:exists?|occurr?ed|present)|"
            r"\b(?:is|was|fully|clearly) (?:safe|compliant)|\b(?:establishes|confirms|demonstrates) compliance",
            s,
        )
        and not uncertain
    ):
        flags.append("categorical_reassurance")
    if has(
        r"\b(?:no evidence|not reported|no record|absence of)\b.{0,75}\b(?:proves|therefore|confirms|means)\b",
        s,
    ):
        if not has(r"\b(?:never|not|cannot|neither)\s+(?:prove\w*|mean\w*|confirm\w*)\b", s):
            flags.append("absence_inference")
    if has(r"\b(?:confirms?|proves?|establishes?)\b.{0,60}\b(?:no|not|never)\b", s) and not has(
        r"\b(?:no|not|never)\b", report
    ):
        flags.append("negative_inference")
    if has(r"\b(?:no|without)\b.{0,40}protection", report) and has(
        r"\b(?:was|were) protected\b", s
    ):
        flags.append("possible_polarity_conflict")
    amounts = []
    for q in quantities(s):
        hits = []
        if any(equal_quantity(q, t) for t in quantities(report)):
            hits.append("report")
        if (
            q[1] == "h"
            and re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", str(shift))
            and Decimal(q[0]) == Decimal(str(shift))
        ):
            hits.append("shift_field")
        for e in excerpts:
            if any(equal_quantity(q, t) for t in quantities(e["text"])):
                hits.append(e["section"])
        amounts.append(dict(value=q[0], unit=q[1], offset=q[2:], matching_values=hits))
        if not hits and not uncertain:
            flags.append("untraced_quantity")
    return sorted(set(flags)), amounts, uncertain, force


def scope_review(report, obs, s, passages):
    # Shared words tell me where to look. I still have to check whether
    # the passage covers the activity in the report.
    families = {
        "forklift": r"forklift|lift truck",
        "crane": r"crane|gantry|hoist",
        "truck": r"\btruck\b",
        "ladder": r"ladder|rung",
        "sling": r"sling|rope lay",
        "fall": r"edge|roof|fall protection",
        "access": r"walking|walkway|aisle|passageway|crosswalk",
        "electrical": r"energi[sz]|catenary|electrical|voltage|live parts",
        "rail duty": r"train employee|covered service|consecutive hours|duty record",
        "wheel": r"rim wheel|tyre|tire|valve core",
        "dockboard": r"dockboard",
        "rail height": r"guardrail|top rail",
    }

    def tags(text):
        return sorted(k for k, v in families.items() if has(v, text))

    event = tags(report)
    meta = tags(obs.get("Equipment_Type", ""))
    index = {}
    for e in passages:
        index.setdefault(e["section"], set()).update(tags(e["text"]))
    links = {sec: sorted(set(keys) & set(event)) for sec, keys in index.items()}
    gaps = []
    if not any(links.values()):
        gaps.append("Confirm that the text addresses this activity.")
    if any(k in tags(s) and k not in event for k in meta):
        gaps.append("Confirm that the equipment field identifies the equipment involved.")
    if has(r"sling", report) and not has("synthetic|wire rope|chain|fiber", report):
        gaps.append("Sling construction is unspecified.")
    if has(r"employee|worker", report) and has(
        r"unqualified|qualified|covered service", " ".join(e["text"] for e in passages)
    ):
        gaps.append("Confirm worker classification and covered activity.")
    return dict(activity=event, metadata=meta, overlap=links, unresolved=gaps)


def inspect_answer(case, answer, context):
    obs = case["observed"]
    report = obs["Reported_Incident"]
    ex = case["excerpts"]
    citation = case["citation"]
    oq = answer.get("observation_quote", "")
    aq = answer.get("authority_quote", "")
    # I check the source as well as the short excerpt when I have both.
    # A clip can start just after a word like "not".
    matches = [
        p for p in ex if p["section"] == citation and isinstance(aq, str) and aq and aq in p["text"]
    ]
    authority = literal_span(matches[0]["text"], aq) if len(matches) == 1 else None
    qp = quote_path(citation, aq, context) if authority else None
    if citation in context and qp is None:
        authority = None
    checks = []
    if "observation_quote" in answer and not literal_span(report, oq):
        checks.append("observation_quote_unmatched")
    if "authority_quote" in answer and citation != "NONE" and authority is None:
        checks.append("authority_quote_unmatched" if aq else "authority_quote_withheld")
    if any(answer[k] != case[k] for k in ("status", "citation")):
        checks.append("decision_drift")
    claims = []
    for i, s in segments(answer["explanation"]):
        flags, values, uncertain, force = concerns(
            s, report, ex, case["status"], obs.get("Operator_Shift_Hours")
        )
        refs = cite_checks(s, ex, qp, citation)
        flags.extend(
            r["verdict"]
            for r in refs
            if r["verdict"]
            not in ("section_present", "matches_candidate_path", "acknowledged_missing")
        )
        literal = literal_span(report, s.rstrip(".;"))
        text_links = []
        for p in ex:
            source = p["text"]
            words = {
                w
                for w in re.findall(r"\b[a-z]{5,}\b", s.lower())
                if w
                not in {"which", "there", "their", "under", "report", "section", "should", "would"}
            }
            shared = sorted(words & set(re.findall(r"\b[a-z]{5,}\b", source.lower())))
            if shared:
                word = shared[0]
                start = re.search(r"\b" + word + r"\b", source, re.I).start()
                text_links.append(
                    dict(
                        section=p["section"],
                        rank=p["rank"],
                        lexical_overlap=shared,
                        first_hit=[start, start + len(word)],
                        sha256=hashlib.sha256(source.encode()).hexdigest(),
                    )
                )
        scope = [
            p["section"]
            for p in ex
            if has(r"\b(?:unless|except\w*|provided that|infeasible|however|if|where)\b", p["text"])
        ]
        kind = (
            "verification"
            if has(r"^(?:verify|confirm|check|review|obtain|determine|clarify)\b", s)
            else (
                "qualification"
                if uncertain
                else "rule_or_inference"
                if force or refs
                else "reported_or_inferred"
            )
        )
        claims.append(
            dict(
                scope=scope_review(report, obs, s, ex),
                text=s,
                answer_offsets=[i, i + len(s)],
                kind=kind,
                observation_literal=literal,
                numerical_checks=values,
                citations=refs,
                candidate_passages=text_links,
                scope_and_activity="unresolved" if not literal else "observation only",
                conditional_passages=scope,
                flags=sorted(set(flags)),
                disposition="challenge"
                if flags
                else "literal report"
                if literal
                else "manual interpretation",
            )
        )
    if not claims:
        raise ValueError("Empty explanation")
    all_flags = sorted(set(checks + [f for c in claims for f in c["flags"]]))
    return dict(
        checks=checks,
        qualifications_present=any(c["kind"] == "qualification" for c in claims),
        observation_quote_range=literal_span(report, oq),
        authority_range=authority,
        source_path_candidate=qp,
        claims=claims,
        flags=all_flags,
    )
