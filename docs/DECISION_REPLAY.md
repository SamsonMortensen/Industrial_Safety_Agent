# How much did the walkthrough decide?

If I handed this program 1,000 yard reports, how many would still need a second look? I ran the public synthetic log through the same investigator used in the terminal, with the optional model off.

After the [quick start](../README.md), run the following from the repository root.

```text
python -B code/decision_replay.py --check
```

Use the Python interpreter from the environment you set up. The command checks the published log, repeats the decisions and compares the table below. It makes no model requests and saves no labels.

## Current walkthrough

| Reference | Flagged | Cleared | For review | Total |
| --- | ---: | ---: | ---: | ---: |
| Marked violation | 53 | 0 | 91 | 144 |
| Other record | 0 | 22 | 834 | 856 |
| All records | 53 | 22 | 925 | 1000 |

The rules made 75 decisions on 1,000 records. That leaves 925 for review.
The expected section matched on 53 of 53 correctly flagged records.
The log contains 72 distinct descriptions, including 34 among the marked violations.

**Decision coverage was 7.5%.** The rules flagged 36.8% of the marked violations. They sent the remaining 91 to review. No marked violation was cleared and no other record was flagged. Counting reviews as correct negatives would hide most of the work a reviewer still has to do.

## Why three records changed

The same sentence appears in LOG-1132, LOG-1150 and LOG-1162.

> Employee worked exposed live parts with no protective equipment in use

On [the earlier revision](https://github.com/SamsonMortensen/Industrial_Safety_Agent/tree/29e4cd31517e469ff3b8f69bc76aacc02984b467), two records pointed to 1910.333 and one went to review. The location affected the result. The report never said anyone crossed a restricted boundary.

The current rule checks for both the reported work and the missing protection. All three now point to the section the fixture expects, [1910.335, safeguards for personnel protection](https://www.osha.gov/laws-regs/regulations/standardnumber/1910/1910.335). The separate [electrical work practices section](https://www.osha.gov/laws-regs/regulations/standardnumber/1910/1910.333) was also in the search results. Finding both sections was only the first step.

| Same log and settings | Flagged out of 144 | Clearances | Reviews | Section matches on correct flags |
| --- | ---: | ---: | ---: | ---: |
| Earlier revision | 52 | 22 | 926 | 50 of 52 |
| Current walkthrough | 53 | 22 | 925 | 53 of 53 |

The [electrical tests](../tests/test_electrical_evidence.py) also change the location, remove facts and add conflicting evidence. A section match measures agreement with a synthetic label. A real incident still needs a qualified review of the facts and applicable rules.

## What the numbers cover

- Each row enters as a changed observation. The [replay](../code/decision_replay.py) gives the investigator observed fields only. The label, hazard category and expected section stay out of the decision.
- The local search finds reading material. The rules make the decisions in this run. The [optional model tests](../tests/test_reasoner_contract.py) use mocked replies to check format, available evidence and citation membership. They cannot tell us how well a model reasons.
- [Camera review](OFFLINE_VISION.md) uses a separate synthetic example. A review request retains the frame reference without assigning a violation.
- The [historical experiments](RESULTS.md) used different settings. Repeated descriptions in this development log limit what we can infer about other workplaces. No independent evaluation, training or model promotion was involved.
