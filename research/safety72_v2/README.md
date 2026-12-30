# Safety72 v2

If I stop reading after four search results, how often will I find the section I expected to see?

I tested how different search and ranking algorithms affect where a section appears. I compared **three searches and two ways of combining their results**. The original search put the expected section in the first four for 16 of 28 descriptions. Combining the lists got me to 18. Searching whole sections on their own got me to 21.

## How I prepared the data

I started with a frequency count. One description appeared 310 times in the [synthetic yard log](../../daily_yard_log.csv). If I counted every row, that one sentence would carry 310 times the weight of a sentence that appeared once.

- **1,000 records → 72 distinct descriptions.** I grouped the rows by the exact wording of `Reported_Incident` and kept the lowest numbered `Log_ID` in each group.
- **72 → 60 outside the pilot.** I'd already used 12 descriptions in a pilot. I report those separately.
- **60 → 28 I could score.** The [log generator](../../code/generate_yard_log.py) assigned an expected section to 28 of the 60. I kept the other 32 in the replay. With no expected section, I couldn't score them as hits or misses. Their target is `None` in the CSV and `null` in the saved rankings.

I used the same descriptions for all five approaches so I could check changes one case at a time. That's a **paired comparison**. I used the expected section only for scoring.

## What I changed in the search

| Search | How it worked |
|---|---|
| Original planner | I used the description and other reported details to build several queries, search passages and rank the sections. This was my baseline. |
| Summary | I used just the incident description as the search query and kept the same passage search and ranking steps. |
| Whole section | I used that same description to search each section as a single document. |

### How I scored and combined the three lists

I gave each section points based on where it placed in each list. First place earned 1 point, second earned 1/2, third earned 1/3 and so on. A section missing from a list earned zero from that list.

In one example, the expected section ranked **fifth** with the planner, **third** with the summary and **first** with the whole section. I added `1/5 + 1/3 + 1` for about **1.53 points**. Only one other section scored higher. The expected section moved from fifth in the original search to second in the combined results.

This way of adding points from ranked lists is a version of **reciprocal rank fusion**. I used `1 / rank` with no added constant and counted identical lists once. If scores tied, I used the planner's order, then the section identifier.

### What if I kept the original first result?

I tried the combination two ways. In `protected`, I kept the planner's first choice in place and sorted the rest by points. In `unrestricted`, I sorted every section by points.

I removed one rule and kept everything else the same. This kind of **what-if comparison** is called an **ablation**. Three of the 28 descriptions got a different first result. The expected section stayed in the same position in all 28. I can't credit that rule for the gain over the original search.

## How I measured the results

I used points to build the combined lists. To evaluate any of the five lists, I checked where the expected section landed.

1. **How often did I find the expected section within the first few results?** I divided the number of descriptions with a match by 28. This is **Hit Rate@K**, where K is how many results I read. My main comparison used four. I also checked one and 16 to see how sensitive the result was to where I stopped.
2. **How close to the top was it?** I gave the expected section a score of 1 divided by its final position, or zero if it was missing from the first 16. I averaged those scores across all 28 descriptions. That's **mean reciprocal rank at 16 (MRR@16)**. In the example above, moving from fifth to second raised that description's score from 0.20 to 0.50.

| Approach | First result | First four | Hit Rate@4 | First 16 | MRR@16 |
|---|---:|---:|---:|---:|---:|
| Original planner | 10/28 | 16/28 | 57.1% | 27/28 | 0.4970 |
| Summary | 10/28 | 19/28 | 67.9% | 27/28 | 0.5133 |
| Whole section | 11/28 | 21/28 | 75.0% | 26/28 | 0.5586 |
| Combined, keeping the planner's first result | 10/28 | 18/28 | 64.3% | 27/28 | 0.5293 |
| Combined, sorting every result by points | 10/28 | 18/28 | 64.3% | 27/28 | 0.5293 |

## What the percentages left out

I went back to the individual descriptions. Compared with the planner, the protected combination moved two expected sections from fifth into the first four, one to second and one to third. None dropped out. That gave me **2 more matches out of 28**, a gain of **7.1 percentage points** calculated from the counts.

Eight expected sections moved up, two moved down and 18 stayed put. The two setbacks were fifth to sixth and eighth to eleventh. I would have missed both if I'd only checked the first four. For this comparison I recorded a miss in the first 16 as position 17.

Whole-section search found the most expected sections in the first four. When I read through 16, it found one fewer than the planner. I'd want to know how many results someone actually reads before changing the investigator.

These are synthetic examples I'd already worked with. The 28 descriptions share 16 expected sections. This tells me where the expected section appeared. I still have to read it and ask whether it applies. I have no independent human ratings or evidence that the investigations got better in the field.

## Try it from the repository root

Use Python 3.11 or 3.14. These scripts use the standard library and run locally without a model, account or installation step.

```sh
python -I -B -S research/safety72_v2/reproduce.py
python -I -B -S research/safety72_v2/controls.py
python -I -B -S research/safety72_v2/reproduce.py daily_yard_log.csv
```

The first command checks the files and recalculates the two combined rankings from the three saved lists. It verifies the totals against the original results. Look for **16/28**, **18/28** and **21/28** under `Top 4` in `additional`. The separate `pilot_overlap` group has six descriptions with an expected section.

The second command tests the calculations and the rules for reading reports. The last command also checks the public log and repeats the selection of 72 descriptions. It reports the totals and scores without printing individual records.

## What you can check

- [rankings.json](rankings.json) contains the three saved lists and both combined orders. The section identifiers are SHA-256 digests of the section strings encoded as JSON. Anyone with the public [regulations](../../json/regulations.json) and [statutes](../../json/statutes.json) can match them. The file omits narratives and log IDs. You can check the log selection and ranking totals separately. There's no key to join a ranked row to a specific log entry.
- [aggregates.json](aggregates.json) keeps these search results separate from earlier development counts. I started with the original investigator (A), added an evidence check (B), expanded the passages (C), checked claims and measurements (D), then tried three advisory roles (E). For F I used saved answers to estimate the effect of skipping some final requests. Its timings come from that replay.
- [verify_claims.py](verify_claims.py), [mechanics.py](mechanics.py) and [roles.py](roles.py) show how I check quotes, compare measurements and limit follow-up questions. I revised these checks after the study. For example, quoting `secured guard` from `unsecured guard` now fails the check. The rules can still miss context or flag a correct sentence. I left the historical counts as recorded.
- [manifest.json](manifest.json) lists the file hashes after converting line endings to LF. I use it to catch accidental edits. The Git revision identifies the version.

I used AI assistance to develop and check the code. The replay doesn't rebuild the search index or recreate earlier model responses. The separate [decision replay](../../docs/DECISION_REPLAY.md) shows how the investigator handled all 1,000 rows.

## Source and license

The log and section lists come from [this repository](../../README.md) at revision `6f19b649625a8eb00692b5499264e1c22f133284`. The regulatory snapshots are historical. The code and documentation follow the repository's [MIT license](../../LICENSE). Keep the copyright and permission notice with copies. This folder includes no model weights, private answers or third-party regulatory text files.
