# What Can Happen Between Eight Frames?

Say a box falls off a pallet. I look at eight frames from an eight-second clip. I see the box on the pallet, then I see it on the floor. Did I get a single frame of it falling?

I gave the fall half a second and moved it through a synthetic clip, one frame at a time. I kept the same budget of eight frames. All I changed was where I took them.

## Try it

Open [explore.html](explore.html) in a browser from your local copy. GitHub shows the source. The page works offline. Move the start or change how long the event lasts. The dots are the eight frames I kept. The shaded area is the event.

| Half-second event | Endpoint frames inside | Center frames inside |
| --- | --- | --- |
| Frames 38 through 52 | None | 45 |
| Frames 27 through 41 | 34 | None |
| Frames 97 through 111 | 102 | 105 |
| Frames 48 through 62 | None | None |

Try the first two rows. Moving the same event by 11 frames switches which schedule gets a look at it.

## What I counted

I used a clock with 30 frames per second and numbered the frames 0 through 239. For **endpoints**, I kept the first and last frames and spaced six more evenly between them. For **centers**, I split that same span from 0 to 239 into eight equal parts and took each midpoint. I used the nearest available frame, choosing the earlier one on a tie.

- **Endpoints** `0, 34, 68, 102, 137, 171, 205, 239`
- **Centers** `15, 45, 75, 105, 134, 164, 194, 224`

An **empty** start means none of the eight frames fell inside the event. A 15-frame event starting at 225 ends on 239, so I can try every start from 0 through 225. Each counts once.

| Event length (frames) | Context on each side (frames) | Starts | Empty with endpoints | Empty with centers |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0 | 240 | 232 (96.7%) | 232 (96.7%) |
| 3 | 0 | 238 | 218 (91.6%) | 214 (89.9%) |
| 15 | 0 | 226 | 134 (59.3%) | 106 (46.9%) |
| 15 | 15 | 196 | 106 (54.1%) | 104 (53.1%) |
| 30 | 0 | 211 | 29 (13.7%) | 0 (0.0%) |
| 60 | 0 | 181 | 0 (0.0%) | 0 (0.0%) |

For the half-second event with all 226 starts, both schedules caught a frame in 48 cases. Only endpoints did in 44, only centers did in 72, and neither did in 62.

## How much do the edges matter?

The centers left **28 fewer starts empty**. Then I asked what happens if I need half a second of context before and after the fall. I kept the same eight samples and counted only starts 15 through 210. The gap shrank to **two starts**. Of the original 28, 26 came from the starts near the edges.

The first and last frames each catch just one possible half-second event in this setup. They can still be useful if I want to know what changed. Which frames I want depends on the question I'm asking.

## Check my numbers

Run this from the repository root with Python 3.11 or newer. No packages or downloads are needed.

```bash
python -I -B -S research/eight_frames/replay.py --check
```

This counts timing opportunities. A frame can show part of a fall without giving me enough information to recognize it. I used no footage, ran no detector and made no safety decision. The percentages describe possible start times on this clock. Real events may start at very different times.
