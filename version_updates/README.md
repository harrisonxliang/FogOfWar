# Version updates — release notes per arena version

One file per bot version we uploaded to the arena, newest first. Each note says
what changed relative to the previous live version, why (the measurement that
motivated it), how it works (knob, files), what was tried in that cycle and not
shipped, and how the version did in the arena.

| Note | Arena label | Built from | Live (EST) | Games | W-L-D | White / Black | Avg opp | Perf | Elo | One line |
|---|---|---|---|---|---|---|---|---|---|---|
| [v18.md](v18.md) | **v18** (= internal v19; uploaded Dec 9 ~13:40 EST, ZIP SHA `e9f369cb...`) | main `80b0d27` | - | - | - | - | - | - | - | v18 code + the capmark belief model restored in the ZIP (v15-v18 shipped the Nov 23 planes model: no tracker prior, no belief-guided world selection); handshake now asserts the backend |
| (folded into v18.md) | internal v18 (built Dec 8 21:45 EST, ZIP SHA `d7a0791e...`, never uploaded) | main `a9b82c8` | - | - | - | - | - | - | - | **shipped the planes model** (packaging bug, see v18.md) - v17 + score_cap 4096 (180+2 A/B 16-7-1 pooled) + Stockfish fast path sf_raw (180+2 A/B 16-7-1); breadth clip, round admission, clock profiles, conversion, two temperatures, exact recapture risk tested and left off |
| (CHANGELOG Dec 8 rows) | v17 (10 games Dec 8 15:27-16:29 EST, 4-6, Elo-model -1.3; **shipped the planes model**) | main `7672aba` | Dec 8 15:27 - 16:29 | 10 | 4-6-0 (40%) | 1-4 / 3-2 | 1478 | - | 1505 -> 1498 | v16 + keep_top 0.85 + 1...c5 + audit line + anti-repetition when winning + terminal_value 2500 (A/B 15-9); conversion / two temperatures / exact recapture risk tested and left off; score_cap 4096, round admission, time profiles in 180+2 A/B |
| [v16.md](v16.md) | v16 (our build; never fielded - arena v16 is a different bot, see below; **ships the planes model**) | main after `5ecd7b6` | - | - | - | - | - | - | - | parked worlds (true world kept on 99.7% of moves vs 94.3% on 12 arena games) + king-capture value cap (self-play 22-13) |
| [v15.md](v15.md) | v15 (**shipped the planes model**: the tracker prior it introduced never ran) | `9d75159` | Dec 7 16:42 - 21:03 | 26 | 10-14-2 (42%) | 7-6-0 / 3-8-2 | 1536 | 1457 | 1557 -> 1536 | likelihood-ordered tracker cap: true world kept on 96.3% of moves in v14's lost games vs 82.4%; Elo-model -2.6 games (1.0 SE), not a regression |
| [v14.md](v14.md) | **v14** (live again since Dec 7 21:03) | `3f17332` (code `e7781aa`) | Dec 7 02:16 - 16:42, then 21:03 - | 71 | 39-31-1 (56%) | 21-14-1 / 18-17-0 | 1587 | 1663 | 1459 -> 1557; after the revert 1536 -> 1525 (1-7-1 in 9) | belief-guided world selection above the score cap: the black fix |
| [v12.md](v12.md) | v12 (= internal v13) | `385e60c` | Dec 4 13:51 - 17:19 | 28 | 8-20-0 (29%) | 5-9 / 3-11 | 1715 | 1526 | 1503 -> 1512 | belief temperature 1, capture-risk penalty, one-move book |
| [v11.md](v11.md) | v11 (= internal v12) | `9ac041a` | Dec 4 04:33 - Dec 6 21:49 | 366 | 148-213-5 (41%) | 86-94-3 / 62-119-2 | 1608 | 1530 | 1472 -> 1568 peak -> 1476 | opening + plausibility priors, adaptive engine budget, queen exposure, threat shortlist |
| [v10.md](v10.md) | v10 | `c5ef591` | Dec 3 01:06 - Dec 4 03:17 | 166 | 69-95-2 (42%) | 36-46-1 / 33-49-1 | 1566 | 1513 | 1378 -> 1472 | Stockfish hybrid value, belief temperature 3, breadth control variate, king exposure, 6 s cap |
| [v9.md](v9.md) | v9 | `f63d43b` | Dec 2 19:24 - 23:27 | 14 | 2-12-0 (14%) | 1-6 / 1-6 | 1648 | 1203 | 1366 -> 1351 | endgame terms live, search pruning; reverted to v8 the same night |

Records are from the arena games API on Dec 7 22:20 EST (all 1003 of our games). "Perf" is
the opponent-adjusted performance rating (opponents' current Elo). Arena
version v13 (Dec 6 23:14 - Dec 7 02:04, 3-12-1) was a different bot uploaded by
Harrison and is not documented here.

Arena v16 (live since Dec 8 16:54 EST after the user re-activated it; 54 games 21-32-1 by Dec 9 02:30
EST, Elo-model +0.0) is NOT one of our builds: it opens 1.Nf3 Nc3 / 1...Nf6 Nc6, takes 3.5 s on move 1
and up to 14 s per move, while every build of ours plays the book move instantly and caps at 7.5 s. It
resembles Harrison's arena v13 bot (1.Nf3 / 1...Nf6).

Earlier versions, for context: v1 30-143-3 (uniform belief, nothing wired),
v2 5-11, v3 8-22, v4 22-22 (risk-as-penalty, C++ kernel), v5 9-11, v6/v7 1-5
(endgame terms, pulled within the hour), v8 14-10 (capmark belief model as the
live backend; perf 1584; built from `d75f2ba`).

## Arena numbering vs. our internal labels

The arena numbers versions by upload count. Our internal labels (CHANGELOG.md,
boardeval/NOTES.md, commit messages) ran one ahead from the Dec 4 upload on:
the build we called v12 is arena v11, our v13 is arena v12, and arena v13 is
Harrison's bot. The v14 labels coincide again; arena v16 is not ours and our
internal v18 was never uploaded, so from Dec 9 on arena v18 = internal v19. These notes use the ARENA label
in the file name and title and give the internal label in the header.

## How to verify which build is live

Arena -> Games -> a game -> Log -> private stderr (team token). The bot is
fail-open (a broken build still plays with the Python tracker and uniform
weights), so the stderr lines are the only proof of what is fielded:

- `[bot] tracker: compiled` — the C++ tracker built on the arena box.
- `[bot] belief weighting: ON (CapmarkWeighter, checkpoints/v1/belief.onnx)` — the capmark model
  loaded (arena v18 = internal v19 onward). `(BeliefWeighter, ...)` = the Nov 23 planes model: no tracker prior, no belief-guided
  world selection (v15-v18 shipped this by mistake; the bare `ON` of those builds could not tell).
- `[bot] eval: stockfish (...)` — the engine started (v10+). `eval: handcrafted`
  means the kernel fallback is running.
- per move: `[bot] ply move=... rounds=N ... worlds=W S_after=S scored=K/topk ...`
  — `S_after` is the tracker's world count, `worlds`/`scored` the subset the
  planner priced; `/topk` means belief-guided selection (v14) is active.
- `[bot] book d2d4` / `[bot] crisk ...` — book move played / capture-risk
  penalty fired at >= 100 cp (arena v12 and v14).
- `make_submission.py` prints the ZIP SHA-256; the notes record it per version.

## How the evidence is labelled

ARENA = arena games. AB = local self-play A/B at 60+1 arena timing (W-L-D,
12 games unless stated; treat a single match as +-14%; first-mover heavy:
white won 14/17 in one v8-v12 match). CORPUS = fitted or measured on the 31k
public arena replays. POS = reproduced on a specific arena position with
bot/replay_debug.py. TEST = unit or differential suite. Games lost to a laptop
sleep show as "Time forfeit" and are excluded from the valid counts.

Full change table: [../CHANGELOG.md](../CHANGELOG.md). Measurements and
reasoning in date order: [../boardeval/NOTES.md](../boardeval/NOTES.md).
