# tracker/ — progress log (P2: enumeration / ground truth)

Running log of what was built, what was measured, what worked and what
didn't. Newest entries at the top of each section. Numbers are from this
laptop (Windows, Python 3.13, python-chess 1.11.2) unless noted; the arena
box is 2 cores, so treat timings as optimistic-to-similar.

---

## Update (Dec 8-9): enumeration on top of v17 (worktree FogOfWar-enum, branch p2-enum-dec8)

Benchmark: `tracker/enum_bench.py` replays OUR side of the 200 downloaded arena games
(local_games/arena_ours) through the live tracker pipeline (observe -> cap prior -> update,
park 100k) and records whether the true board is in S at each of our decisions;
`tracker/enum_compare.py` compares runs. Variants ran on the 121 games that reach |S| >= 50k
(all absences are there), 2 processes, same load. Reference binary = v17 (`fowtrack_base.dll`).

**v17 baseline (200 games):** true board absent on 3.2-3.4% of decisions (15% when |S| >= 20k);
black 5.2% vs white 1.7%; truth in the scored top-1536 73%. Two runs of the same build differ
by ~0.3 pt (timing noise). Probe (`ft_set_probe`): the truth is ALWAYS among the generated
children; it is lost at the cut, ranked 88k-480k of 160k-1M children (median ~30% from top).

**What worked**
- Speed, identical sets (`test_enum_exact.py`: same world sets as v17 on 1,695 uncapped updates,
  max |S| 869k; `test_cpp_tracker.py` passes): table-driven slider attacks (`ft_selftest`),
  flat open-addressing dedup instead of `unordered_set`, nth_element cut, exact hidden-move
  shortcut (a move off our vision/pawn squares is valid iff the parent matches the observation).
  ~2x uncapped throughput. `ft_score`: capmark score of all of S in C++ (115 ms -> 6 ms; wired
  into `CapmarkWeighter.score_worlds` via `score_tracker`, numpy fallback).
- Bigger cap, plain expansion (121 cap games, truth absent / games with any absence):
  100k 5.00% / 37  ->  200k 3.73% / 27  ->  200k + backlog 3.61% / 25  ->  300k + backlog 3.59% / 21.
- Path weight (`ft_set_weight_mode 1`: each world carries log P(path) under a uniform-random
  opponent, -log #moves of the parent per opponent move, logsumexp on merge) ranked as
  prior + 0.5 * weight, pure top-K (keep_top 1.0): 200k + backlog 2.97% / 24 (vs 3.61%).
  Offline on 504 logged cuts (`enum_cutlog.py` + `enum_cutrules.py`): per-cut miss probability
  v17 rule 12.4% -> top-K on prior + 0.5w 7.7%. Opponent-policy weights (cheap SEE softmax,
  mode 3) and cumulative prior (mode 2) helped less than mode 1.

**What didn't**
- Speed alone: truth retention unchanged (parents are already expanded in prior order, so a
  time cut drops the same worlds the cap would).
- Branch-and-bound expansion (`ft_set_bnb`, exact delta scoring, sound on 819 updates): at 200k/
  300k it runs out of time building candidates and loses truths (c561mhun) -> off.
- Prior-merge of parked groups (6.66% absent), prior fed on every update (no gain), uniform
  floors / temperatures in a Fearnhead-Clifford cut (worse than top-K offline).
- Backlog of unexpanded parents (`ft_set_backlog`): ~0.1 pt, but doubles tracker p90 time.

**Knobs (defaults = v17):** configs.tracker_cap, tracker_backlog, tracker_weight_mode,
tracker_weight_lambda, tracker_keep_top, tracker_bnb, tracker_park_merge, tracker_prior_min.
- Weight without backlog: 200k 2.78% / 23 (upd 251/885 ms mean/p90); **300k 2.53% / 20**
  (upd 235/780 ms) -- best (v17-style 100k: 5.00% / 37, 159/367 ms).
- A/B 180+2, 12x2 games, kernel only (no Stockfish locally), candidate tracker_cap=300000,
  weight_mode=1, weight_lambda=0.5, keep_top=1.0 vs HEAD (v17): **W13 L10 D1, score 0.562**
  (data/enum/ab_cap300_w.log). Positive but within noise at 24 games (ab.py does not log termination reasons).
Dec 9: defaults switched (configs: tracker_cap 300000, weight_mode 1, weight_lambda 0.5,
keep_top 1.0) and ZIP built: dist/fow_submission_v18_enum.zip (79.7 MiB, Stockfish 19 linux
universal shipped, handshake ok, sha256 e99166c4...). Not uploaded, not committed; the
50-clean-games check was skipped at the user's request.
Research: reports/Fog of war enumeration missing ideas.md (main checkout).

---

## Update (Nov 28, evening): compiled C++ core

- Installed MinGW-w64 GCC 16.2 via winget (`BrechtSanders.WinLibs.POSIX.UCRT`).
  The arena has g++ 12, so the code is C++17 only; compiles clean with
  `-Wall -Wextra -pedantic`.
- `tracker/cpp/fowtrack.cpp`: the same algorithm as `tracker.py`, step for
  step (filter / expand, capture inference, vacated/appeared move masks,
  cap, time budget, rebuild), with python-chess `push()` semantics copied from
  the installed source (castling-rights cleaning, the e1g1→e1h1 castling
  conversion, ep square on every double push, ep capture detection).
  S lives in C++; Python reads worlds by index (`LazyWorlds`), so only the
  ~8 boards the planner touches become python-chess objects.
- `tracker/cpp_tracker.py`: ctypes wrapper, same interface as `ExactTracker`.
  `tracker/cpp/build.py` builds `fowtrack.dll` locally (static, no MinGW DLL
  dependencies); `arena/build.sh` builds `libfowtrack.so` on the arena.
- `bot/entry.py --tracker exact` now prefers the compiled core and falls back
  to Python if the library isn't there (so a failed arena build can't break
  the bot). Default cap: 100k compiled, 5k Python.

**Verification**
- `tracker/test_cpp_tracker.py`: C++ world sets **identical** to Python's on
  1,373 updates (30 games, both sides, S up to 10k); C++-only truth-in-S +
  soundness vs `referee.observation` on 1,754 updates with S up to 200k.
- Extracted the submission ZIP and ran its `build.sh`: compiles.

**Speed** (same updates, wrapper overhead included): Python p50 1.1 ms /
p99 1,352 ms → C++ 0.07 ms / 27.5 ms; **43× on total time**. Less than the
~100× estimate — the C++ still copies 80-byte boards and hashes every
candidate; magic bitboards / incremental hashing could buy more if needed.

**Bot settings, 42 games** (cap 100k, 1.5 s budget per update):

| | Python cap 5k | C++ cap 100k |
|---|---|---|
| truth in S vs greedy / mixed / uniform | 89 / 79 / 71 % | **100 / 93 / 95 %** |
| rebuilds / stub fallbacks | 35 / 31 | **0 / 0** |
| update ms p99 / max | 3,331 / 19,706 | **505 / 1,738** |
| wall time for the run | 471 s | 97 s |

**Games, 180+2, `--arena-timing`, method A + compiled tracker:** 6–0 vs
`baseline.py`, 6–0 vs `uniform_random.py`, no timeouts / illegal moves /
crashes, compiled core loaded in every game. Lowest clock 112 s (Python
tracker run: 97 s). Tracker time per turn max 1.75 s; S hit the 100k cap in
some games. Planner rounds: **never 0** (7 moves with 1, 218 with 2) vs 24
zero-round moves with the Python tracker — the tracker now leaves the planner
its time. Caveat: `uniform_random.py --seed 13` replays the same two games
(54 / 17 plies), so that half adds little diversity; vary seeds next time.
Running total toward the 50-game gate: 24 clean games (12 Python-tracker,
12 compiled).

What didn't work along the way: a stopped background test left orphaned
python processes holding the DLL open (rebuild failed with "Permission
denied" until they were killed); OneDrive locked `__pycache__` in the
in-repo staging dir, so `make_submission.py` now stages in a temp dir;
shell heredocs mangled `\r\n` escapes in scripted edits (use the editor).

## Status (Nov 28)

| Piece | State |
|---|---|
| Exact tracker `tracker.py` (`ExactTracker`) | **Working.** Drop-in for `bot/stub_tracker.StubTracker`. Now the default in `bot/entry.py` (`--tracker exact`). |
| Fast vision `fastvision.py` | **Working.** Bitboard copy of `referee.observation`, 0 mismatches on 9,322 replay positions × sides, ~28× faster. |
| Correctness harness `check_replays.py` | **Working.** Truth-in-S per update, soundness vs referee, size/time by ply and by opponent policy. |
| Regression tests `test_tracker.py` | Passing; run before merges (~6 min on this laptop under load — should be trimmed). |
| Method A on the exact tracker, 180+2 | **12–0** locally with arena timing (6 vs baseline, 6 vs uniform), 0 timeouts / illegal moves. |
| Cap / time budget / rebuild / stub fallback | Working but **lossy** (see "What didn't work"). |
| Opponent views per world (`opp_view_after`) for methods N/C | Not started (next). |
| Full-S danger flags for the δ veto | Only "our king attacked now" exists; per-candidate-move flags not started. |
| Compiled C++ core `cpp/fowtrack.cpp` + `cpp_tracker.py` | **Working, default.** Identical to Python on every compared update; 43× faster; see the update above. |
| `run.sh` / arena build | **Working.** `arena/run.sh` + `arena/make_submission.py` → `dist/fow_submission.zip` (28 files, 63 KiB), handshake-checked; the staged copy won a local game. Not uploaded yet. |

Bot ladder agreed with the team (after office hours): **1 = enumeration
(method A)**, 2 = diffusion own worlds (B), 3 = enumeration + diffusion
opponent belief (C), 4 = diffusion both (D). This tracker is the base for 1
and 3 and the ground truth for 2 and 4.

---

## How it works

S = every full board consistent with all of our observations. Both players
get an observation before every ply, so ours alternate:

- **after our move → filter** (`record_move` already pushed our move into every world);
- **after their move → expand + filter** (each world × each of their pseudo-legal moves).

Worlds are full `FowBoard`s with moves pushed through python-chess, so
castling / en passant / promotion follow the referee exactly. Our own pieces
are identical in every world; only theirs differ. Dedup key = bitboards +
castling + ep.

Expansion pipeline, cheapest first:
1. Restrict their move generation using the new observation: lost piece of
   ours ⇒ capture exactly there (or en passant); a visible enemy square now
   empty ⇒ move starts there; a new visible enemy piece ⇒ move ends there.
2. "Insensitive" fast path: if the move's from/to squares are neither
   visible nor on any square that can change our vision (our slider rays,
   pawn push and capture squares), the child passes iff the parent does —
   no vision computation.
3. Content + vision check on integer bitboards (`fastvision.vision`).
4. Dedup, cap, and only THEN build python-chess boards (copy+push ≈ 36 µs).

Debug mode (`ExactTracker(debug=True)`) asserts every bitboard prediction
equals the board python-chess actually pushes.

---

## Measurements

### Exact-mode correctness
- 20 games, cap 5k, debug + soundness: truth in S **685/685** exact updates,
  0 prediction mismatches, 0 unsound worlds.
- 42 games, caps 2k and 5k: truth in S **1,394/1,394** and **1,656/1,656**
  exact updates. No problems.

### Speed of the primitives (µs per call)
| Call | µs |
|---|---|
| `referee.observation` | 398 |
| `fow_moves` | 135 |
| `board_fen()` (first dedup key) | 172 |
| `copy(stack=False)` + push | 36 |
| `fastvision.board_vision` | 14 |

### Size of S (self-play, 42 games, both sides; opponent = the policy that moves unseen)
Uncapped, one uniform-vs-uniform game hit **87,666 worlds at ply 32**
(323k candidate children checked in that one update).

Cap comparison (3 runs in parallel on one machine → times inflated; worst
cases include rebuilds before the rebuild deadline existed):

| cap | truth kept after cap | stub fallbacks | \|S\| median / p90 | update ms p50 / p99 |
|---|---|---|---|---|
| 2,000 | 387/1,044 (37%) | 28 | 56 / 1,996 | 5 / 2,560 |
| 5,000 | 284/782 (36%) | 31 | 75 / 3,281 | 4 / 3,331 |
| 20,000 | 239/516 (46%) | 16 | 91 / 6,422 | 5 / 8,295 |

Truth-in-S overall (exact + capped updates) by opponent policy:

| cap | greedy | mixed | uniform |
|---|---|---|---|
| 2,000 | 80% | 73% | 66% |
| 5,000 | 89% | 79% | 71% |
| 20,000 | 97% | 86% | 85% |

Random movers are the worst case; real arena bots are probably closer to
greedy, but that is unverified until we test on arena replays.

**Decision:** the bot runs with cap 5,000 + per-observation time budget
(`entry.py --cap`, default 5000). 20k keeps the truth more often but its p99
update is ~8 s; the filter step and board building aren't covered by the
time budget, so the cap is what bounds them (~0.25 s filter, ~0.2 s build
at 5k). Revisit once the hot loop is compiled.

### Local games (bot/local_match.py, `--arena-timing`)
- **180+2, method A + exact tracker (cap 5k), 12 games, colors swapped:
  6–0 vs `baseline.py`, 6–0 vs `uniform_random.py`.** No timeouts, no
  illegal moves, no crashes. Lowest clock reached: 96.8 s of 180. Tracker
  time per turn max 3.0 s (both observations); S hit the 5k cap in some
  games. Planner rounds per move: 0 on 24/194 moves, 1 on 72, 2 on 98
  (much better than at 60+1 because the budget is larger).
  12 of the 50 games the M2 gate asks for.
- Smoke: method A + exact tracker vs `baseline.py` at 60+1: **2–0**, no
  illegal moves, no timeouts. S stayed at 1–13 worlds in those games.
- **Planner finding (for David):** in those games the planner completed
  **0 rounds on 20/25 moves** (played the PIMC fallback), even with S ≤ 13.
  Its budget at 60+1 is ~2–2.6 s, so one round of K=8 × M=5 with the
  handcrafted evaluator does not fit. Not a tracker issue, but it means
  method A is mostly playing its fallback.

---

## What worked
- **Pushing real moves through python-chess** for worlds: castling/ep/promotion
  correct by construction; zero rules bugs found.
- **Bitboard vision** instead of `observation()`: ~28× per check, verified
  exactly equal to the referee.
- **Capture inference + vacated/appeared squares as move-generation masks**:
  cuts candidates before any check.
- **Lazy board building after dedup + cap**: avoids paying 36 µs for worlds
  the cap throws away.
- **Insensitive-move fast path**: most of an exploding S comes from hidden
  pieces moving among hidden squares; those children inherit the parent's
  verdict.
- **Truth-in-S on replays** as the main test: caught nothing wrong so far,
  which is what we want from a test that would catch almost any tracker bug.

## What didn't work / limits
- **Pure Python can't stay exact in the worst case.** First version (referee
  `observation()` per child) took up to 25 s per update; after the bitboard
  rewrite ~2–3 s for ~14k parents, and the 87k-world update is far over any
  budget. Python cost floor ≈ 10–20 µs per candidate + 36 µs per kept world.
- **Random capping loses the true board** (only ~36% of capped updates keep
  it), and once it is gone S tends to empty later.
- **Rebuild-from-history with a random beam mostly fails** (28 of 34 rebuilds
  ended in the stub fallback at cap 2k): the beam drops the truth for the same
  reason the cap does. Rebuild is now time-bounded and retried at most every
  8 updates after a failure, so it can't burn the clock, but it rarely helps.
- **First profiling attempt** pointed at the wrong step (profiled a filter,
  not the expansion). Noted so nobody repeats it.

## Bugs found and fixed
- **Fallback world had the wrong side to move** (found by `test_tracker.py`
  protocol-shape test). When S emptied on the observation right after our
  move, the stub world was created with US to move, so the next expansion
  would have generated our moves instead of theirs. Fix: the tracker tracks
  the side to move explicitly (`_turn_now`: start = White, our move → them,
  expansion → us, filter → unchanged).
- **En passant soundness hole** (caught in review before any test ran): when
  one of our pawns vanished, a plain move onto the en passant target square
  was accepted as if it had captured. Fix: require `to == lost square` or an
  actual en passant capture.
- **Unbounded rebuild**: replaying history after S emptied had no time
  limit — a timeout risk. Now bounded at 2× the update budget, and retried at
  most every 8 updates after a failure.

## Changes outside tracker/ (tell David — his files)
- `bot/entry.py`: `--tracker exact|stub` (default **exact**) and `--cap`;
  the tracker time is **subtracted from the planner budget**; tracker
  expansion budget = clamp(remaining/60, 0.2, 1.5) s. Reason: in the arena
  both pending observations are delivered after our clock starts
  (`referee.Bot._move`), so tracker time is charged to us.
- `bot/local_match.py`: `--arena-timing` (hold observations until the clock
  starts, like the arena) and `--log-stderr`. Without `--arena-timing`, local
  games give the tracker free time on the opponent's turn and hide timeouts.
  On Windows pass the interpreter as `.venv\Scripts\python.exe` (backslashes)
  or Popen can't find it.

---

## Arena build
- `arena/run.sh` → `python3 -u bot/entry.py --method A --tracker exact`,
  BLAS threads pinned to 1.
- `arena/make_submission.py` stages run.sh at the ZIP root, `referee.py`,
  `uniform_random.py`, and the `bot/ boardeval/ boardgen/ tracker/` sources
  (no tests, data, checkpoints, venv), checks the `ready` handshake, and
  writes `dist/fow_submission.zip` (gitignored).
- The bot needs only python-chess + NumPy (both in the arena runtime);
  PyTorch is not imported on the method-A path.
- Upload is a team decision (rating carries across versions): only after the
  50-clean-games gate.

## Next steps (in order)
1. Finish the M2 gate: 50 local games at 180+2 with `--arena-timing`
   (method A, exact tracker) vs `baseline.py` and `uniform_random.py`.
2. Upload `dist/fow_submission.zip` with David once the gate passes.
3. Better recovery when the truth is lost: re-seed S from boards consistent
   with the *current* observation and last-seen map (later: P1's diffusion
   `own_worlds`, which is exactly the method-B machinery), instead of the
   single stub world.
4. Compiled port of the expansion hot loop (Rust + pyo3, or C++), tested
   against `fastvision` + referee. Needs a toolchain install.
5. Opponent views per world + `opp_view_after(world, move)` for methods N/C.
6. Per-candidate-move danger flags over all of S for `decide.veto_mass_full_s`.
7. Test on real arena replays (same schema) — S sizes there decide how
   urgent 3–4 are.
