# P3 design notes — things to be aware of and test

Running list for the decision layer (evaluator, reply rule, weighting, veto/aggregation, X1).
Decisions agreed Nov 25; update as they change. Companion to README.md.

---

## 0. Mode registry (every switch we're creating — keep this current)

Rule: every mode is a named config value, never a hidden code branch. A new mode gets a
row here, a config entry, and a test. **Bold = default.**

| Axis | Options | Purpose |
|---|---|---|
| Method (top level) | A / N / **C** / B / D | The five research configs; one file each, consumed by P2's harness |
| Evaluator | **handcrafted** / sf-hybrid / sf-full | sf-hybrid = SF `go depth 1` on true-board V only; sf-full offline-only; also the degradation rung (sf-hybrid → handcrafted under clock pressure) |
| World selection | **weighted-sample** / top-k / uniform | weighted-sample = WOR ∝ w̃ (Gumbel top-K); top-k = deterministic truncation by w̃ (purist estimator, no sampling noise); uniform = proposal default, ablation baseline |
| Aggregation | **renorm-weighted mean** / plain mean / +λ tilt | plain mean is the ablation pair for weighting; λ off by default |
| Veto | **ε-mixed mass (δ=1%)** / count / hard (δ=0) | count = ε_veto→1 limit; hard veto for ablation only |
| Reply belief source | TrueBoard / NaiveBoard / **Diffusion** | = the A/N/C axis; dials τ (softmax), β (clairvoyant mix) ride on top |
| ε | sampling ε / ε_veto | two separate knobs, fit separately (§3) |

---

## 1. Evaluator: two live modes + hybrid split

**Decision:** the bot ships two evaluator modes behind one `eval(board) -> [-1, 1]` interface:

- `handcrafted` — material (P100 N300 B300 R500 Q900) + PSTs + king safety + two fog
  terms, squashed by `tanh(cp/600)`; ±1 short-circuit on king capture. Microseconds/call.
- `sf-hybrid` — Stockfish `go depth 1` (NOT static eval — depth 1 includes qsearch, which
  resolves hanging pieces and replaces the hand-rolled capture-only quiescence) used ONLY
  for true-board scoring in V(x,a). Reply scoring on believed boards stays handcrafted.
- `sf-full` — offline/ablation only, too slow live.

**Why the split:** reply scoring (~2,400 evals/move: K×M pairs × ~30 replies × J boards) only
shapes p(r), which is smoothed by τ-softmax, β-mix, and averaging over J and K — eval errors
wash out, and the boards are diffusion guesses anyway. True-board scoring (~1,200 evals) is
unsmoothed and directly picks our move. Put the expensive evaluator where errors are
unsmoothed and calls are fewest. SF over UCI ≈ 0.3–1 ms/call → full substitution eats the
whole 2–5 s budget; hybrid costs ~0.4–1.2 s.

**Gates to clear BEFORE relying on sf-hybrid (ideally before M2, Nov 28):**
- [ ] Benchmark ~1,000 UCI round-trips (`position fen` + `go depth 1`) single-threaded in the
      2-CPU / 4 GiB Docker container. Pipe overhead on 2 cores is the unknown, not eval speed.
- [ ] Confirm shipping a Stockfish binary is allowed under the 5-minute offline-build rule,
      and engine spawn + NNUE load fits the 15 s init budget.
- [ ] Per-call timeout on the UCI pipe; a hung engine must cost one eval, never the move.

**Guards (mandatory, in this order):**
1. King-capturable check BEFORE any SF call → ±1. FoW positions are routinely illegal in
   standard chess (kings en prise/adjacent); SF behavior on illegal FENs is undefined.
2. Any SF rejection/crash/timeout → fall back to handcrafted for that position only.
3. SF process death mid-game → flip mode to handcrafted, don't crash.
4. Per-turn eval cache keyed on FEN so anytime-loop re-visits are free.

**Degradation ladder (time manager owns the switch):** sf-hybrid → handcrafted → PIMC
fallback move. SF mode is a runtime quality knob with a known ~1 s cost, not a build-time
choice. If any gate fails, handcrafted ships for M2 and SF stays offline-only.

**Handcrafted eval requirements:** side-symmetric (eval from white = −eval from black —
unit test this, spec in §2b), deterministic, defined on standard-chess-illegal positions,
µs-fast. Sweep the tanh scale over {300, 600, 1200}.

**Fog-term semantics (clarified Nov 25 — do NOT assume worst case inside the eval):**
the evaluator always receives a FULL-INFORMATION board (a sampled world x, or true x′).
Both fog terms are exact per-world computations:
- "our visibility" = given THIS world's enemy placement, compute their vision mask from the
  rules and count which of our key pieces fall inside it.
- "hidden attackers" = given this world, count attacks toward our king that originate from
  squares outside OUR vision mask (threats we wouldn't see coming in this world).
We never assume they could have pieces on every square we can't see — that uncertainty is
handled ABOVE the evaluator: averaging over K sampled worlds, and the δ-mass veto over all
of S. Pessimism belongs in the veto/λ tilt, not the eval; putting it in both double-counts
fear and makes the bot passive.

**Quiescence in handcrafted: WANT, not must — with a promotion trigger.** As long as
sf-hybrid clears its gates, qsearch comes free (SF `go depth 1`) on the true-board side,
which is the only place it matters much — the reply side is smoothed by τ/β/averaging.
It PROMOTES TO MUST if the SF gates fail (binary disallowed, or pipe overhead blows the
budget): handcrafted-everywhere with zero capture resolution hangs pieces, which is fatal
in FoW. Cheap middle option if promoted: static exchange evaluation (SEE) on the
destination square, or capture-only 1-ply on the moved piece — most of the benefit at a
fraction of qsearch cost. Decision point = the SF gate benchmark, before Nov 28.

---

## 2. Consistency checking (IMPORTANT)

### 2a. Hybrid eval consistency — the big one
In `sf-hybrid`, p(r) comes from handcrafted eval (believed boards) but the payoffs it weights
come from SF (true boards). Two definitions of "good" in one expectation. Failure mode: two
replies look equal to handcrafted (softmax gives ~0.4 each) but SF knows one crushes us —
expected values get computed with probabilities from the crude metric and payoffs from the
sharp one. Bites hardest near softmax boundaries, on tactics/king-safety positions — exactly
where SF-with-qsearch and a static hand eval diverge most.

- [ ] Offline on replay positions: compute p(r) under handcrafted vs SF on the SAME believed
      boards. Report top-1 agreement and KL divergence.
- [ ] X1 log-likelihood: sf-hybrid vs handcrafted-everywhere. If hybrid degrades, that's the
      red flag.
- [ ] One X7-style head-to-head: sf-hybrid vs handcrafted bot, does play strength move?
- Fixes in order of cheapness: raise τ (soften p(r)) → raise β (hedge to clairvoyant) →
  run SF on just the top few replies per pair to re-rank.
- Partially fine by design: the opponent isn't Stockfish, so a cruder lens on THEIR choice is
  defensible, and all five methods share the hybrid so A/N/C/B/D comparisons still isolate
  the belief source.

### 2b. Other consistency checks
- [ ] **Eval symmetry unit test (required):** for random boards, build the color-mirror —
      flip the board vertically, swap piece colors, flip side to move, mirror castling/ep
      state — and assert eval(mirror) == −eval(original) to float tolerance. Include boards
      with fog terms active (hidden attackers, visible key pieces) since those are the terms
      most likely to be accidentally asymmetric. Also assert eval(board, white) ==
      −eval(board, black) on the SAME board.
- [ ] SF-vs-handcrafted sign agreement on quiet positions (they should rarely disagree on who
      is better by ≥2 pawns; log the disagreements, they're PST bugs or SF-guard bugs).
- [ ] Correlated-error check: the SAME diffusion model weights our worlds (§3) and generates
      opponent beliefs (§4). Its errors hit both places at once. The ε floor exists for this;
      never remove it. Test: inject a deliberately miscalibrated model, confirm the true board
      still gets sampled (truth-in-sample stays > 0).
- [ ] Determinism: same observation history + same seed → same move, both modes.

---

## 3. Weighting (DECIDED: we weight; announce to team — proposal lists it as open)

Mechanism: belief model's `score()` — one fully-masked forward pass over OUR view, then
log w(x) = Σ_hidden log p(piece on square). One ONNX batch scores the candidate set
(~21 ms / 2,000 boards, 2 threads).

- Pipeline: candidates from tracker → score → normalize → **ε-mix with uniform
  (ε = 0.25–0.5, mandatory — see 2b)** → sample K without replacement
  (+ force-include one danger world when flagged).
- **SETTLED DESIGN (Nov 25): randomized truncation + renormalized weighted mean.**
  (a) score all S → ŵ; ε-mix → w̃ = (1−ε)ŵ + ε/|S|;
  (b) SELECT K without replacement ∝ w̃ (Gumbel top-K), force-include danger world;
  (c) AGGREGATE with w̃ renormalized within the sample:
      V(a) = Σ w̃(x)V(x,a) / Σ w̃(x) over picked worlds.
  Not double-counting: the double-count trap applies to with-replacement FREQUENCY
  sampling, where multiplicity already encodes weight. Without replacement at K=8 each
  board appears once, so frequency can't carry plausibility — selection just picks WHICH
  truncation of S we can afford; the weights act exactly once, inside it. The force-
  included danger world enters with its own w̃ like any other pick.
  Diagnostics per turn: captured mass (Σ w̃ over the K picked) and ESS.
  Writeup footnote: sample-then-renormalize is a mildly biased estimate of the full-S
  weighted mean (deterministic top-K is the purist alternative); sampling buys diversity
  against model error, which we value more.
- **ε determination:** 0.25–0.5 is the proposal's prior, not derived.
- [ ] **TODO — ε hyperparameter sweep (offline, held-out replays):** ε ∈
      {0, 0.1, 0.25, 0.5, 1}; maximize held-out log w̃(true board) and truth-in-sample@K;
      report captured-mass@K per ε. Never ship ε = 0 (the floor IS the safety property).
      Needs only true boards from replays — no tracker dependency.
- [ ] **TODO — ε_veto sweep, separate objective:** coarse grid (ε_veto, δ) ∈
      {0.25, 0.5, 1} × {0.5%, 1%, 2%} — they jointly set the firing condition. Metric:
      false-negative rate on moves that truly lose the king (exact from true board),
      subject to a false-positive (over-veto) budget on safe moves. DEPENDS on P2's exact
      sets at replay positions; if they slip, ship prior ε_veto = 0.5 and defer.
- **Sweep cost note:** model scoring (ŵ) is ε-independent — score replays ONCE, cache,
  re-blend per ε. Both sweeps are grid arithmetic on the same cached pass. The two ε's
  feed disjoint computations (selection/aggregation vs veto), so two independent 1D
  sweeps are sound — no joint ε×ε grid needed.
- **ε_veto logic:** the ε-mixed danger mass decomposes as
      mass(danger) = (1−ε)·ŵ(danger) + ε·(count(danger)/|S|),
  i.e. a blend of the model-mass veto and the old count veto, with guaranteed floor
  ε · count-share. The model can suppress the danger mass at most down to that floor.
  Veto errors are asymmetric: false negative (model hides a real king-loss world, move
  approved) loses the game; false positive (bogus danger world vetoes a fine move) costs
  a little strength. So ε_veto sits closer to 1 (count-like, model-proof) than sampling ε,
  which is tuned for estimate quality, not survival.
- Selection modes: **weighted-sample (default)** vs top-k (deterministic truncation) —
  see mode registry §0; both share w̃, aggregation, and diagnostics.
- Never weight SELECTION when |S| ≤ K (take everything) — but weights still feed:
- Weighted aggregation: V(a) = weight-weighted mean over worlds (λ tilt optional on top).
- Weighted veto: δ threshold on probability MASS of king-capture worlds, not count —
  one implausible world can no longer veto a good move. NOT double-weighting: the veto
  runs over all of S with no sampling step in front, so weights are used exactly once,
  as a measure. Use the ε-MIXED weights here, not raw model weights: the veto is the
  last line of defense, and a miscalibrated model must never be able to weight a real
  king-loss world down to invisibility (floor = ε/|S| mass per world).
- Caveat to state once in the writeup: Σ per-square log-probs assumes square independence —
  a pseudo-likelihood, fine for ranking, not a true joint probability.
- [ ] Metrics (weighting.py): truth-rank, truth-in-sample, ESS on replays.
- [ ] Ablation: uniform vs weighted in X1 + false-veto rate.
- [ ] Interface ask to P2: sample_worlds needs to expose candidates + view context to score.

---

## 4. Reply rule — the invariant

**Predict their reply on what they BELIEVE; settle the value on what's TRUE.**

- p(r): their ~30 legal replies on true x′ (they always know their own moves), each scored
  from THEIR side on the J believed boards, averaged over J, softmax at τ, β-mixed with
  their clairvoyant best reply on x′.
- NOT minimax vs their true-board optimum — that's clairvoyant (method A / β = 1).
  Their "best" move may be objectively bad; exploiting that is the thesis.
- [ ] Uniform smoothing floor on p(r) so X1 log-likelihood never hits −∞.
- [ ] τ is fit per team OFFLINE for X1 reporting; at play time we likely don't know the
      opponent (protocol open question) → need a pooled default τ.
- Belief source is the config switch: TrueBoard = A, NaiveBoard = N, Diffusion = C.

---

## 5. Latency / anytime budget (worked-example shape)

- Budget ~2–5 s/move. PIMC fallback computed FIRST — a move is always ready.
- Tracker update tens of ms; diffusion batch ~0.25 s; handcrafted evals ~15 ms;
  sf-hybrid adds ~0.4–1.2 s; spare time → widen the shortlist (anytime loop).
- [ ] Clock checks between diffusion batches and between eval blocks.
- [ ] Dec 1 integration gate: method C end-to-end in budget, diffusion step < ~0.5 s/move.
- **Arena post-mortem (Nov 30, after 2–29 at ~1300 Elo):** the submitted bot had
  the belief model wired NOWHERE — `plan_move` defaulted `predictor=None` and
  entry.py never passed one, so sampling/aggregation/veto all ran uniform. Silent
  fallbacks hide failures: the weighting fallback made an unwired model look like
  a working bot. Fixed (bot/beliefs.py + log_weights plumbing); entry now prints
  `belief weighting: ON` so the wiring is visible in every game log. Second
  lesson: truth-side fog terms via observation() strings (~1 ms/eval) meant the
  planner finished 0 rounds on most moves — fastvision masks + per-turn eval memo
  fixed it (rounds=4 on every move at 180+2). Third: the veto examined only the
  K sampled worlds; now a risk filter sweeps EVERY legal move over an
  ε_veto-weighted world sample before anything else runs, and the fallback/rounds
  only ever see minimum-risk moves (δ=2%). P2 seam: exact full-S per-move danger
  flags in C++ replace `move_risk` when they land.
- **v2 rated-loss post-mortem (Dec 1, games vclbq6fj + zhgf2qgt vs 441A, lost both):**
  Both deaths are the same shape: a known-by-capture-inference enemy piece slid into
  fog, the killing world was guaranteed in S (tracker exact), and we played a move
  leaving the king capturable through a square WE vacated (game 2: own f2f3 opened
  g3-queen's diagonal to e1, played h4h5; game 1: rook g6->g8 in fog, played c6e7,
  Rxe8 through empty f8). DIAGNOSIS (to verify by replay harness): veto_delta=0.02
  admits any move whose weighted king-loss mass is <=2% over floor; a piece loose in
  fog puts the true killing world at ~1-2% weighted mass (belief model trained on
  self-play likely down-weights real opponents' aggression), so the hard filter
  passes the move AND the K=8-32 value sample almost never contains the 2% world —
  low-probability-but-fatal worlds slip both nets. Game 2 also shows material
  blunders (Bxf6 for a pawn, Ng5 left hanging to a capture-inferred f6 piece) —
  suspect the hard delta filter also EXCLUDES good moves with small spurious risk
  mass, leaving passive residue for the value function (a4/h4/Nb1 shuffling).
  RESOLVED (Dec 1, replay-verified via bot/replay_debug.py): risk is now a value
  penalty (mass x 20k cp, risk_cap=0.25 absolute filter only) — game 1 ply 51 now
  plays e8f7 instead of c6e7. Forensics EXONERATED game 2 ply 18 (knight already
  trapped; per-world min-reply table) and pinned game 2 on SEARCH DEPTH: ply 32
  f2f3 walked into a forced 4-ply loss with |S|=1 — perfect information, pure
  depth failure. Plies 18/32/36 of zhgf2qgt + ply 51 of vclbq6fj are the C++
  search engine's acceptance tests (P2). Also added: threat_overhang (min-masking
  fix — additional en-prise pieces beyond the biggest charged at 0.5x), lam=0.2
  worst-world tilt + epsilon 0.3 (model miscalibration guards). Open question for
  the eval sweep: risk_penalty scale {10k, 20k, 40k} and lam {0.1, 0.2, 0.3} on
  real replays once X1 runs.
- **Planner status (Nov 26): BUILT** — `bot/` package (planner, shortlist, belief
  sources, configs, stub tracker, protocol entry, local match runner). Method A plays
  full protocol games: 4–0 vs baseline.py, 2–0 vs uniform_random at 60+1, both colors,
  no timeouts. Next: 50 clean games at 180+2 (M2 gate), arena submission with P2.
- **Windows note:** referee.py is POSIX-only at the process layer (select-on-pipes,
  killpg) — local games run through `bot/local_match.py`, which reuses the referee's
  rules verbatim and swaps only the plumbing. The arena's real referee runs the same
  `bot/entry.py` unchanged.
- **Stub-world lesson (regression-tested):** a reconstructed world missing the enemy
  king evaluates +WIN for every move → the veto goes blind → arbitrary king moves
  (observed: walked onto a remembered bishop's diagonal). Any world handed to the
  evaluator MUST contain both kings. Worth re-checking against P2's enumerator too —
  every enumerated world should carry both kings by construction; assert it anyway.
- **Anytime incumbent rules (planner):** the PIMC fallback is the floor, computed once;
  each COMPLETED widening round (bigger K/M) replaces the incumbent move; a stop signal
  plays the current incumbent. Two hard rules: (1) never adopt a half-finished round —
  a partial V matrix compares moves over different world sets, which is biased;
  (2) never compare scores ACROSS rounds — the widest completed round supersedes,
  even if its top score is numerically lower. Bonus: each round re-runs the veto with
  more worlds, so widening improves safety too. Test: stop mid-round → previous
  incumbent returned, not the partial round's argmax.

---

## 6. Test plan — thorough, per module (expand test_boardeval.py's current 6)

### evaluator.py
- [ ] Terminal precedence: king-capturable → exactly ±1 for both colors, and it fires
      BEFORE any other term (and before SF in hybrid mode). Construct a position that is
      simultaneously up a queen and has our king en prise; assert −1.
- [ ] Symmetry (spec in §2b).
- [ ] Material: hand-built positions with known cp (expose the raw cp pre-tanh for
      testability); each piece value; captures change cp by exactly the piece value.
- [ ] PST sanity: knight on rim < knight in center, all else equal; advancing a passed
      pawn monotonically increases score.
- [ ] Fog terms, constructed pairs: same position with an attacker inside vs outside our
      vision → hidden-attacker penalty toggles; key piece inside vs outside their vision
      mask → visibility term toggles. Each term tested in isolation (zero the others).
- [ ] Bounds + scale: output always in [−1, 1]; tanh scale parameter {300, 600, 1200}
      changes magnitude, never sign or ranking of two positions.
- [ ] Legal-in-FoW-only positions (kings adjacent, king en prise for the side NOT to
      move): no exception, sane output.

### SF wrapper (when built)
- [ ] Illegal FEN → handcrafted fallback for that position, no crash, result still bounded.
- [ ] Per-call timeout fires → fallback; the move decision still completes.
- [ ] Engine process killed mid-turn → mode flips to handcrafted, game continues.
- [ ] Eval cache: second request for the same FEN does zero UCI round-trips (counter/mock).
- [ ] Sign agreement with handcrafted on quiet positions where |cp| ≥ 200; log and eyeball
      every disagreement (each one is a PST bug, a guard bug, or a genuine SF-divergence).
- [ ] Determinism: same FEN twice → same score (single thread, fixed options).

### reply.py
- [ ] p(r) is a valid distribution: non-negative, sums to 1, smoothing floor > 0 on every
      legal reply (no −∞ log-likelihood possible).
- [ ] Limits: τ → 0 approaches argmax of the believed-board scores; τ large → uniform.
- [ ] β = 1 reproduces the clairvoyant reply exactly; β = 0 ignores it entirely.
- [ ] Degenerate-belief equivalence: when the believed board IS the true board
      (TrueBoard source), like-me ranking == clairvoyant ranking.
- [ ] Legal-move source: replies are enumerated on true x′, never on believed boards —
      construct a case where a believed board changes their legal move set and assert the
      enumerated set came from x′.

### weighting.py
- [ ] ε-mix limits: ε = 1 → uniform sampling; ε = 0 → pure model weights; empirical
      sample frequencies match expected within tolerance over many draws.
- [ ] |S| ≤ K → all worlds returned unweighted, no sampling path taken.
- [ ] Truth never starved (§2b): with a deliberately adversarial scorer that puts the true
      board last, truth-in-sample stays > 0 across repeated draws (the ε floor working).
- [ ] Numerics: log-domain accumulation over 64 squares — no underflow; scoring is
      batch-order invariant.
- [ ] Metrics: truth-rank / truth-in-sample / ESS verified against hand-computed values
      on tiny fixtures.

### decide.py (aggregation + veto)
- [ ] Weighted mean matches hand computation on a known V matrix; uniform weights
      reproduce the plain mean exactly.
- [ ] Renormalized-within-sample mean (settled design §3): fixture where the picked K
      have unequal w̃ — assert V uses w̃ renormalized over the SAMPLE (not raw ŵ, not
      uniform); ε = 1 edge case → reduces to plain mean over the sample.
- [ ] λ tilt: λ = 0 → mean; λ = 1 → the defined worst-case blend; monotone in between.
- [ ] Veto mass: king-capture mass > δ → vetoed; ≤ δ → survives; a constructed case where
      weighted mass and world COUNT disagree (one implausible danger world) proves the
      mass version is live.
- [ ] All-vetoed → least-exposed fallback returns the minimum-mass move; deterministic
      tie-break.

### x1.py
- [ ] Holdout hygiene: whole teams held out — assert no team id appears in both splits.
- [ ] Metrics on tiny hand-built fixtures with known answers: top-1, top-3, MRR,
      log-likelihood (including the smoothing-floor case where the actual move had raw
      p = 0).
- [ ] All contestants wired and reported per team: uniform, naive, clairvoyant, like-me
      exact (once P2's enumerator lands), like-me diffusion, BC.

### planner (when built — M2-critical)
- [ ] Shortlist contents: top-M naive plus ALL four guaranteed slots (hiding, scouting,
      captures of visible pieces, king-safety fixes), deduplicated; budget-allows → every
      legal move.
- [ ] Danger world force-included when the tracker flag is set.
- [ ] Fallback-first ordering: a stop signal at ANY instant after the clock line yields a
      legal move (the precomputed PIMC fallback), never None, never illegal.
- [ ] Anytime loop: stop mid-widening returns best-so-far.

### Integration / golden / property
- [ ] End-to-end determinism: fixed replay + fixed seed → identical move sequence, in
      BOTH eval modes.
- [ ] Golden games: method A vs baseline.py and uniform_random.py at fixed seed → stored
      move lists; any refactor diffs against them.
- [ ] Referee cross-check at bot level: every move we emit is legal per referee.py (on top
      of P2's engine equality tests).
- [ ] Fuzz: random boards through the evaluator (no exceptions, bounded output); random
      observation sequences through the pipeline with the stub tracker.
- [ ] Timing: per-stage budget assertions on the dev machine with margin; no move over
      budget across a full local game.
- [ ] 50 clean local games at 180+2 before any arena submission (working agreement).

## Dec 3 ~2am � ply-51 regression reinterpreted (killer worlds + forensics)
With killer worlds priced in every round (planner.augment_with_killers), the
vclbq6fj ply-51 'must play e8f7' assertion is RETIRED: --explain shows c6e7
and e8f7 EACH die in exactly one modeled world (w14/w15, agg 0.002 each) and
sit 18cp apart � model-equivalent; the old bot's e8f7 dodged reality by luck.
The discriminator is the BELIEF WEIGHT on rook-infiltration worlds (0.2% vs
reality), i.e. the self-play miscalibration � addressed by the real-replay
retrain, not by risk_penalty (40k experiment: no effect, penalties cancel
symmetrically). Keep: killer-world augmentation (honest pricing), 20k penalty
until the X1 sweep on real replays.

## Dec 3 � method C (diffusion opponent) A/B result
C vs A self-play 16 games: 8-8 (score 0.500). The thesis WORKS (opponent
samples diffusion belief boards, C diverges from A on real positions) but does
NOT beat A head-to-head: diffusion sampling is expensive (~3 plies of lost
depth, rounds 1 vs 4), which exactly cancels the better opponent model when
both bots are fog-blind. Self-play is the wrong test anyway � C's edge is
attacking opponents who can't see our pieces; needs a real-arena A/B.
To make C net-positive: sample once/turn + cache (not per-candidate), or
gate C to only fog-attack-relevant moves. Committed as research config
(3a92963) � directly powers X1 (method A vs C on real replays = the graded
deliverable). Sweep: lam=0.35 and risk_penalty=35k each 13-11 vs default
(within noise at 24 games); eval dials near-tuned, gains are in the belief
model (capmark 0.613->0.402) and cadence, not search/eval constants.

## Dec 3 — Stockfish as the per-world value: plain SF LOSES to the kernel, hybrid pending
Motivation (31k-replay scan): we win the first piece as often as the top teams
but convert 50% vs their 75-85%; median win 47 plies vs ~85. Hypothesis: the
handcrafted eval + depth-3..7 kernel throws away won positions.
bot/sf_search.py: SFSearcher(board, side, depth) -> cp, node budgets by planner
depth (4000/16000/32000/64000), terminal_score first, cleaned plain Board,
mate -> ±(70000-500n) so choose()'s veto fires, per-turn cache, fail-open to
the kernel. Per-call cost (60 random FoW positions, 2 threads): kernel d3
3.1 ms / d5 54 ms / d6 284 ms / d7 1707 ms; SF 4000 nodes 2.9 ms / 16k 9.8 ms
/ 64k 33 ms — SF makes the deep schedule (d5/d6/d7 on top-5/3/2) actually
complete inside 8 s; the kernel's d6/d7 stages never did (partial = discarded).
RESULT (A/B, same tree, --stockfish auto vs off, 60+1, 8 games/colour):
plain SF 7-9 (0.438) — NOT better. Diagnosis: Stockfish knows chess, not fog.
The kernel's leaf eval carries evaluator.fog_terms — unseen attackers on a
king (+40 each: the snipe weapon behind our 47-ply wins) and key pieces inside
enemy vision (-8 each: how we get tracked). SF-valued moves dropped both.
HYBRID (configs.sf_fog=1.0): v = SF cp + fog_terms(world, side), verified
additive with 1 thread (position with a hidden Qh5 on e8: plain -109, hybrid
-61, fog_terms +48). A/B vs kernel running (replays saved: local_games/sf_hybrid).
Also fixed: SF cache key lacked `side` (one-colour process never hit it).

Arena forensics, v9 (0-4: duck x2 at 2004, Troup x2 at 1471), via replay_debug:
- rlkq4lbn ply 49 (we played Qd8f6 into a hidden Rf1, -9): with an 8 s budget
  the SAME bot plays d8d6 and ranks Qf6 14th (18.5% of weighted worlds have a
  rook/bishop taking on f6). The arena bot had 3.4 s (clock 55 s at ply 49)
  -> 8-world sample, variance leak. TIME is the lever: our profile over the 8
  most recent games = moves 7-13 at 10-12 s, moves 25+ at 3-5 s; opponents
  4.3 s/move flat. Fix queued: MOVE_CAP 6 s in budget_for (never binds 60+1).
- 9iyqk7g6 ply 52 (b2b3, king sniped by a hidden Nd3): local bot ALSO plays
  b2b3; the true world carries 0.1% belief weight, king-loss mass of b2b3 =
  the 2.2% floor, king moves 55-77%. Belief-model failure (capmark), not planner.
- 6jt1yjsi ply 13 (Nxd5 into a hidden c6 pawn): local code ranks it 23rd;
  needs the arena private stderr to tell weighting-failed from variance.

## Dec 3 night — the variance leak, measured: belief temperature + breadth control variate
Arena private stderr of 6jt1yjsi (v9 vs duck) shows a HEALTHY bot at the Nxd5
blunder: weighting ON, rounds=3, 1536 of 5508 worlds scored, 11.7 s used. Yet
replay_debug with the SAME code: seed 1 -> b2b3 (Nxd5 rank 23, -10.7), seed 2 ->
Nxd5 FIRST (+207), seed 3 -> b2b3 (Nxd5 rank 21). The move is decided by which
worlds get sampled. Two causes, both now addressed:
1. OVERCONFIDENT BELIEF. Calibration (scratchpad calib.py): at every ply with
   |S| <= 1536 the true board is among the scored worlds; mean log P(true world):
   uniform -4.631; capmark T=0.5 -7.52, T=1 -4.79 (WORSE than uniform, -0.16
   nats), T=1.5 -4.10, T=2 -3.88, T=3 -3.81 (+0.82 nats), T=5 -3.95. Top-3 worlds
   carry 60% of the mass on average at T=1. 582 positions, our 16 arena games.
   => configs.belief_temp = 3.0, applied to log_weights in entry.py/replay_debug
   before sampling, aggregation and the veto. (Cross-check on 20 other teams'
   games and on checkpoints/v2 running.)
2. K-WORLD SAMPLE MISSES THE HIDDEN ATTACKER. bot/breadth.py + C++
   ft_qsearch_batch: kernel quiescence value of every (world, move) pair over the
   full scored set (<= breadth_worlds=512 heaviest, ~30-45 us/pair, capped at 20%
   of the move budget), used as a control variate per round and deep stage:
   V = V_deep(sample) + (B_full - B_sample). Exact vs cpp_search(depth 0): 0
   mismatches on 152 pairs. Never touches king-loss/win entries (veto intact).
A/B (T=3 + breadth vs T=1, no breadth; both hybrid SF; 60+1 x16) running:
local_games/temp_breadth. Time manager v3 (6 s cap) is in both.
Cross-checks: 20 OTHER teams' replays (any side's observations) give the same
curve — capmark T=1 +0.16 nats over uniform, T=2 +0.99, T=3 +1.01, T=5 +0.82;
checkpoints/v2 on our games: T=1 -0.30, T=3 +0.71. So T=3 is robust across data
and models, and the v8->v9 model swap did NOT cause v9's 0-8.
With T=3 + breadth: 6jt1yjsi ply 12 Nxd5 is out of the top 3 under all seeds
(h2h4/b2b3 chosen); rlkq4lbn ply 49 at the arena's 3.4 s budget plays e6e5/a7a5
under all seeds (Qf6 gone). v9 kill table (8 losses): every king fell to a HIDDEN
piece (rook/queen/knight); no centralisation pattern distinguishes v9 from v8.

## Dec 3 night — v8 vs v9 (9-5 vs 0-8): the endgame terms are switched OFF
v8 = d75f2ba (capmark backend). v9 added: endgame terms (7f78924, Python+C++),
their gate + low-|S| cap (7396c8d), -O3 build, method C code (inactive for A),
crash fix, MVV-LVA (bit-identical), delta pruning (99.1% same root move). The
only unvalidated eval change is the endgame terms (king centralisation / march
toward the enemy king / rook activity when the enemy's non-pawn material < 1300).
Stockfish now owns endgame technique in the rounds and deep stage, so the terms
only remain in the shortlist/reply eval, the breadth pass and the kernel
fallback, where they add unvalidated noise. configs.endgame_terms = 0 (runtime
switch mirrored Python/C++ via ft_set_endgame; --cfg endgame_terms=1 to test).
Delta pruning stays: it only shapes the breadth pass and the SF-dead fallback.
Breadth pass cost estimate made adaptive (EMA of measured s/pair): under CPU
contention the fixed 45 us/pair under-estimated 2-3x (969 ms of a 3 s budget).

## Dec 3 night — king EXPOSURE term (user's ask: "penalize pieces not protecting the king")
In fog chess a king is not protected by defenders (a captured king ends the game,
there is no recapture) but by VISION over the lines to it: an attacker arriving
on a square we see is vetoed by the risk filter, one arriving on a square we do
not see kills. All eight v9 kings fell to hidden rooks/queens/knights.
Measure: exposure = # unseen squares from which an enemy piece could attack the
king now or next move = unseen knight squares + unseen open ray squares up to and
including the first blocker, each gated on the enemy still owning that piece type.
Corpus fit (scratchpad exposure.py; 1406 decisive arena games, 211k position-side
samples, any team, any side): P(own king captured within 6 plies) by exposure
0-2: 1.6%, 3-5: 7.6%, 6-8: 16.6%, 9-12: 30.2%, 13+: 45%. Controlling for
material (|diff| <= 2 pawns): 0.9% -> 3.3% -> 6.0% -> 9.0%. Logistic with
material: logit = -4.23 + 0.169*exposure - 0.173*matdiff => odds x1.18 per
unseen square; one square ~ one pawn in snipe odds. Weight: 12 cp/square
(~3.4% sustained game loss-prob per unit ~ 15 cp near equality; conservative;
tune in the arena). Symmetric (their exposure from THEIR vision is our bonus =
the fog-attack incentive). Lives in evaluator.fog_terms + C++ s_eval fog block
(mirrored; bitboard form verified equal to the ray-walk measure on 600 random
position-colour pairs), so it reaches the SF hybrid (SF cp + fog_terms), the
kernel leaves, and the breadth pass alike.

## Dec 3 evening — v10 in the arena: 35-45 over 80 games, Elo 1360 -> 1446
Recent window (16 games): 8-8; wins vs <=1530 (baseline, NeuMan 1060, TA
Baseline P 1290, multiagents in a bar 1530 x2), losses vs Troup 1515 (x2, now
0-6 lifetime vs Troup across v9/v10), fog remover 1583 (x2), In Pawn Sight 1840
(x2), Preface 1876 (x2). Every loss: king taken by a hidden piece after bleeding
material to hidden captures; 4 of 8 feature a QUEEN taken by a hidden piece.
Time: 6 s cap binds moves 9-40 (opponents ~3 s), games end with 70-140 s
unused -> MOVE_CAP 7.5. Replays through the current code:
- bhfup82p ply 27 (we played Bf5xc2 with a VISIBLE pawn on d7 attacking our
  rook; dxc8=R followed): local code ranks f5c2 6th at every budget from 0.3 s
  (rounds=0 -> fallback plays Bxd7) to 6 s (Rd8/Bxd7). The arena spent exactly
  4.0 s = the |S|<=4 cap while the exact |S| is 135 => the arena tracker was
  NOT in the exact state (truncated/rebuilt on the slow box?). Needs the arena
  stderr (worlds=, S_after=, rounds=, breadth=). Simulation with a starved
  tracker budget running.
- oku9y7m7 ply 23 (Ne7-g6 opened the diagonal to a hidden Bh4 -> Bxd8): local
  values within 15 cp, e7g6 4th or absent by seed; belief put no weight on the
  h4 bishop. Belief-model limitation; breadth pass cannot help if the worlds
  carry no mass.
- pb79j44q ply 24 (Bxf6 leaving Qa4 to a hidden Nb6): local reproduces (+67,
  best). A believed-cheap gamble; queen-exposure term now charges the a4 queen's
  unseen knight squares.
Added QUEEN_EXPOSURE_CP = 6 (corpus: hidden queen loss within 6 plies 0.44% at
0 unseen attack squares -> 1.5-2.0% at 1-6; a slider sees its own rays so this
is knight hops and opened lines).

## Dec 3 — structural round (all CORPUS-fitted; see CHANGELOG.md for the schema map)
1. CHOICE: win-probability aggregation. Fit on 4677 decisive arena games (167k
   samples, plies >= 10): logit P(white wins) = 0.14 + 0.40 x lead_pawns; by phase
   the slope is 0.23 (plies 10-30), 0.36 (30-60), 0.53 (60+) => cp per logit unit
   433 / 281 / 190. Empirical: +1 pawn 65%, +2 79%, +3 88%, -3 28%. FoW is far
   more decisive per pawn than chess. decide.aggregate(wp_scale) now averages
   sigma(cp/scale) (king loss/win pinned at 0/1), applies the lam worst-case tilt
   in that space, and returns scale x logit(agg) so downstream cp thresholds
   (draw steering -300, LOSS_SCORE veto on raw values) are untouched.
   planner.wp_scale_for(ply) applies the phase factors (1.55 / 1.0 / 0.68 x 280).
   Unit test: ahead -> prefers the safe line at equal cp mean; behind -> the gamble.
2. BELIEF: opening position-frequency prior. Held-out (621 positions, plies 2-16,
   |S| 4-1536): uniform -4.535; capmark/3 -2.953 (+1.58); prior alone (a=0.1)
   -3.027 (+1.51); prior + capmark/3 -2.599 (+1.94). True position in table 62%.
   Table: 180k (ply, position) keys from 31k games, 1.4 MiB npz, blake2b-8 keys.
3. BELIEF: plausibility prior hook (opponent-view kernel eval / T2) — fit pending.
4. OPPONENT MODEL: Stockfish ghost-board reply (bot/opp_view_sf.py), beta-mixed.
   OFF by default: self-play cannot measure it (both bots fog-blind); the arena
   can. Smoke clean at beta=0.5 (~2x engine calls).
5. OPPONENT MODEL: per-opponent prior oracle test running (is a per-opponent table
   sharper than the population table when identity is known?).
A/B running: defaults (1+2) vs v11 config (wp_scale=0, opening_prior=0); metric of
interest is conversion (win | first piece), not just score.
5 (result). Fingerprinting end to end (scratchpad oppfp.py): per-opponent CSR tables
   over the population keys; posterior over 57 players updated each ply by the
   fraction of each player's games consistent with our world set; world prior =
   posterior-weighted counts. Identification top-1: 0-7% at plies 2-5, 11-25% at
   plies 6-16. Held-out log P(true): capmark/3 -2.916; + population prior -2.566;
   + fingerprint mixture -2.679 (WORSE); + oracle identity -2.253. Verdict: the
   oracle gain (+0.31 here, +0.46 earlier) is real but the opening positions do
   not carry the identity; a usable signal would need their move timing or style
   features we do not observe. REJECTED; population prior ships.

## Dec 3 — bhfup82p Bxc2 SOLVED (arena stderr): the arena box is 2.5-5x slower
The move line: rounds=1, sf calls=360 in 2830 ms (7.9 ms/call at 4000 nodes vs
3 ms on the dev box), breadth=135w/1417ms (238 us per world x move pair vs 45 us
locally; the previous move measured 58 us -> the box is also very VARIABLE, likely
sharing cores with the opponent process). Budget 6 s = 1.4 s breadth + 2.8 s for
round 1 + overhead -> round 2 (8 worlds x 44 moves ~ 2.8 s) never completed, so
the move came from ROUND 1 = the static shortlist of 6 built on one sampled world,
which did not contain Bxd7 or Rd8; Bxc2 (-446 on the true world) was the best of a
bad six. Locally the same code finishes 2-3 rounds in 6 s and never plays it.
Fixes: (1) v11 threat-aware shortlist (top-m by B_full always in round 1) - would
have put Bxd7/Rd8 in the six; (2) adaptive Stockfish node budget: EMA of engine
nodes/s scales every node budget so a depth-3 call targets ~3.5 ms wall on ANY box
(500 knps box -> ~1750 nodes, same rounds as the dev box; floor 25% of the table);
(3) breadth initial cost estimate 100 us/pair and 15% budget cap (EMA adapts).
oku9y7m7 e7g6: rounds=2 at 22k worlds (1536 scored, 8 sampled) - a close call
(values within 15 cp) decided by sampling; the belief had no mass on Bh4. Also
seen: tracker=1.8-2.0 s on 100k-capped expansions (the cap costs a third of the
budget on those moves) - a tracker-side item for Christine.

## Dec 4 — win-probability aggregation: REJECTED, and why (important for the write-up)
Split A/B, WP aggregate alone vs the v11 configuration: 3-13 (0.188); first piece
won 6/16 vs 10/16; two losses while ahead in material. The theory ("average P(win),
not cp") assumes a calibrated belief and a per-world payoff that is what it looks
like. Neither holds in FoW:
- A sampled world in which our move CAPTURES THEIR KING is +100k cp. In the cp
  mean, 1 such world in 16 adds +6250 cp - the move is played almost regardless of
  the rest. In P(win) space it adds 1/16. The cp distortion is a "hunt fog snipes"
  heuristic, and our wins ARE fog snipes (median 47 plies). The realised value of a
  hidden king attack exceeds its one-step belief mass: the fog-blind opponent does
  not see it, so the threat persists and compounds over several moves.
- A sampled world in which we LOSE the king is -100k: in cp space one such world
  forbids the move (unless all moves have one). In P(win) space a 6% belief risk is
  a 6% cost and gets accepted - but the belief under-counts hidden attackers (the
  true world often carries <5% of the mass), so "6%" is frequently 20-30%. The cp
  paranoia compensates a miscalibrated belief.
The conversion gap is real but must be addressed without touching decisive worlds:
candidates are (a) lam raised when ahead in material (risk-aversion on MATERIAL
variance only), (b) a P(win) transform applied only to |cp| < 3000 with decisive
worlds kept at +-100k. Not shipped.

## Dec 4 — whole-corpus analysis (31.5k games) + our 166 v10 games: where the material goes
Method: passes over local_games/arena_bulk + local_games/arena (scratchpad scan.py,
scan2.py, scan3.py, traj2.py, pexposure.py, analysis1-5.py); bands = players'
current Elo. Our v8-v10 replays were pulled with
`/api/games?...&player=<playerId>` (name filters return 400).
1. Anatomy: ~95% of king captures come from a HIDDEN attacker (walk_hid 32-45%:
   the loser's own move opened the line; ign_hid 51-63%: the attacker arrived
   unseen). Nobody walks into a visible attack (<1%). But ~75% of losers are
   already down >=3 when the king falls: the game is decided by MATERIAL under
   fog; the king capture is the formality. Top bots castle 88% (median ply 17),
   <1300 bots 20%, we 83%. King deaths at e1/e8: 4-5% strong vs 29% weak.
2. Top-bot signature (1900+, 10k player-games): all ten open 1.d4 (we 1.Nf3 /
   1.e4); black replies c6/c5/Nf6 (we e6/Nf6); 4.0 s/move (Knight Vision 0.3 s
   at 2062 - time is not the lever); median 90 plies; they make the first >=3
   swing 54-58% and 76% of those are VISIBLE tactics; draw 8%.
3. Conversion P(win | own first swing): 1900+ 73%, 1500-1700 52%, v10 47% (v8
   62%). Resilience P(win | their swing): 66% / 36% / 28%. Lead after the first
   swing: 1900+ +1.6 (+4 plies) -> +2.8 (+30); v10 +1.5 -> +0.5. In our lost
   games the "swing" was an even trade (lead gone next ply in 98%) and the
   bleed comes over the following 30 plies.
4. THE LEAK - net material lost per game by category (victim side, exchanges
   netted; H = attacker unseen at decision time, V = visible):
      band        H_recap  H_snipe  V_hang  total  opp.total  balance
      1500-1700     0.48     3.24    0.61    4.38    3.67      -0.72
      1900+        -1.01     1.72    0.45    1.11    3.86      +2.75
      US v10        0.40     5.49    0.69    6.67    2.35      -4.32
      US v8         0.38     2.88    0.21    3.50    4.17      +0.67
   v10 loses 5.49 pts/game to hidden snipes of N/B/R that are NOT recaptures
   (band 3.24, 1900+ 1.72); every other category sits at band level. Top bots
   get 75% of snipes against them recaptured, we 45%. v10 losses: 8.2/game.
   Band regression: ~5 score points per point of balance (~35 Elo/point).
5. Behaviour: our pieces sit on more unseen attack squares (2.38 vs 2.06 per
   piece; knights 5.05 vs 4.21) and are undefended more often (29% vs 24%);
   P(free hidden loss) per piece-position 0.59% vs 0.22% (2.7x).
6. Fit (pexposure.py, 2712 games, 752k piece-positions, K=4 plies): undefended
   knight P(hidden non-recapture loss) 0.3% at 0 unseen attack squares -> 2.2%
   (3-4) -> 5.3% (7-9) -> 8.2% (10+); defended pieces' FREE loss 5-10x lower.
   Logistic odds x1.19-1.26 per square (N/B/R), defended x0.6-0.73. Queen flat
   (already covered by QUEEN_EXPOSURE_CP). A knight sees its own knight
   squares, so its exposure is open diagonals/files + the two pawn squares.
   => PIECE_EXPOSURE_CP N/B 4, R 3 cp per unseen attack square (incl. pawn
   squares, ranks 2-7), x0.35 if defended; Python + C++ mirrored (parity
   636x2 ok); configs.piece_exposure (ft_set_piece_exposure). A/B "pexp":
   defaults vs piece_exposure=0, 16 games, local_games/pexp - PENDING. Judge
   by score AND by H_snipe net/game per side (scan3 on the replays).
7. v8 vs v12 head-to-head (arena v8 = 7396c8d in a worktree, own DLL): 7 clean
   games 4-3 v8 (v8 lost 8.0/game to snipes there, v12 2.3 - self-play does
   not reproduce the arena H_snipe gap); 10 more running, local_games/
   v8_vs_v12b (ref piece_exposure=0). Arena-adjusted: v8 perf 1602 [1422,1795]
   on 24 games, v10 1517 [1438,1590]; same 11 opponents 58% vs 54%.
8. Openings: within-player comparisons mildly favour 1.d4 (duck 72/63 vs c4;
   Fogbreakers d4 65% vs Nf3 24%); black vs d4: c6/c5 >= Nf6/d5 (Greek Gift
   c6 83%; Next c6 60% vs Nf6 47%). Candidate: 1-2 move book (1.d4; vs d4
   c6/c5; vs e4 c6). Arena-only validation.

## Dec 4 morning — piece exposure REJECTED (A/B 6-9); v8 vs v12 head-to-head; harness pitfalls
- pexp (defaults vs piece_exposure=0, 60+1, 15 valid games): cand 6-9. The term
  did what it was built to do to PLACEMENT (mean unseen attack squares per piece
  2.01 vs 2.28, knights 4.12 vs 4.88, undefended 30% vs 36%) but the cand lost
  MORE to hidden snipes (7.2 vs 4.3 pts/game) and sniped the ref's pieces at
  less than half the rate (P(hidden loss) per ref piece-position 0.78% vs 1.88%
  for cand pieces). A piece that attacks into the fog is by definition exposed:
  taxing exposure taxes our own sniping more than it saves. Default 0; code kept
  (configs.piece_exposure) for a possible defended-only or endgame-only variant.
- v8 (7396c8d worktree, kernel bot) vs v12 (SF hybrid), 17 valid games at 60+1:
  v8 10-7. White won 14/17 (self-play at 60+1 is first-mover heavy). v12's 10
  losses: in 7 it made the first swing and still ended <= -3 (median ply 92) -
  the arena conversion failure reproduces vs v8. Queen pattern: v12's queen
  grabs (QxPh / QxBh / QxNh) answered by RxQ / QxQ / NxQh (poisoned captures).
- Capture-risk fit (capturerisk.py, 3000 games, 33k captures with no VISIBLE
  attacker on the destination): P(hidden recapture) by destination exposure in
  the capturer's own observation: Q x minor 2.5% (ex 0) -> 30% (ex 8+), Q x pawn
  -> 27% with E[net] -0.65 (a losing grab on average), R x minor -> 56%, B/N x
  minor -> 63-66% (even trades the sampled worlds may show as +3). Implemented
  as a per-move penalty (v13tree bot/capture_risk.py, configs.capture_risk 0.6
  = P x capturer value x 0.8 x 0.6); A/B "crisk" running (both sides v13tree).
- Harness pitfalls: (1) a git worktree lacks the untracked third_party/stockfish
  binary -> the bot silently prints "eval: handcrafted (stockfish not found)";
  check the banner of every worktree build (tm4 was relaunched because of this).
  (2) Laptop sleep mid-game -> the side to move forfeits on time at resume;
  games with reason "Time forfeit" and < 40 plies are excluded (abstats.py).
  (3) Editing bot/ or boardeval/ in a tree with a running A/B contaminates the
  games started after the edit (each game spawns fresh processes) - develop in
  a worktree while matches run.

## Dec 4 — belief calibration BY |S| (calib2.py, 60 games, 2310 positions, live pipeline)
Hypothesis "T=1 at small |S|" is WRONG. Mean log P(true world), uniform vs T:
    |S| 2-4:   unif -0.93 | T=1 -1.25 | T=2 -0.91 | T=3 -0.83   (mass on truth 0.55 at every T)
    |S| 5-8:   unif -1.86 | T=1 -1.61 | T=3 -1.24
    |S| 9-32:  unif -2.82 | T=1 -2.92 | T=3 -2.11
    |S| >= 33: T=3 best by 0.3-1.0 nats; T=1 at or below uniform.
T=3 is right everywhere (T=5 was worse overall earlier). At |S| <= 8 the capmark
model barely beats uniform (truth gets 55% / 48%): the Sausage loss (qxuc7rqn
ply 15, |S|=4, truth = white queen on e2 after ...Nxe4, 39% mass, Qe4 was the
EV move under that belief and lost the queen) is a MODEL limit. Handoff to P1:
small-|S| positions are where a move-plausibility signal ("Qe2 attacks the
knight") would pay most; the opponent-view kernel plausibility prior adds
nothing there (full -0.83 vs raw -0.83). Planner side: nothing to tune; the
gamble was rational given the numbers it was handed.

## Dec 4 — time manager v4 REJECTED at 180+2 (0-3-1); kernel13 vs v8 bisect started
tm4 (horizon = max(12, 50 - moves played), ~5.2 s flat) vs the /16 + 7.5 s cap
manager, real 180+2 clock, both SF hybrid: cand 0-3-1. Final clocks were nearly
EQUAL in every game (57/54, 32/33, 10/14 s): a flat 5.2 s and a 7.5-s-early /
~3-s-late schedule integrate to the same total by move 40, so v4 only moved
depth from the opening to moves that never came, and lost. The v12 arena
clocks (13-37 s left after 100+ plies) are the intended full spend, not a
fault; the repetition draws were positional. Time management is NOT a lever.
kernel13 (= v12 machinery with --stockfish off) vs v8: 2-6 after 8 -> something
between v8 and v12 hurts even without Stockfish. Bisect vs v8, one knob each:
belief_temp=1 (k13_T1), breadth=0 (k13_nobreadth), opening_prior=0 +
plaus_temp=0 (k13_nopriors). Candidates not yet toggleable: K/Q exposure
terms (compiled constants), threat-aware shortlist, 3-s opening cap.

## Dec 4 — capture risk A/B: 7-3-2 (score 0.667, 12 games, both sides v13tree, piece_exposure 0)
Poisoned-capture losses (H_recap net) fell 1.75 -> 0.83 pts/game on the cand
side; pure snipes unchanged within noise (5.9 vs 4.7); the penalty fired at
>= 100 cp on 4-27 moves per game. First positive evaluator-side A/B since the
opening prior. Caveat: tested on the v12 machinery; must be re-run on whatever
base the bisect vs v8 selects before it ships.

## Dec 4 — bisect vs v8, finals (12 games each, 60+1, cand = our tree vs the real v8 worktree)
    kernel13 (v12 machinery, no SF, T=3)      4-8
    + belief_temp=1 (everything else v12)     7-5
    anchor: every post-v8 knob off (incl T=1) 5-7   (toggles cover the diff; no hidden change)
    sfgate: SF only at |S|<=16 vs kernel-only 6-2-4 (both T=3)
    SF hybrid + T=1 vs v8                     6-0 after 6 (running)
    exposure off / breadth off (T=3)          4-5-1 / 5-5 after 10 (noise)
Reading: the v8->v12 regression is the belief TEMPERATURE. T=3 maximises log
P(true world) (calibration, every |S|) but the planner does not consume a
log-loss: it samples 16 worlds and vetoes/averages over them, and a flattened
posterior spreads the sample over implausible worlds (paranoid vetoes, diluted
values). T=1 commits to the model's ranking, which is what decisions need. The
Stockfish per-world value is NOT the problem once the belief is sharp: SF+T=1
beats v8 outright and SF at small |S| beats the kernel 6-2-4. v13 = v12 with
belief_temp=1 (+ one-move book; capture risk if crisk_sfT1 confirms).
Shipping test running: sfT1_vs_v12 (24 games).

## Dec 4 — v13 decision (all W-L-D, 60+1 arena-timing harness)
    SF hybrid + T=1 vs v8            9-3   (v12 = T=3 scored 7-10 vs v8)
    SF hybrid + T=2 vs v8            8-4
    SF hybrid + T=1 vs v12 (T=3)     9-5-1 after 15 of 24 (started 1-3: poisoned captures)
    T=1 + capture risk vs v12        6-4 after 10
    capture risk on the T=1 base     5-3 after 8  (7-3-2 on the T=3 base earlier)
    kernel bisect leftovers: priors off 5-7 (keep priors), endgame terms on 2-8 (keep off),
    exposure off 6-5-1 / breadth off 6-6 (noise -> keep v12 settings)
v13 = v12 + belief_temp 1.0 + capture_risk 0.6 + one-move book (1.d4 / 1...c6,
arena-only). Everything else unchanged (SF hybrid, T.A. shortlist, breadth,
K/Q exposure, priors, adaptive budget, 7.5 s cap). Shipped toggles stay in
configs for later bisects: kq_exposure, delta_prune, opening_cap,
shortlist_threat, sf_max_worlds, piece_exposure (0).
Final (Dec 4 13:00): SF hybrid + T=1 vs v12 (T=3) 15-8-1 over 24 (0.646); capture
risk on the T=1 base 8-4; T1+crisk vs v12 8-4. v13 shipped: main 385e60c, ZIP
SHA 926b961e. Harness note: 60+1 self-play is first-mover heavy (white won 14/17
in v8-v12) and time-compressed (rounds=1 on most moves); treat 12-game results
as +-14% and only trust effects that repeat across opponents (v8 AND v12).

## Dec 4 — colour asymmetry (v12 build, 66 arena games at one field): white 70%, black 36%
Population first-move edge in balanced pairings is 55/45; our self-play 62/38.
As black we win 1.27 pts/game of material (3.61 as white), hang pieces to VISIBLE
attackers 1.30/g (0.36 as white), convert 42% (71%) and recover 30% (64%).
Belief by viewer colour (calib3, 60 games): gain over uniform at T=3 white +1.00
nats, black +0.81 (mass on truth 0.135 vs 0.111); at T=1 white +0.17, black -0.27.
The black-view belief is ~20% less informative, not broken (sampler un-flips
p[MIRROR] correctly). Not enough to explain a 34-point gap -> next: |S| and
search depth by colour, and the nature of black's hanging pieces (forks vs misses).

## Dec 5 — belief-guided world selection (the black fix)
Tracker replay of the v12 build's 66 arena games: as black the opening |S| is
~10x white's (log10 2.73 vs 1.83 over our first 10 moves; one extra unknown
opponent move all game); 35% of black moves exceed the 1536 score cap (23%
white) and 34% run capped/truncated. Above the cap score_worlds kept a UNIFORM
RANDOM 1536 -> the true world was in the planner's set with probability
1536/|S|. Fix (bot/beliefs.py score_fields + top-k, tracker.dump_fields via
ft_dump): score EVERY world from the kernel bitboards (numpy, ~0.1 s at 100k)
and keep the top-1536 by capmark log-prob (+128 random, danger world first).
Measured on 437 corpus positions with 1536 < |S| <= 20000 (topk.py):
    |S| 1.5k-4k:  P(truth kept) 0.96 vs random 0.66   (median rank of truth 101)
    |S| 4k-10k:   0.91 vs 0.26                          (124)
    |S| 10k-20k:  0.77 vs 0.11                          (221)
Same for white and black views (0.89 each). Unit test: 98% of belief mass kept
vs 12% on a 4.4k-world position. A/Bs (12 games each): topk vs random, v13+topk
vs v8, v13+topk vs the live v12 settings — running (2-1, 4-0, 4-0 early).
Dec 5 01:50: v13+topk vs v8 FINAL 11-1 (10-1 valid; one laptop-sleep forfeit).
Progression vs the same v8 tree: v12 settings 7-10 -> T=1 9-3 -> T=1 + capture
risk + book + top-k 10-1. The isolated topk-vs-random self-play test fires on
only 0-21 moves per game at 60+1 (|S| collapses fast in self-play), so its
score (5-3 valid so far) carries little information; the arena at 180+2 with
23-35% of moves above the cap is the real test.

## Dec 7 — novel-term measurements (corpus, 1500 games; scratchpad invisible.py / invisible2.py)
INVISIBLE ATTACK (our piece attacks their non-pawn piece from a square outside
their vision): n=28,550; captured next move 26.9%, of which recaptured 35%.
Seen-square attacks: n=13,464; captured 52.8%, recaptured 52% (trades). A
standing unseen attack is a mostly free piece on demand -> evaluator term
INVISIBLE_ATTACK 0.08 x value (configs.invisible_attack, default 0, A/B pending),
symmetric (also charges hidden attacks on our pieces). BAIT (our visible piece
attacked, defended only by pieces they cannot see): taken 10-15%; when the
cheapest attacker is worth >= the victim the net is +0.12 per taken bait =
+0.013 per position (negligible); when it is worth less, -2.99 per taken bait =
-0.46 per position (that is just exposure). Bait term REJECTED. Tracker
truth-loss measurement (truthloss.py) running.

## Dec 7 — the tracker LOSES THE TRUTH (truthloss.py, 70 arena games of the v12 build)
Membership test of the true board in the exact tracker's set at every one of our
moves (vectorised over ft_dump): true world ABSENT on 10.2% of moves as white and
18.3% as black (14% / 19% on moves with |S| >= 1536); 36% of white games and 54%
of black games have at least one such move. On those moves every sampled world
is fiction, so no amount of search or evaluation helps. Cause: the uniform cap
(100k) and time-truncated expansions drop worlds blindly. Harrison's branch
origin/tracker-weighted-cap (Dec 3, unmerged) implements the fix: ft_set_prior
feeds the capmark marginals to the C++ cap (top keep_top=0.7 by likelihood +
uniform rest; likeliest parents expanded first when time-truncated); his
measurement on v4+ games: truth-in-S 92% -> 97%. Merging it into v15 and
re-measuring with truthloss.py is the next step; expected to be the largest
single gain available (it attacks the black deficit at its root).
v15 measurement (truthloss_v15.py, same 70 arena games, prior OFF vs ON, Harrison's
likelihood-ordered cap merged, keep_top 0.7, prior fed when |S| >= 5000):
    white: true world absent 10.4% of moves -> 0.8%   (games with any absence 33% -> 6%)
    black: 14.9% -> 6.5%                               (51% -> 30%)
and the ON run was faster (267 s vs 308 s: likely parents expanded first). This is
the largest measured belief improvement of the project. v15 = v14 + merge
(worktree scratchpad/v15 commit 5abfc50); ZIP SHA 5591e466baf5155dfb79dcc889735b60200ac0a125e42fe59c6416cf3a58a026.
A/Bs running: tprior (on vs off, self-play), tprior_vs_v8.
Invisible-attack term REJECTED: self-play on vs off 5-7 (final), v14+term vs v8
7-5 against v14's 10-1 without it. The corpus edge of unseen attacks is real but
the bot already captures what the search sees; rewarding the standing option
pushes pieces forward into exposure. Default stays 0 (configs.invisible_attack).
CORRECTION (Dec 7 13:00): the 'worlds=' stderr field is the SCORED subset (<=1536);
S_after is the tracker size. Recounted: the cap prior triggered (S_after >= 5000)
on 15.3% of moves in the tprior self-play match, so that match IS informative:
prior on vs off 4-8 (12 games; p~0.19 under 50/50). v15 vs v8 9-3 (v14 10-1).
Arena-replay truth retention strongly positive, self-play mildly negative ->
running tprior2 (24 games, 60+1) and tprior180 (12 games, 180+2) before deciding.
Hypothesis if negative: top-k scoring + prior-ordered cap double-concentrate on
the model's beliefs (keep_top 0.7 leaves only 30% diversity); try keep_top 0.5.

## Dec 7 afternoon — v14 arena autopsies (50 games, 32-18): WHERE the material goes now
Scripts: scratchpad v14kill.py (king-loss decision), snipeautopsy.py (every hidden capture of
our pieces), killtrace.py (truth-in-S trace per lost game, prior off/on), leaktable.py,
ourprofile14.py. Replays: local_games/arena (all 956 of our games now downloaded).
Profile: v14 makes the first material swing in only 40% of games (v10 63%, v11 49%) but
converts 65% (44-47%) and recovers 62% (28-38%); castles 78%; final clock 71 s unused
(opponents 100-110 s: time is not the gap). Black 15-10 (60%) vs 34% for v11.
Leak table (net pawns/game, our side): H_snipe 4.30 (v11 4.70; band 3.24; 1900+ 1.72),
H_recap 0.88, V_hang 0.94, total 6.12; taken from opponents 4.42 (v11 2.53); balance
-1.70 (v11 -4.00). Hidden snipes of non-pawn pieces remain THE leak; vs 1600+ opponents 7
of 14 losses include a hidden capture of our QUEEN.
Snipe autopsy, 63 real losses (net >= 3, promotions excluded) at OUR decision just before:
                      n   truth NOT in S   <2% mass on sniper   2-20%   >=20%   median mass   we moved INTO it
  all                 63      22%                 8               17      24       17.9%          76%
  in LOST games       33      39%                 6                8       6        6.8%          79%
  in WON games        30       3%                 2                9      18       47.7%          73%
  queens (net>=5)     18      11%                 0                7       9       33.8%         100%
In lost games the dominant cause is the TRACKER (true world absent from S: 39%), then the
belief (<2% mass: 18%); knowingly accepted big risks are 18%. In won games the >=20%-mass
losses are the snipe hunt working (sacrifices that paid). King-loss decisions (18): truth
absent 8/18 (4 of them with |S| = 1-3, i.e. a wrong, fully collapsed set), <2% mass 3,
>=2% mass 7 (mostly no safe move left; median material at the decision -12).
Truth-in-S trace over the 18 lost games (813 of our moves), tracker prior OFF vs ON:
  OFF 17.6% of moves absent, truth at the final decision 10/18; every loss happened at a
  100k-cap event. ON keep_top 0.7: 3.7%, 14/18; 0.85: 3.1%, 15/18; 0.5: 1.4%, 16/18;
  0.3: 4.3%, 14/18. 6m6fzhkz got WORSE at 0.7/0.85 (8 -> 20 absent moves: the model
  ranked the truth low and the 70% head dropped it) and is fixed at 0.5 (1).
  -> configs.tracker_keep_top = 0.5 (new knob, passed to tracker.set_prior).
Self-play, all valid games: prior on vs off 4-8, 11-12 (24-game), 180+2 4-4-1 (10 of 12)
= 19-24-1, a wash (the prior fires on 15% of self-play moves; both bots are us). The arena
replays are the evidence: v15 ships on them and is judged by arena performance rating.
Corpus, fog piece values (piecevalues.py, 255k positions, result ~ material by type): in
pawns N 3.3 / B 3.6 / R 5.3 / Q 8.6 overall; 1600+ vs 1600+: N 2.7 / B 3.0 / R 4.6 / Q 8.0;
after ply 60: N 2.8 / B 2.9 / R 4.4 / Q 7.2. Pawns are worth MORE under fog, especially late
(hidden promotion threats). Direct: +N 88%, +B 87%, +R 94.5%, +Q 98.3%, +P 66.7%; N vs B 47%.
Vision: at equal material, seeing more squares than the opponent is 60% (+5..+11) vs 48%
(-4..0) vs 33% (<= -10); in the regression one square of vision ~ 0.1-0.14 pawn.
Residual fit (result ~ Stockfish eval of the true board + fog features) running
(residualfit.py); it decides whether vision deserves a term on top of the engine.
keep_top on the SAME 70 v11-build games (truthloss_v15.py, ONLY_ON): 0.7 W 0.6% / B 4.8%
(games with any absence 3% / 23%), 0.5 0.7% / 7.8% (3% / 26%), 0.3 1.0% / 5.7% (6% / 28%).
The 18 lost v14 games favour 0.5 (one game), the 70-game set favours 0.7 (black); pooled
over ~3600 moves 0.7 is best (3.1% absent vs 3.9%) -> tracker_keep_top stays 0.7; knob kept.
v15 ZIP rebuilt: SHA 7b390b2dcaca5448e2ab6b9fb537549da623691b9177e5247d3e90e4e77a5ae9.
Stockfish residual fit (residualfit.py, 46k positions of 1500+ vs 1500+ games, SF depth 3 on the
true board): our fog-term bundle carries weight 1.0x relative to SF cp (correctly scaled overall;
by phase -0.6 / +0.1 / +1.0 for plies 20-40 / 40-70 / 70+). Vision difference (squares we see minus
squares they see) keeps ~0.075 pawn per square on top of SF (0.037 near equality, 0.054 / 0.062 /
0.126 by phase); at |SF| <= 50 cp, P(white wins) 41% (vis <= -6) -> 51.5% (vis >= +6). Pawn count
difference beyond SF: +0.55 pawn per pawn overall, -0.06 / +0.17 / +0.50 by phase (late pawns are
worth ~1.5 pawns under fog: hidden promotion threats). Candidate terms: VISION_CP ~5/square,
PAWN_FOG_CP ~40 x endgame phase; not yet built (user hold, Dec 7 evening).
Opponent-view Stockfish reply model (opp_view_beta 0.3) A/B vs default: 1-11 -> REJECTED. It
doubles engine calls; the candidate hit rounds=0 on 7-8 moves per game (ref 1-2) at 60+1.
Piece exposure retest on the v15 base (both sides main, 60+1): 6-6 (was 6-9 on v12). Neutral -> stays off.

## Dec 7 evening — joint residual fit, parked worlds, v16 worktree (scratchpad/v16)
JOINT RESIDUAL FIT (residualfit_joint.py; 46k positions from 6000 decisive 1500+ vs 1500+ games,
plies >= 20 every 10, Stockfish 19 depth 3 on the TRUE board, castling/ep cleared, invalid
positions skipped; logistic regression result ~ sf_cp + white-minus-black feature diffs; cp per
unit = coef/coef_sf x 100; standard errors from the Hessian, within-game correlation ignored):
    key piece inside enemy vision   -33 cp (z -7)    we charge 8     -> knob seen_key (A/B x4)
    king exposure / unseen square   -12..-14 (z -8)  we charge 12    -> validated
    hidden attacker on own king     -78 (z -2)       we charge 40    -> rare; leave
    queen exposure / unseen square  +13 (z +5)       we charge -6    -> SIGN CONFLICT with the
        mechanism-level fit (hidden queen loss 0.44% -> 1.5-2% by exposure). Active queens belong
        to winning sides; the game-level regression cannot separate that. Not flipped; knob
        queen_exposure for the x2 A/B the user asked for.
    vision diff / square            +8 (z +12)       new             -> VISION_CP 7 (knob vision_term)
        by phase +4 / +5 / +11 (plies 20-40 / 40-70 / 70+); at |SF| <= 50 cp P(win) 41% -> 51.5%
        across vision -6 .. +6.
    pawn beyond engine value        -19 + 92 x phase (phase = 1 - non-pawn material / start)
        by phase -8 / +15 / +54 cp  -> PAWN_FOG_CP 60 x phase (knob pawn_fog)
    pawns in the enemy half         -8 (z -1.7)      -> no
Caveats: observational (stronger players have more vision AND win), depth 3 is shallow (vision may
proxy for tactics a deeper search would see), positions within a game are correlated. The A/Bs
decide; the fit sets the magnitudes. Python + C++ mirrored, parity 800/800 with every knob on.
PARKED WORLDS (item 1, tracker/cpp/fowtrack.cpp Tracker::park_tail / advance_parked): the tail of
every cap cut is kept in a side group at its history position (<= 2 groups of <= 100k, half the
prior-ordered head of the tail + half uniform); each update spends up to 80% of the tracker budget's
leftover advancing the oldest group through the events it has not seen (our move, filter, expand
with a plain cut), and a caught-up group merges into S (dedup) when S has room (|S| + group <= cap
or |S| < cap/2); groups lagging > 16 events are dropped. ft_set_park / ft_park_stats; configs.tracker_park.
    18 lost v14 games, 813 moves, truth ABSENT:  prior off 17.6%  |  prior 0.7 3.7%  |  prior 0.7 + park 1.5%
    truth at the losing decision 10/18 -> 14/18 -> 14/18; 6m6fzhkz 8 -> 20 -> 1 absent moves.
    Remaining failures sit at |S| = 100k saturation with the group waiting (live set full).
    Cost (4 heavy games, 362 updates, machine loaded): mean update 132 -> 241 ms, p90 116 -> 1347 ms,
    total 48 -> 87 s per 4 games; that is planner time. A/B at 180+2 queued (park180).
A/Bs running from the v16 tree (cand knob on vs same tree off, 12 games each): vision, pawnfog,
seen4; queued: qexp2 (queen_exposure 2), park180 (tracker_park 100k at 180+2).

## Dec 7 night — v15 live (2-3-1 after 6), the three losses, and two planner fixes
v15's tracker held the truth: killtrace (prior on) absent moves 0 / 7 / 0 in the three losses
(prior off: 1 / 26 / 0). The losses are planner decisions with the truth in hand:
- fd1n9pis (duck 2034, W) ply 28 Bc5 into a queen on e7 present in all 14 worlds: the planner's
  mean for Bc5 was +8367 because the black king's square was uncertain and in 1-2 of 14 sampled
  worlds it stood on c5 (Bxc5 = +100k). Snipe-hunt distortion -> win_cap (v17 worktree,
  decide.aggregate clips world values at +win_cap before the mean; unit: 6864 -> -171, the quiet
  move wins). A/B wincap running.
- k6lvabhg (Tiger 1526, W) ply 34 Qa3 into a bishop on e7. The user's private stderr: worlds=489
  scored=489 rounds=3 5168 ms allowed=45/46 - a healthy bot. Locally the planner ranks Qa3 31st-42nd
  under five seeds and two budgets and never plays it; the full belief (capmark/T + plausibility)
  puts 0.995 on the e7 bishop; explain shows every sampled world answers e7a3 (-1590). Unexplained
  outlier of the sampled-world pipeline; the robust answer is a sample-independent check ->
  hang_risk (v18 worktree, bot/hang_risk.py): expected loss of a quiet move's piece to a hidden
  attacker over the top-512 scored worlds. Qa3 gets 895 cp; cost 18-45 ms. A/B hangrisk running.
  Also: Rd1 two plies later (autopsy flagged 100% mass) was a successful trap (Qxd1 Nxd1 won Q for R).
- i2651i30 (duck, B) ply 37 d8a5 at |S| = 100k, rounds=1: time-starved at the cap (the prior kept
  the truth on 29 of 36 moves where the old cap lost 26). hang_risk 2 cp there (sniper not in the
  scored 1536): a top-k / cap-size problem, not a pricing one.
Autopsy caveat found tonight: the 'mass on the sniper' in snipeautopsy.py is capmark-only (no
plausibility prior); the bot's full weights agreed in the cases checked (0.994 vs 0.995).

## Dec 8 — WHY "IMPROVEMENTS" LOOK WORSE: the v15 investigation (user: "lock in")
Question: v15 (tracker prior) went 8-10-2 in 20 arena games after v14's 38-24; perf 1481 vs 1710.
Five hypotheses, all tested:
1. Code: the v14 and v15 ZIP trees differ only in the prior (fowtrack.cpp, cpp_tracker.py,
   beliefs.log_marginals, entry hook, configs) and the invisible-attack term, which is guarded by a
   0.0 scale in Python and C++ (inert). Nothing else moved.
2. Field: 5 of v15's 8 opponents (duck 2050, In Pawn Sight 1787, TUM 1693, Tiger 1491, Beyond
   Visibility 1381) never played v14. Opponent versions did not change for the shared ones.
3. Time: prior ON is faster, not slower (v15 black games, 789 updates: total 21.8 s vs 26.6 s;
   set_prior 4.7 ms per call, 114 calls).
4. Sniper representation (the mechanism I feared: a model-ordered cap keeps model-likely worlds, the
   snipers stand where the model does not expect them): snipeautopsy2.py on the SAME 20 v15 games
   with the prior OFF vs ON gives IDENTICAL numbers - 38 real hidden losses, mass on the sniper
   median 27.9% / mean 45.9% both, truth in top-k 89% both, <2% mass 21% both; scored-set diversity
   (entropy 5.28 vs 5.32, distinct placements 45.7 vs 45.3) unchanged. The prior only acts in the 4
   games that hit the 100k cap, and there it kept the truth (absent moves 17 -> 3 in i2651i30).
   The prior did not cause the snipes. REJECTED.
5. Noise + regression to the mean: expected score under the Elo model (our rating before each game
   vs the opponent's current rating) against actual, over 20-game windows:
       v14 last 20:  actual 11.0 vs expected 7.0  -> +4.0 games (a hot streak, ~1.8 SE)
       v15 first 20: actual  9.0 vs expected 10.6 -> -1.6 games (0.7 SE)
   Elo: v14 +29 over its last 20 games, v15 -11 over 20. The "drop" is v14's streak ending.
   The same table for every switch since v8 (actual - expected, prev last 20 | new first 20):
       v8->v9 +3.3 | -1.3 (v9 genuinely bad)     v9->v10 -1.3 | +2.9     v10->v11 +1.0 | +3.5
       v11->v12 -1.4 | +1.1 (arena v12 = our v13 was NOT worse; reverted on raw W-L)
       v12->v13 -0.1 | -2.1 (Harrison's bot: real)   v13->v14 -2.1 | +5.2 (hot start)
       v14->v15 +4.0 | -1.6
   Pattern: we upload after a hot window and judge the next version against it, on raw W-L, over
   20 games, against a field that has climbed with our rating. Two of the three "regressions"
   (arena v12, v15) were not regressions. v9 and Harrison's v13 were.
Verdict: v15 is not measurably worse than v14; the revert to v14 (made at 20 games) was defensible
risk management but is not supported by the data. RULE going forward: judge a version only at 40+
games, by actual - expected under the Elo model and by colour split, never by raw W-L or by
comparison with the previous version's last window.
Side finding: bot/replay_debug.py does not apply the tracker prior (entry.py does), so every
replay_debug run reproduces the v14 tracker; irrelevant for the k6lvabhg Qa3 outlier (|S| = 489,
no cap event, identical set) but worth fixing before using it on v15+ positions at |S| >= 5000.
Control (v14's 62 games, prior OFF as played vs ON replayed), 76 real hidden-snipe decisions: truth in S
80% -> 97% (lost games 64% -> 95%), truth in top-k 79% -> 93%, sniper mass median 10.2% -> 14.5%,
<2%-mass snipes 22% -> 16%. The prior widens sniper awareness. Guard-mode hang risk A/B: 6-6 (fired
~15 moves per game-side even at P >= 0.9 and >= 250 cp) -> off; the Qa3 outlier stays a one-off.

Dec 7 late evening — v16 decided and built (main after the v17 merge, 5ecd7b6).
Win cap, third match, the arena's 180+2 clock, 12 games: 9-3 (W 5-1, B 4-2). With the two 60+1
matches (6-5 valid, 7-5): 22-13 over 35 valid games (0.63). The mechanism is verified on the duck loss
(fd1n9pis Bc5: +8367 -> -171 with the cap) and the self-play sign is the same at both clocks.
SHIPS at 1500 (configs.win_cap). The king-loss veto and the lam worst-case term are untouched: the
cap only clips the upside of a sampled king-capture world inside the mean.
Parked worlds (tracker side tier for the cap's discards): 180+2 A/B 5-5-1 valid, 5-6-1 raw with one sleep forfeit (neutral, as expected:
self-play rarely hits the 100k cap). Arena-replay evidence instead (timing_park.py, 12 v14/v15
games, 777 updates, prior on in both arms): truth absent on our moves 22/388 (5.7%) -> 1/388
(0.3%); tracker time mean 42 -> 105 ms per update, p90 18 -> 107 ms, p99 1.06 -> 1.68 s, max 1.49 ->
1.86 s; 14 of 777 updates ran past the 1.5 s tracker budget (none before), by at most 0.4 s; total
tracker time +4 s per game at a 180 s clock. The cost lands exactly on the capped positions, which
are the time-starved ones (i2651i30), so if the arena v16 games show rounds=1 on 100k positions
more often than v15 did, set tracker_park 0 first. SHIPS at 100000 (configs.tracker_park).
Arena, Dec 7 evening (EST), the switch-back read with the Elo model (our rating before each game,
opponents' current ratings): v15 over its 26 games 10-14-2, W 7-6, B 3-8-2, avg opp 1536,
expected 13.6 points, actual 11.0 (-2.6, 1.0 SE). v14 re-activated afterwards: 1-7-1 over 9,
W 0-4-1, B 1-3, avg opp 1671, expected 2.9, actual 1.5 (-1.4, 0.9 SE). v14's first 62 games were
+12.1 over expectation (+3.1 SE; the rating was catching up from 1459). So the same bot that went
61% before v15 is 17% after it: the field we are being paired with has changed (v14-after avg opp
1671), and 20-game windows are noise. The judging rule stands.
The seven Dec 7 candidates, where they ended up: (1) parked worlds SHIPS (retention), (2) belief
calibration on the sniper set NOT STARTED, (3) win cap SHIPS, (4) queen exposure x2 6-5-1 OFF,
(5) fog pawn term 6-6 OFF, (6) vision term 5-6-1 OFF, (7) deeper book NOT STARTED. Extras: seen key
x4 11-12-1 OFF, opp-view engine model 1-11 OFF, hang risk 4-8 and guard 6-6 OFF, piece exposure
retest 6-6 OFF, invisible attack 5-7 OFF. Of the four residual-fit terms none moved self-play; the
fit measures what correlates with winning on the true board, the planner needs what changes a
decision for the better under the bot's own uncertainty, and those are different things.
v16 ZIP (built from main): SHA f4246cee7a31a4465909355c07c411f01c399d0511f6ca2dc7c2f89677014caa before
the stderr marker was added; see version_updates/v16.md for the final SHA.
Final v16 ZIP (with the startup marker '[bot] cfg: tracker_prior=1.0 keep_top=0.7 tracker_park=100000 win_cap=1500'): SHA ef62143137678fa4b28fc88c44e98541e0bcf753c89400abd453389950cd3b6a.
Correction: two config comments tidied after that build (no behaviour change); the FINAL v16 ZIP SHA is 8042c222fe2d78926c48b61b7acc51745cefc27aa873bf9dabb7234f4dc2bf94.
Packaging audit: belief/download.py and belief/filter_strong.py (Harrison's corpus tooling, not imported by the bot) carry the private arena base URL and had shipped in every ZIP since the belief package was staged; make_submission.py now skips them. FINAL v16 ZIP SHA 2152ae7b12e87f1353f5b5ac71b1ba0ac990f7e5fa09b604006e3fd37dbfd107.

Dec 7 night — "are you sure the v15 drop is noise?" (user). Two more tests.
(1) Arena numbers with proper errors (ourgames_dec7b.json, lb_dec7b.json): performance rating v14
before v15 1655 +- 45 (62 g), v15 1482 +- 69 (26 g), v14 after the revert 1391 +- 155 (9 g).
v14-before minus v15 = +173 +- 83 Elo (2.1 SE): as a number the gap is real-ish, not nothing.
But v15 minus v14-after = +91 +- 170 (0.5 SE): in the same window the old build did no better.
The actual-minus-expected comparison (+3.4 SE) is inflated by rating lag: v14-before played while
our rating climbed 1459 -> 1555, so its expectation was understated for 60 games. Common
opponents: only 4 (8 games), diff -0.125/game, uninformative; 18 of v15's 26 games were against
opponents v14 never met (avg 1587). v15 as black vs 1500+: 0/6, but those six averaged ~1740
(duck 2057, In Pawn Sight 1791, Magnus 1735, TUM 1705, ResBot 1617, smusebots 1530); P(0/6) at
the Elo-expected 0.25 is 0.18. Self-play prior on vs off pooled 21-24-1 (0.467) has the same
sign, weakly. Verdict from the arena alone: a real regression up to ~100 Elo is neither shown
nor excluded at 26 + 9 games.
(2) Decision-level test (scratchpad prior_decisions.py): two trackers in lock-step on 16 of our
v14/v15 arena games, prior OFF vs ON (keep_top 0.7, no parking), one shared weighter; at every
move of ours with |S| >= 5000 where the two world sets differ (60 of 108 prior-active moves), the
full v16 planner (Stockfish hybrid, same seed, 2.5 s) ran on each set and both chosen moves were
judged on the TRUE board by Stockfish (0.6 s; king capture / king loss scored +-10000). The prior
changed the decision on 29 of 60 (48%). Judge, on minus off, clipped +-1500: mean +22 cp, median
+10; on better by >100 cp 3 times, off better by >100 cp 0 times, 26 within 100; no immediate king
loss or king capture on either side; truth in S 33/60 -> 59/60; rounds completed 1.35 -> 1.40.
Against the move actually played: off +1, on +13. By colour: white 16 positions (7 changed, -4 cp),
black 44 (22 changed, +31 cp).
Conclusion: where the prior fires, it changes about half the decisions and those changes are
neutral to slightly better on the true board, never clearly worse. The v15 code is not the cause
of the arena gap; the gap is the field + pairing change (v14-after 1-7-1) and 26-game noise. A
sub-100-Elo real effect of SOMETHING in v15 cannot be excluded from arena data, but no channel
for it has survived four tests (snipe exposure, sniper mass, truth retention, decision quality).

Dec 7-8 night — five-lane improvement sweep (scratchpad/lanes/lane_A..E.md), parent verification.
Verified by independent recount: Lane D clock profile (3453 moves: 2.2/7.0/6.9/6.5/6.1/5.0 s per
move by ply decade, 39% of moves at the 7.5 s cap, end clock mean 68 / median 55 s) - exact match.
Lane C book table: 59 entries, k=2..10, first node 1...c5 edge +0.046 over the B1 node mean, n=1420,
9 players; corpus lines c5 0.685 / c6 0.638 / d5 0.587 raw score among 1800+ movers. Lane E win-cap
saturation reproduced with decide.aggregate (lam 0.2): at win_cap 1500 'quiet +1800 everywhere'
1560 = 'king capture in 9/16 worlds' 1560 < 'progress +2200' 1640; at win_cap 4000 the order is
1800 / 2790 / 2200 and the fd1n9pis shape still loses (-85); terminal-only clip (>= 50000 -> 2500)
gives 1800 / 2115 / 2200, fd1n9pis -160. Lanes A and E, same calibration file (recapcal.jsonl, 458
N/B/R/Q captures of ours in 97 games): realised hidden-recapture rate by the bot's OWN belief mass
that the landing square is attacked: < 10% mass -> 6% (n=196); 10-30% -> 57% (35); 30-50% -> 65%;
50-70% -> 60%; 70-90% -> 74%; >= 90% -> 65-77% (167). The live capture_risk proxy averages 68-106
cp in EVERY bucket: it carries no information about realised risk; the belief does, and under-states
small-but-nonzero danger (said 10-30%, happened 57%). Queen captures 110: 33 poisoned (hidden
recapture, net <= -2); exact-mass penalty >= 150 cp catches 25/33 and taxes 11/77 clean, the
live proxy catches 0/33. This is the single best-supported finding of the sweep (two lanes, one
file, recounted).
