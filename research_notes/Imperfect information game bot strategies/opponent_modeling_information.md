# Opponent Modeling/Exploitation, Information Gathering/Denial, and Safety Heuristics in Imperfect-Information Game Bots

Scope note: primary sources were read in full text where possible (Parker/Nau/Subrahmanian 2010 JAIR-style paper, Obscuro/ICLR 2026 paper, Penumbra/DSMCP NeurIPS 2021 paper, NeurIPS 2022 RBC tournament report, StrangeFish2 source code, DeepNash Science paper + supplement, Johanson & Bowling DBR AISTATS 2009, Jeary & Turrini 2023 safe exploitation, SPARTA AAAI 2020). StarCraft, POMCP-VoI and some poker items come from abstracts only and are flagged.

## 1. Opponent modeling and exploitation: when it works, when it backfires, safe-exploitation methods

### Takeaway
Across Kriegspiel, RBC and poker, the evidence says: (a) a *fully* pessimistic "opponent knows everything and picks the worst state for me" model under-performs, but (b) modeling the opponent as *weaker or less informed than it is* is the more expensive mistake. Exploitation pays off only to the extent the model is accurate where it is applied. The robust middle ground is "assume a competent opponent, temper the worst case": a model trained on strong play, a blend of mean and min over worlds, or a confidence-weighted (per-infoset) mix of model and equilibrium. Obscuro, the only superhuman FoW-chess agent, does not use a naive-opponent model. It reasons about the opponent's own information set within an equilibrium computation, and it falls back to "opponent has perfect information" for states it has not modeled.

### Cited Findings

**Kriegspiel: overconfident vs paranoid (Parker, Nau, Subrahmanian)**
- Definitions matter. "Paranoid" = the opponent always makes the move worst for us, which amounts to assuming the opponent knows the true history *and* that the true history is the worst one in our information set (minimax over every history in the set). "Overconfident" = the opponent moves uniformly at random. — [Parker, Nau, Subrahmanian 2010 (extended version)](https://www.cs.umd.edu/~nau/papers/parker2010paranoia.pdf)
- Kriegspiel head-to-head (500 games, ICC rules, 30 s/move, scores on a −1..+1 scale, positive = overconfident wins): overconfident beat paranoid in all 9 depth pairings, from +0.084 (d1 vs d1) to +0.278 (OC d3 vs PAR d2). — [Parker et al. 2010, Table 1](https://www.cs.umd.edu/~nau/papers/parker2010paranoia.pdf)
- Against the earlier HS kriegspiel algorithm, with 95% CIs: paranoid scored −0.066±0.02 / +0.032±0.035 / +0.024±0.038 at depths 1/2/3, and overconfident scored +0.194±0.038 / +0.122±0.04 / +0.012±0.042. Depth 3 was inconclusive, attributed to small samples (about 67 histories sampled per info set at d3, versus 321 at d2 and 1683 at d1). — [Parker et al. 2010, Table 2](https://www.cs.umd.edu/~nau/papers/parker2010paranoia.pdf)
- Why paranoid fails, per the authors: (i) a non-omniscient opponent may lack the information to find the "perfect" punishing move; (ii) against imperfect players, paranoid gives up winnable games. If move m wins in thousands of histories but loses in one, and another move admits no losses, m is never chosen. (iii) With large information sets, nearly every move has some losing history, so all moves look equally terrible and paranoid play degenerates toward random. They note that *statistical sampling* of the info set softens this effect and "would actually improve the paranoid player's play." — [Parker et al. 2010, Sec. 4](https://www.cs.umd.edu/~nau/papers/parker2010paranoia.pdf)
- In synthetic hidden-move games and kalah, overconfidence's advantage grows as the hidden fraction of moves grows. Paranoia won only at low hidden factors (kalah, branching factor 2, hidden factor 0.2 or 0.4) and tied at hidden factor 0 (full information). The authors also built small games where paranoid beats overconfident, and both models' performance "depended greatly on how well each matched the opponent's actual behavior." — [Parker et al. 2010](https://www.cs.umd.edu/~nau/papers/parker2010paranoia.pdf); [AAAI 2006 version](https://cdn.aaai.org/AAAI/2006/AAAI06-164.pdf)
- Their kriegspiel evaluation function was deliberately "developed to reward conservative kriegspiel play, as our experience suggests such play is generally better" (features: position, material, protection, threats). So the winning "overconfident" bot was optimistic in search but conservative in its static evaluation. — [Parker et al. 2010, Sec. 5.2](https://www.cs.umd.edu/~nau/papers/parker2010paranoia.pdf)

**RBC: Penumbra (2020 RBC champion), opponent-specific modeling, caution and paranoia**
- Penumbra (DSMCP) seeks a best response to predicted opponents rather than an equilibrium. It trained opponent-specific network "headsets" because opponent names were revealed at game start. The authors warn that "opponents were free to change their strategies at any point, so attempting to exploit others could backfire." — [Clark 2021, DSMCP/Penumbra](https://www.arxiv.org/pdf/2110.01810)
- Key result on model accuracy vs strength: playing StockyInference, Penumbra did *best* when it did not recognize the opponent (generic model trained on all games). StockyInference's Elo against Penumbra was 1474 when unrecognized, 1500 when correctly modeled as itself, 1512 when modeled as "Genetic", 1528 as StrangeFish, and 1610 when modeled as the weak bot Trout (higher = worse for Penumbra). The authors conclude: "in this case, modeling the opponent with a stronger policy outperformed modeling it more accurately." Mis-modeling the opponent as a weak bot cost about 110–136 Elo. — [Clark 2021, Table 2](https://www.arxiv.org/pdf/2110.01810)
- Caution/paranoia grid search (Elo ±19). "Caution" κ = the fraction of playouts in which the opponent gets near-perfect information (an approximate infostate of ≤4 states that always contains the truth). "Paranoia" φ = the weight on the minimum playout value in UCT selection, explicitly "akin to" Parker et al. Results: 0% paranoia gave 1711/1714/1707/1702 for caution 0/10/20/30%. The best cell was 10% paranoia + 20% caution at 1726. 20–30% paranoia lowered Elo to 1666–1700. Mild extra pessimism is roughly neutral to slightly positive; heavy paranoia hurts. — [Clark 2021, Table 3](https://www.arxiv.org/pdf/2110.01810)

**RBC NeurIPS 2022: opponent-specific play and non-transitivity**
- The winner StrangeFish2 (Elo 1762; 905-105-10) did **not** use opponent-specific models according to the organizers' feature table. Fianchetto (2nd, 1644) used opponent-specific weights that put "increased weight to defensive sensing and moving to detect opponent attacking moves that have been given a low probability," prioritizing more defensive play against more aggressive opponents. — [Gardner et al. 2023, NeurIPS 2022 RBC report](https://proceedings.mlr.press/v220/gardner23a/gardner23a.pdf)
- The organizers observed a rock-paper-scissors cycle among bots 2–4 (Fianchetto > Kevin > Châteaux > Fianchetto). They describe it as illustrating "the exploitability one can have in a seemingly strong algorithm by an adaptive opponent," and say adapting to an opponent "is also, of course, a risk as it opens one up to potential exploitability." — [Gardner et al. 2023](https://proceedings.mlr.press/v220/gardner23a/gardner23a.pdf)
- uccchess (classifies the opponent into 1 of 20 classes, each with its own network) finished 14th of 15 (Elo 1025), below the trout baseline. This is evidence that heavy opponent-class modeling without a strong base engine does not pay. — [Gardner et al. 2023, Tables 1–3](https://proceedings.mlr.press/v220/gardner23a/gardner23a.pdf)
- StrangeFish2's code holds hard-coded opponent-specific tweaks only for baseline bots. Against random/attacker it sets uniform board weights, `reward_attacker=2000` and lower search depth; against trout it raises the aggression and hanging-material terms. — [StrangeFish2 source, strangefish_strategy.py](https://github.com/ginoperrotta/reconchess-strangefish2)

**FoW chess: Obscuro (superhuman; Zhang & Sandholm, ICLR 2026)**
- Results: 85.1% (+834 =33 −133) over 1,000 games vs the prior SOTA (ZS21). 97% (+97 =0 −3) vs humans rated 1450–2006 at 3+2. 80% (+16 =0 −4, +241 Elo, p=0.0118) vs the #1 chess.com FoW player (rated 2318). Ran on a 6-core desktop. — [Zhang & Sandholm 2025/ICLR 2026](https://arxiv.org/pdf/2506.01242v2)
- Its approach explicitly rejects pure pessimism: KLUSS "enables the agent to reason about the opponent's information in a more powerful way than assuming something pessimistic, such as the opponent having perfect information [Parker et al. 2005, Russell and Wolfe 2005]. This allows behavior such as bluffing." — [Zhang & Sandholm](https://arxiv.org/pdf/2506.01242v2)
- But its *default* for newly sampled states with no prior computation is pessimistic: "the opponent is assumed to have perfect information, and the alternate value is set to min{ṽ(h), v*}" (Stockfish eval vs the previous expected value). — [Zhang & Sandholm, App. C.1](https://arxiv.org/pdf/2506.01242v2)
- Safe-vs-optimistic switching. Obscuro builds both a Maxmargin gadget (pessimistic: the opponent picks the worst infoset) and a Resolve gadget (roughly uniform over opponent infosets). It uses Maxmargin when the current strategy is "safe" and Resolve otherwise, and can switch mid-search. For Resolve it weights opponent infosets by "an even mixture of a uniformly random distribution and the distribution of infosets generated from the opponent strategy in the blueprint," which they describe as "more optimistic." Turning that 50/50 weighting off (back to uniform) cost 53.3% (+4595 =1478 −3927, 10,000 games). — [Zhang & Sandholm, Sec. 4.1, App. C.3](https://arxiv.org/pdf/2506.01242v2)
- Knowledge-limited reasoning about what the opponent knows was worth a lot. Turning KLUSS off (freezing strategies at opponent infosets not touching ours) cost 58.0% (+532 =96 −372). — [Zhang & Sandholm, Sec. 4.1](https://arxiv.org/pdf/2506.01242v2)
- The paper notes that KLSS/KLUSS lack worst-case safety guarantees, while "safe KLSS" (Liu et al. 2023) "significantly decreases the power and value of subgame solving." So Obscuro trades guarantees for strength. — [Zhang & Sandholm, App. C](https://arxiv.org/pdf/2506.01242v2)

**Poker theory: safe exploitation, RNR, DBR**
- Restricted Nash response (RNR): the opponent is forced to follow the model with probability p and plays freely otherwise. p=0 gives Nash, p=1 gives a best response, and intermediate p yields ε-safe best responses *if the model is correct*. — [Johanson & Bowling 2009, DBR](https://proceedings.mlr.press/v5/johanson09a/johanson09a.pdf)
- RNR failure modes measured in Limit Hold'em (exploitation vs exploitability curves in mb/g):
  - Overfitting: as p rises, counter-strategies "begin to do markedly worse against the actual" opponent than against its model.
  - Data scarcity: with fewer than 100k observed games, raising p makes counter-strategies "both more exploitable and less exploitive."
  - Self-play data is "of no use," because unvisited infosets fall back on a default policy unlike the real opponent.
  
  Proposed fix (DBR): set the model-confidence p *per information set* from observation counts, with p=0 where there is no data. — [Johanson & Bowling 2009](https://proceedings.mlr.press/v5/johanson09a/johanson09a.pdf)
- Safe opponent exploitation (Ganzfried & Sandholm, ACM TEAC 2015): safe exploitation is possible exactly when the opponent gives "gifts," i.e. plays something that is not a best response to some equilibrium strategy of ours. The algorithms bank accumulated gifts (a running gift count k_t) and only risk exploitation up to that amount, which keeps the expected game value guaranteed. Their earlier DBBR exploited without such a lower bound. Practical limitation: the guarantees need an exact Nash strategy, which large games lack. Jeary & Turrini 2023 relax this to ε-equilibria ("prime-safe") and test only on small Kuhn-poker variants. — [Jeary & Turrini 2023, summarizing G&S](https://arxiv.org/pdf/2307.12338)

### Inferences
- The ghost-board self-play failure fits this literature. Penumbra lost more than 100 Elo by modeling a competent opponent as a weak one, and Johanson & Bowling show that heavy model weight with an imperfect model lowers performance against the real opponent. A 50/50 naive/clairvoyant mix applied uniformly is close to RNR at p=0.5 with a model that is wrong in exactly the states that matter: states where the opponent *can* see the threat.
- Two different "exploit the opponent's blindness" ideas need separating. (1) "The opponent will miss a hidden threat" (exploiting arena opponents' roughly 50% miss rate) is high-variance: it backfires against anyone who sees the threat, including the bot itself in self-play. (2) "The opponent's information set is genuinely larger than mine, so some of its hypothesized replies are uninformed" is what Obscuro does through KLUSS, inside an equilibrium computation. (2) is the principled version.
- A DBR-style fix: apply the "opponent didn't notice" discount only where it is *provable from the opponent's view* (the attacker sits on a square outside every square the opponent's pieces can reach or see, and the opponent's info set has many states inconsistent with the threat). Elsewhere keep the clairvoyant assumption, with the naive weight scaled by confidence rather than a flat 50%. Arena results (the target) and self-play results (the guardrail) should both be tracked, since non-transitivity is documented in RBC.
- Parker's "paranoid" takes the minimum over states, which is stricter than a clairvoyant opponent averaged over sampled worlds. A clairvoyant opponent *averaged across worlds* is closer to Penumbra's "caution" setting, which was neutral to slightly helpful at 10–20%.

### Gaps
- I could not access the full Ganzfried & Sandholm 2015 paper or Johanson et al. 2007 RNR numbers. The specific "fraction of best-response gain retained at small exploitability" figures are not recorded here.
- No source found that directly tests a "naive opponent" model in FoW chess specifically (outside Obscuro's equilibrium approach).
- Fianchetto's opponent-specific defensive weighting has no published ablation.

## 2. Information gathering: how strong bots value and acquire information

### Takeaway
The strongest RBC bot (StrangeFish2) chooses its sensing action by expected improvement in *its next move's outcome*, not by entropy or board-count reduction. The organizers' data show that minimizing raw uncertainty does not correlate with rank beyond a threshold. Value-of-information computation is affordable in these bots because it reuses the per-board move-score matrix already computed for move selection. In FoW chess there is no separate sense action, so information is gathered through move choice. Obscuro's evidence is that equilibrium search over sampled states handles this implicitly. In Stratego, DeepNash learns explicit information-vs-material tradeoffs.

### Cited Findings

**RBC sensing**
- StrangeFish2 (NeurIPS 2022 winner, 2021 runner-up): "The sensing strategy does calculate and consider the expected board set size reduction, but the primary influence on sensing decisions is the expected outcome of the following move choice." Before sensing it scores every move on every possible board (or a random sample as time allows) and computes which boards survive each possible sense observation and how likely each observation is. It then picks the best move for each observation subset and chooses "the square with the greatest expected outcome averaged over possible observations, move choices, and move results." The README credits this sense strategy as the main strength gain. — [StrangeFish2 README](https://github.com/ginoperrotta/reconchess-strangefish2)
- StrangeFish2 sense-scoring parameters (source code defaults): `expected_outcome_coef=1.0`, `worst_outcome_coef=0.2`, `outcome_variance_coef=−0.3` (prefers senses that reduce outcome variance), `score_variance_coef=0.15`, and `boards_per_centipawn=50` (the exchange rate between set-size reduction and decision impact). Sampling limits are 2,500 boards for sensing and 250 for move scoring. 70% of turn time goes to sensing and 30% to moving. — [StrangeFish2 strangefish_strategy.py](https://github.com/ginoperrotta/reconchess-strangefish2)
- The move strategy also rewards information-gathering moves, giving bonus points "to moves which are expected to eliminate possibilities (for example, a sliding move which may travel through potentially-occupied squares)." — [StrangeFish2 README](https://github.com/ginoperrotta/reconchess-strangefish2)
- NeurIPS 2022 organizers: StrangeFish2 ranked only 10th of 15 on median number of possible boards after sensing (32, roughly twice some bots'). Top bots all keep this under about 35, but beyond that, board-count rank "does not appear to be strongly correlated with tournament rank... simply minimizing uncertainty is insufficient. Accounting for the impact of exactly what one will do with an observation appears to be critical." Oracle senses to "identify possible checks, or otherwise minimizes the expected number of possible board states" and ranked 6th (1465). It was the strongest bot before 2019. — [Gardner et al. 2023](https://proceedings.mlr.press/v220/gardner23a/gardner23a.pdf)
- Other 2022 sensing designs:
  - JKU-CODA (8th): senses to reduce board count and "decrease the uncertainty in the evaluations of the most promising move."
  - ROOKie (5th): senses "to maximize expected consensus in votes."
  - GarrisonNRL (13th): senses where (number of opponent moves to a square) × (value of pieces moving there) is highest, a threat-weighted heuristic.
  - Fianchetto (2nd): opponent-specific weight on defensive sensing for low-probability attacks.
  
  — [Gardner et al. 2023](https://proceedings.mlr.press/v220/gardner23a/gardner23a.pdf)
- Penumbra unified sense and move selection in one MCTS ("Most RBC programs select sense actions and move actions in separate ways while DSMCP unifies all action selection") and pruned dominated sense actions. — [Clark 2021](https://www.arxiv.org/pdf/2110.01810)
- Engine-move agreement (share of moves in Stockfish's top 3 for the true board): StrangeFish2 62% (6th). Top bots stay above about 50%. The organizers suggest that RBC may reward both aggression with temporarily unseen pieces and frequent protection "against attacks that are not actually possible given the true board state." — [Gardner et al. 2023](https://proceedings.mlr.press/v220/gardner23a/gardner23a.pdf)

**FoW chess**
- Obscuro: info sets can swing "from hundreds up to millions and then back down to hundreds, in a matter of a few moves." Common-knowledge sets can be ~10^18, but huge info sets "almost never [occur] in practical games, because both sides are making effort to obtain information." Obscuro keeps the full possible-state set P (usually |P| ≤ 10^6) and samples "a few hundred" positions per search. — [Zhang & Sandholm](https://arxiv.org/pdf/2506.01242v2)
- Even a crude evaluation that includes visibility helps: "simple-eval Obscuro" (material difference + number of squares visible to each player) scored 55.0% vs ZS21 over 10,000 games, though it lost 18.1% to full Obscuro (Stockfish NNUE eval). — [Zhang & Sandholm, Sec. 4.1](https://arxiv.org/pdf/2506.01242v2)

**Stratego (DeepNash)**
- DeepNash learned to trade material for information. In one game it was behind in material (lost a 7 and an 8) but had seen the opponent's 10, 9, an 8 and two 7s while hiding its own pieces. Its value head rated the position v=0.403 (about 70% expected win) and it won. Another position had DeepNash decline to capture a 6 with its 9, "probably because protecting the identity of the 9 is deemed more important than the material gain." — [Perolat et al. 2022, DeepNash](https://arxiv.org/pdf/2206.15378)

**POMDP planning / VoI (abstract-level sources)**
- ρ-POMCP extends POMCP to belief-dependent rewards (e.g., entropy). It requires propagating multiple states per node and bias corrections. A 2026 paper notes that common ρ choices (entropy reduction, KL, information gain) are "heuristic and environment-specific." — [Thomas, Hutin, Buffet, Monte Carlo Information-Oriented Planning](https://arxiv.org/abs/2103.11345); [2026 arXiv on ρ choices](https://arxiv.org/pdf/2607.16981)
- VOIMCP (ICAPS 2026) selectively ignores observation branching when the value of information is low, reporting gains over baselines on POMDP benchmarks. This is evidence that decision-relevant VoI, rather than raw information, is the useful quantity. — [Leveraging the Value of Information in POMDP Planning](https://arxiv.org/pdf/2604.01434)

**StarCraft (weak evidence)**
- The Facebook "defogger" predicts hidden enemy units from partial observations and reports "improvements in win rates against several strong community bots" in a rule-based bot, with no figures in the abstract. — [Synnaeve et al. 2018](https://arxiv.org/abs/1812.00054)
- Other StarCraft scouting studies tie scouting to strategy prediction but do not isolate its win-rate effect. IceBot (scouting + heuristics) had over 80% win rate in a round robin, but alongside other changes. — [search summary: Ritsumeikan IceBot](https://ice.ci.ritsumei.ac.jp/~ruck/PAP/iicst13.pdf); [Chalmers thesis](https://www.cse.chalmers.se/~abela/supervision/kandidat2014/DATX02_14_06.pdf)

### Inferences
- For a FoW-chess bot that already samples worlds and scores moves per world, StrangeFish2-style decision-relevant VoI is cheap to compute. Score each candidate move by how much *expected decision quality* it buys, i.e. how many sampled worlds it disambiguates *in which the best move differs*. That is exactly the "blunders cluster where the hidden board changes the right move" situation. A move that reveals whether a hidden attacker exists (for example a slider move or a piece shift that brings the suspect square into view) earns credit proportional to the variance of best-move value across worlds, not proportional to raw world-count reduction.
- StrangeFish2's `outcome_variance_coef=−0.3` and `worst_outcome_coef=0.2` show that the winning bot values information partly for *risk reduction*, not only expected value. That suits a loss pattern of "material bleed to hidden attackers."

### Gaps
- No published ablation isolates StrangeFish2's sensing change in Elo. The README only says it was the main change.
- No controlled StarCraft scouting ablation with numbers was found.
- No FoW-chess-specific study of information-seeking move bonuses was found. Obscuro handles information implicitly via search.

## 3. Information denial / hiding

### Takeaway
Strong imperfect-information agents deliberately limit what the opponent learns. They randomize (Obscuro mixes, but only among stable actions and only when safe), value hidden identity over material (DeepNash), and favor "sneaky" non-capturing king-attack setups that do not trigger opponent notifications (StrangeFish2). In FoW chess, keeping pieces out of opponent vision is captured mostly by equilibrium search plus visibility terms. I found no dedicated "stealth" literature.

### Cited Findings
- Obscuro: "a strong agent must at least somewhat play a mixed strategy... Otherwise, an adversary who knows the strategy, or has learned the strategy from past observation, can easily exploit that knowledge." KLUSS (vs KLSS) lets Obscuro maintain nodes for longer "allowing deeper bluff opportunities." ZS21 "was only capable of searching for bluff opportunities 'locally'." — [Zhang & Sandholm](https://arxiv.org/pdf/2506.01242v2)
- Obscuro limits randomization in practice ("purification"). It samples among at most the top m≤3 actions and allows m>1 only when the strategy is "safe" (it can guarantee at least the value expected before the turn). Under Resolve, i.e. when not safe, it plays the top action deterministically. Even then, mixing is allowed only among "stable" actions, those continuously in the support for every iteration in the second half of the time budget. Turning purification off cost a lot: 70.2% (+662 =79 −259) for full Obscuro vs the no-purification version. — [Zhang & Sandholm, Sec. 3.5, 4.1, App. C.8](https://arxiv.org/pdf/2506.01242v2)
- DeepNash: values information asymmetry (see Sec. 2) and executes positive and negative bluffs. A memory heuristic tracks what the opponent can infer about DeepNash's own pieces, and the authors note this mostly helps by "avoiding some types of inconsistent bluffing." — [Perolat et al. 2022](https://arxiv.org/pdf/2206.15378)
- DeepNash post-processing keeps *some* randomness on purpose. Thresholding and discretization remove very-low-probability moves "without making the policy of the agent too deterministic, which would make it exploitable." — [Perolat et al. 2022, Supplement](https://arxiv.org/pdf/2206.15378)
- StrangeFish2 stealth terms (source defaults):
  - `require_sneak=True`: "Only reward bonus points to aggressive moves if they are sneaky (aren't captures)." In RBC the opponent is told the capture square.
  - `reward_attacker=20` cp for setting up an attack on the enemy king, `unsafe_attacker_penalty=−15`.
  - `reward_check_threats=15` per quiet move that could give check.
  - `capture_penalty=−5`.
  
  — [StrangeFish2 rbc_move_score.py](https://github.com/ginoperrotta/reconchess-strangefish2)
- Fianchetto picks openings that lead to closed positions "with the rationale that closed positions tend to have lower uncertainty and smaller information set sizes." This shapes the information structure of the game for both sides. — [Gardner et al. 2023](https://proceedings.mlr.press/v220/gardner23a/gardner23a.pdf)
- The organizers hypothesize that RBC bots benefit from "placing pieces where they would be less strategically located if seen but enable attacks if temporarily unseen." — [Gardner et al. 2023](https://proceedings.mlr.press/v220/gardner23a/gardner23a.pdf)
- The Penumbra paper contrasts RBC with Kriegspiel. In Kriegspiel, putting the king in check reveals information, while in RBC "putting their king into check does not, which makes sneak attacks more viable." This shows that a game's notification rules determine how valuable stealth is. — [Clark 2021, appendix](https://www.arxiv.org/pdf/2110.01810)

### Inferences
- In FoW chess the opponent sees every square its pieces can move to, so "hidden attackers" are pieces outside that set. The bot's own losses to hidden attackers mirror what it could inflict. A small evaluation term in the spirit of `reward_attacker`/`require_sneak` (credit for attacking high-value squares from squares the opponent cannot see) is the natural analogue. It should be weighed against Obscuro's lesson that randomizing or bluffing *unsafely* hurts.
- Obscuro's mix-only-when-safe rule doubles as a risk-management rule: be unpredictable when comfortably ahead of expectations, and play the single best move when not.

### Gaps
- No FoW-chess-specific study of "stealth" (keeping pieces out of opponent vision) was found as a separate technique.
- No quantitative ablation of StrangeFish2's sneak-attack terms exists.

## 4. Practical safety heuristics in competition bots under uncertainty

### Takeaway
The common pattern among winning bots: score each move across many plausible boards, blend mean with worst case (StrangeFish2: 0.7 mean + 0.3 min), put huge penalties on king-capture or moving-into-check outcomes in *any* board, keep a tiny floor weight on unlikely boards so they are never ignored, cap and prioritize board sampling under time pressure, filter low-probability "noise" actions before playing, and only deviate from a trusted baseline when the margin exceeds noise. Measured impacts exist for Obscuro's purification (big), SPARTA's deviation threshold (positive), and Penumbra's paranoia/caution (small or negative at high levels). Static forced-win detection in Penumbra was not statistically significant.

### Cited Findings

**StrangeFish2 (RBC champion): source defaults**
- Move compound score = `0.7·mean + 0.3·min + 0.0·max` of the move's score across the board set (mean weighted by board likelihood). Any move within `threshold_score=10` cp of the best compound score is considered. — [StrangeFish2 strangefish_strategy.py](https://github.com/ginoperrotta/reconchess-strangefish2)
- King-safety scoring per board: `capture_king_score=+9000`, `into_check_score=−7000`, `remain_in_check_penalty=−2000` extra, `op_into_check_score=−4000`, mate scaled by 0.95 per move to mate. Stockfish depth 7. — [StrangeFish2 rbc_move_score.py](https://github.com/ginoperrotta/reconchess-strangefish2)
- Board likelihood weighting is an implicit opponent model. Each board's weight is a sigmoid of the opponent's own evaluation of that board, with the 90th-percentile weight at +3000 cp, plus a floor `min_board_weight=0.02`, so boards where the opponent played well count more but no board is dropped. — [StrangeFish2 strangefish_strategy.py](https://github.com/ginoperrotta/reconchess-strangefish2)
- Board-set explosion: sample boards in priority order under time limits (score sample limit 250, sense sample limit 2,500). The organizers credit "prioritized sub-sampling of tracked positions when time limits did not permit evaluation of all hypotheses" as a driver of the 2022 improvement. When the set is large and time is short, the sense strategy switches (`swap_sense_size=10,000`, `swap_sense_time=90` s). — [StrangeFish2 source](https://github.com/ginoperrotta/reconchess-strangefish2); [Gardner et al. 2023](https://proceedings.mlr.press/v220/gardner23a/gardner23a.pdf)
- Time management: remaining time is split over a fixed horizon of 16 turns, clamped to 3–40 s per turn. Below 60 s left it switches to a "last-ditch" aggressive plan: mean-only scoring with the worst-case weight set to 0, the move threshold ×10, king-attack reward ×10, and the into-check penalty halved. — [StrangeFish2 source](https://github.com/ginoperrotta/reconchess-strangefish2)

**Other RBC bots**
- ROOKie: each tracked board votes for up to 5 moves and *against any moves that leave the king in check*, with equal board weights. Ranked 5th. — [Gardner et al. 2023](https://proceedings.mlr.press/v220/gardner23a/gardner23a.pdf)
- JKU-CODA picks "the move with the best combination of worst-case and weighted-average evaluation" (8th). DynamicEntropy is a "pessimistic variant" of SO-ISMCTS in which the simulated opponent selects observations directly (9th). Pure pessimism did not place near the top. — [Gardner et al. 2023](https://proceedings.mlr.press/v220/gardner23a/gardner23a.pdf)
- Penumbra: dominated-sense pruning plus static forced-win detection in sense, move and opponent phases. Removing static analysis (PenumbraSimple 1739±10 vs PenumbraMixture 1747±11) was "not statistically significant." Removing search (network only) cost about 370 Elo (1376). — [Clark 2021, Table 2](https://www.arxiv.org/pdf/2110.01810)

**Obscuro (FoW chess)**
- Purification and "mix only if safe" was worth +20 points of score (70.2% vs the unpurified version). — [Zhang & Sandholm](https://arxiv.org/pdf/2506.01242v2)
- Stability tricks: CFR's first strategy is set to Stockfish's best child rather than uniform, to avoid evaluation jumps when a node is expanded. Alternate values use the blueprint's actual values u(x,y|J) rather than best-response values "for stability reasons." — [Zhang & Sandholm, App. C](https://arxiv.org/pdf/2506.01242v2)
- Its only realistic loss path vs a random opponent was failing to defend against early Qa4+/Qa5+ (king capture on e8/e1 diagonals). It still won 1000/1000 vs random. — [Zhang & Sandholm, Sec. 4.2](https://arxiv.org/pdf/2506.01242v2)
- Time scaling: doubling think time from 1/16 s to 16 s/move gave 56.4%→52.3% per doubling (10,000-game matches), i.e. diminishing but real returns. The time budget is set heuristically from the remaining clock. — [Zhang & Sandholm, Sec. 4.2](https://arxiv.org/pdf/2506.01242v2)

**DeepNash (Stratego) deployment-time blunder filters**
- Thresholding at ε=0.03 (in both deployment and play) drops low-probability actions. Discretization rounds probabilities to multiples of 1/n_disc. Motivation: games last up to 2,000 moves, so tiny blunder probabilities compound, "especially... if the opponent is aware of the issue and prolongs the game." — [Perolat et al. 2022, Supplement](https://arxiv.org/pdf/2206.15378)
- Value-bounds heuristic: a two-step lookahead computes an upper bound for each action, assuming the *best-case* opponent private information for DeepNash's attacks and the *worst-case* response from a set of publicly safe opponent actions. If an action's upper bound is below the current state's value, the action is removed as an error. It was added after an expert (Vincent de Boer) found that obvious mistakes "still had support in the policy." — [Perolat et al. 2022, Supplement](https://arxiv.org/pdf/2206.15378)
- Anti-repetition ("avoid pointless threats") and an "eagerness" warp of the draw-counter input fixed draws in won positions. — [Perolat et al. 2022, Supplement](https://arxiv.org/pdf/2206.15378)
- Outcome: over 97% win rate vs prior Stratego bots and 84% (42/50) vs humans on Gravon, top-3 rank. No per-heuristic ablation is reported. — [Perolat et al. 2022](https://arxiv.org/pdf/2206.15378)

**SPARTA (Hanabi): deviate from baseline only beyond a noise margin**
- Search deviates from the blueprint only if its expected value beats the blueprint action by more than 0.05. "Interestingly, a threshold of 0.05 improves the total score even for a large number of rollouts." Combined with UCB pruning (after 100 rollouts, drop actions more than 2 SD below the best), this cut rollouts 10×. Final score 24.61/25 vs the previous best 24.08. — [Lerer et al. 2020, SPARTA](https://arxiv.org/pdf/1912.02318)
- In independent multi-agent search, a 0 threshold collapsed the score to about 14.4, while a 0.1–0.5 threshold gave 23.5–24.2. Deviation is penalized because it "corrupt[s] their partner's beliefs." — [Lerer et al. 2020, Table 4](https://arxiv.org/pdf/1912.02318)

### Inferences
- A concrete, evidence-backed recipe for the FoW bot's blunder clusters: score candidates per sampled world, combine as about 0.7·weighted-mean + 0.3·min (StrangeFish2), and keep a floor weight on low-likelihood worlds (so a likely-but-wrong belief prior cannot zero out the world with the hidden attacker). Hard-reject moves whose *any-world* outcome is immediate king loss unless every alternative is equally bad, which is ROOKie's veto and StrangeFish2's −7000. Then apply a DeepNash-style "upper-bound below current value" filter for one-move material blunders.
- A SPARTA-style deviation threshold could guard new opponent-model terms (loose pieces, win-prob utility, naive-opponent discount). Deviate from the clairvoyant-baseline move only when the alternative's estimated gain exceeds a noise margin. That limits damage when the new model is wrong.

### Gaps
- No published ablation of StrangeFish2's 0.7/0.3 mean/min blend, its board-weight floor, or its into-check penalties.
- DeepNash reports no ablation of each post-processing heuristic individually.

## 5. Lead conversion and risk attitude by game state

### Takeaway
Explicit "simplify when ahead" literature for hidden-information board games is thin. What exists is indirect: bots change risk attitude with state (StrangeFish2 drops its worst-case weighting and goes aggressive when low on time; Obscuro randomizes only when ahead of its own expectations and plays deterministically otherwise). Fianchetto steers toward low-uncertainty closed positions. DeepNash needed "eagerness" tweaks to convert won positions instead of drawing.

### Cited Findings
- StrangeFish2 last-ditch plan (<60 s left): worst-case weight 0.3→0, sense worst-outcome weight 0.2→0, king-attack reward ×10, into-check penalty halved. This is an explicit risk-seeking switch when the clock, not the material, is the binding constraint. — [StrangeFish2 source](https://github.com/ginoperrotta/reconchess-strangefish2)
- StrangeFish2 has a `reduce_heuristic_when_equal` option that scales its heuristic bonuses (sneak attacks, check threats, etc.) by |tanh(score/500)|. It is off by default, and `use_absolute_score=0.85` blends absolute and relative-to-last-turn scores. This is evidence the author experimented with state-dependent heuristic weighting. — [StrangeFish2 rbc_move_score.py](https://github.com/ginoperrotta/reconchess-strangefish2)
- Obscuro uses the pessimistic Maxmargin and allows mixing only when the current strategy guarantees at least the previously expected value. Otherwise it uses Resolve and plays the top action deterministically. Risk-taking (randomization) is thus gated on being "safe." — [Zhang & Sandholm, Sec. 3.5, App. C.8](https://arxiv.org/pdf/2506.01242v2)
- Fianchetto prefers closed openings to lower uncertainty and info-set sizes (2nd place 2022). — [Gardner et al. 2023](https://proceedings.mlr.press/v220/gardner23a/gardner23a.pdf)
- DeepNash's "eagerness" modification and anti-repetition rule were added because its play "resulted in a draw where the agent actually could have won." — [Perolat et al. 2022, Supplement](https://arxiv.org/pdf/2206.15378)
- Parker et al.'s winning kriegspiel bot combined an optimistic opponent model with an evaluation function "developed to reward conservative kriegspiel play." — [Parker et al. 2010](https://www.cs.umd.edu/~nau/papers/parker2010paranoia.pdf)

### Inferences
- When ahead in material in FoW chess, reducing the number of opponent pieces, and therefore possible hidden attackers, also shrinks the info set. Trading down plausibly helps both material conversion and uncertainty reduction, consistent with Fianchetto's low-uncertainty preference. A win-probability utility (already in the codebase, default off) naturally becomes risk-averse when ahead and risk-seeking when behind. Obscuro's "deterministic when not safe" and StrangeFish2's time-based switch are precedents for making the mean/min blend state-dependent (more min-weight when ahead, more mean-weight when behind).

### Gaps
- No primary source with quantitative results on "simplify/trade when ahead" in Kriegspiel, RBC or FoW chess was found.
- No source tested state-dependent risk weighting with an ablation.
