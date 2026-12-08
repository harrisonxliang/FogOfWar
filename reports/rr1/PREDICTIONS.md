# Round robin 1: predictions (written before any game)

Bots: lean_q100/q50/q20/q05 (512 boards, CVaR share q), v14 (strongest existing bot, as an opponent),
baseline and random (weak anchors, 4 games per pair); 20 games per other pair at 180+2.

1. Avoidable losses fall as the bot gets more pessimistic: q100 highest, q05 lowest;
   q20/q05 near top teams' arena rate (2-3%).
2. Missed gains rise as the bot gets more pessimistic (it declines profitable but risky captures).
3. Game score peaks at an intermediate q (0.2-0.5), not at either end.
4. All lean bots score below 50% against v14: their positional judgement is the hand-written
   kernel, not Stockfish (expected 30-45%).
5. Lean bots draw by repetition more often than v14 (no positional plan when nothing is at stake).
