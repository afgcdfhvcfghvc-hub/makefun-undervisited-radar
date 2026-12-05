[![make.fun competition](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/afgcdfhvcfghvc-hub/makefun-undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/afgcdfhvcfghvc-hub/makefun-undervisited-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

# Undervisited Radar

Ranks the games in a snapshot that are most likely to break out: of the games
under 25,000 total visits, which will reach 100,000 total visits within the
30 days after the snapshot?

## How it works

`main.ts` (Node 22, no dependencies) reads one snapshot from `/input/<id>.in`
and writes `{"ranked": [...]}` to `/output/<id>.out`.

1. **Growth model.** A ridge regression predicts each eligible game's
   log visits over the next 30 days from 17 features of its record: recent
   level (last-3 / last-7 day means), the log-linear trend of its 14 daily
   counts and that trend's R², the favorites share and average session length
   (the snapshot's noisy staying-power signals), release age, day-to-day rise
   share, late-window acceleration, volatility, and interactions. A trend
   fitted on only a few positive days is shrunk toward zero, because a fresh
   launch's steep slope is mostly noise. The weights were fitted on the 12
   public practice snapshots (2,325 eligible games) and are baked into the
   source as data, together with the fit's residual distribution.
2. **Breakout probability.** A game breaks out when its next-30-days visits
   close the gap to 100,000. The probability is read off the empirical
   residual table: the share of fit residuals large enough to close that gap.
3. **Dead-week gate.** A week where nothing breaks out scores only for an
   empty answer. When the platform's total daily visits are flat-to-down
   across the two halves of the window and the established games' median
   trend is clearly negative, the entry answers an empty list.
4. **Picks.** Games with breakout probability at least 0.15, most likely
   first, at most 10. The cutoff was chosen by leave-one-snapshot-out scoring
   on the practice weeks under the competition's own scoring rule.

The program is deterministic: no randomness, no clock, no network.
