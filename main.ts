// Undervisited Radar — rank the games most likely to break out within 30 days.
//
// For every game under 25,000 total visits we estimate the visits it will gain
// over the next 30 days, then rank by the probability that the gain carries it
// past 100,000 total visits. A game breaks out exactly when
// snapshot visits + next-30-days visits >= 100,000.
//
// Method
//   1. A ridge regression predicts log(next-30-days visits) from 17 features of
//      the 14-day daily series and the game's record (level, trend, trend
//      quality, favorites share, session length, age). The fit was made on the
//      12 public practice snapshots (2,325 eligible games) with the weights and
//      the residual table below baked in as data.
//   2. The breakout probability is read off the empirical distribution of the
//      fit's residuals: P = share of residuals large enough to close the gap
//      log(100,000 - visits) - prediction.
//   3. A week with no breakout in it must be answered with an empty list, so a
//      "dead week" gate watches the whole platform: when total daily visits are
//      flat-to-down across the two halves of the window AND the established
//      games' median trend is clearly negative, we answer [].
//   4. Picks are the games with P >= 0.15, best first, at most 10. The cutoff
//      and the shrinkage below were chosen by leave-one-snapshot-out scoring
//      on the practice weeks under the competition's own scoring rule.
//
// A trend fitted on only a few positive days is shrunk toward zero: a launch
// spike over 3 days says little about the next 30.
//
// The program reads /input/<id>.in and writes {"ranked": [...]} to
// /output/<id>.out. It is deterministic and uses no randomness, clock or net.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { basename, dirname, join } from 'node:path';

// Ridge weights for the feature vector built in describe(), intercept first.
const WEIGHTS = [3.4475, -0.0426, -0.027, -7.3606, 16.6308, -0.0644, 1.9568, 0.0889, -0.1935, 0.3273, 0.1459, 1.0128, 0.0319, 0.2874, 0.3617, -0.0576, -2.6189, 0.6997];
// Residuals of the fit at percentiles 0, 1, ..., 100 (log scale).
const RESIDUALS = [-1.95, -1.3, -1.159, -1.06, -0.964, -0.929, -0.876, -0.838, -0.809, -0.773, -0.749, -0.718, -0.688, -0.664, -0.643, -0.62, -0.596, -0.583, -0.553, -0.537, -0.519, -0.493, -0.468, -0.447, -0.421, -0.411, -0.397, -0.385, -0.366, -0.345, -0.329, -0.316, -0.302, -0.29, -0.276, -0.26, -0.247, -0.231, -0.217, -0.205, -0.19, -0.174, -0.156, -0.144, -0.124, -0.112, -0.1, -0.089, -0.076, -0.063, -0.048, -0.036, -0.021, -0.011, 0.002, 0.02, 0.031, 0.043, 0.056, 0.07, 0.083, 0.098, 0.111, 0.119, 0.132, 0.148, 0.161, 0.18, 0.194, 0.217, 0.23, 0.253, 0.273, 0.293, 0.309, 0.332, 0.357, 0.385, 0.405, 0.422, 0.442, 0.468, 0.495, 0.515, 0.55, 0.57, 0.609, 0.635, 0.678, 0.711, 0.752, 0.783, 0.855, 0.923, 0.998, 1.104, 1.186, 1.359, 1.539, 2.176, 4.248];

const PICK_FLOOR = 0.15;
const ELIGIBLE_UNDER = 25000;
const BREAKOUT_AT = 100000;

const mean = (xs: number[]): number => (xs.length ? xs.reduce((s, v) => s + v, 0) / xs.length : 0);

// Least-squares slope of log daily visits against day index, over the days that
// had any visits at all, plus the fit's R^2 and the number of such days.
function trendOf(daily: number[]): { slope: number; r2: number; days: number } {
  let n = 0, sx = 0, sy = 0, sxx = 0, sxy = 0;
  for (let i = 0; i < daily.length; i++) {
    if (daily[i] > 0) {
      const y = Math.log(daily[i]);
      n++; sx += i; sy += y; sxx += i * i; sxy += i * y;
    }
  }
  if (n < 3) return { slope: 0, r2: 0, days: n };
  const denom = n * sxx - sx * sx;
  const slope = denom !== 0 ? (n * sxy - sx * sy) / denom : 0;
  const mx = sx / n, my = sy / n;
  let ssTot = 0, ssRes = 0;
  for (let i = 0; i < daily.length; i++) {
    if (daily[i] > 0) {
      const y = Math.log(daily[i]);
      ssTot += (y - my) * (y - my);
      const fit = my + slope * (i - mx);
      ssRes += (y - fit) * (y - fit);
    }
  }
  return { slope, r2: ssTot > 0 ? 1 - ssRes / ssTot : 0, days: n };
}

interface Game {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
}

// The 18-number feature vector the ridge weights apply to, intercept first.
function describe(game: Game): number[] {
  const daily = game.daily_visits;
  const n = daily.length;
  const last3 = mean(daily.slice(-3));
  const last7 = mean(daily.slice(-7));
  const t = trendOf(daily);
  // Shrink a slope seen on few positive days toward 0.
  const slope = t.slope * Math.min(1, t.days / 7);
  let rises = 0;
  for (let i = 1; i < n; i++) if (daily[i] > daily[i - 1]) rises++;
  const riseShare = rises / Math.max(1, n - 1);
  const level = mean(daily);
  const spread = level > 0 ? Math.sqrt(mean(daily.map((v) => (v - level) * (v - level)))) / level : 0;
  const lateLog = Math.log(last3 / Math.max(1, last7) + 0.01);
  const peak = Math.max(...daily, 1);
  return [
    1,
    Math.log(last3 + 1),
    Math.log(last7 + 1),
    slope,
    slope * t.r2,
    t.r2,
    game.favorites / Math.max(1, game.visits),
    game.avg_session_min / 10,
    Math.log(game.days_since_release),
    riseShare,
    lateLog,
    daily[n - 1] / peak,
    spread,
    Math.log(daily[n - 1] + 1),
    game.days_since_release <= 7 ? 1 : 0,
    game.days_since_release >= 8 && game.days_since_release <= 14 ? 1 : 0,
    slope * lateLog,
    Math.log(level + 1),
  ];
}

// Share of fitted residuals at or above `need`, via the percentile table.
function breakoutChance(predictedLogGain: number, visits: number): number {
  const need = Math.log(BREAKOUT_AT - visits) - predictedLogGain;
  let lo = 0, hi = RESIDUALS.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (RESIDUALS[mid] < need) lo = mid + 1; else hi = mid;
  }
  return (RESIDUALS.length - lo) / RESIDUALS.length;
}

// True when the week looks dead: platform-wide visits not growing across the
// window and the established games' median trend clearly negative.
function looksDead(games: Game[]): boolean {
  if (!games.length || games[0].daily_visits.length < 14) return false;
  const width = games[0].daily_visits.length;
  const totals = new Array<number>(width).fill(0);
  for (const g of games) g.daily_visits.forEach((v, i) => { totals[i] += v; });
  const drift = mean(totals.slice(7)) / Math.max(1, mean(totals.slice(0, 7)));
  const slopes = games
    .filter((g) => g.visits >= ELIGIBLE_UNDER)
    .map((g) => trendOf(g.daily_visits).slope)
    .sort((a, b) => a - b);
  if (!slopes.length) return false;
  const median = slopes[Math.floor(slopes.length / 2)];
  return drift < 1.08 && median < -0.018;
}

function rankGames(games: Game[]): string[] {
  if (looksDead(games)) return [];
  const scored: { id: string; chance: number; predicted: number }[] = [];
  for (const g of games) {
    if (g.visits >= ELIGIBLE_UNDER) continue;
    const x = describe(g);
    let predicted = 0;
    for (let i = 0; i < WEIGHTS.length; i++) predicted += x[i] * WEIGHTS[i];
    scored.push({ id: g.id, chance: breakoutChance(predicted, g.visits), predicted });
  }
  scored.sort((a, b) => b.chance - a.chance || b.predicted - a.predicted || (a.id < b.id ? -1 : 1));
  return scored.filter((s) => s.chance >= PICK_FLOOR).slice(0, 10).map((s) => s.id);
}

function flagValue(name: string): string {
  const eq = process.argv.find((a) => a.startsWith(`--${name}=`));
  if (eq) return eq.slice(name.length + 3);
  const i = process.argv.indexOf(`--${name}`);
  return i >= 0 && i + 1 < process.argv.length ? process.argv[i + 1] : '';
}

// The grader mounts the case under /input and /output; a local driver may
// point INPUT_DIR / OUTPUT_DIR (or the MAKEFUN_ variants) at its own folders.
function resolvePaths(): { input: string; output: string } {
  const inputDir = process.env.INPUT_DIR || process.env.MAKEFUN_INPUT_DIR || '/input';
  const outputDir = process.env.OUTPUT_DIR || process.env.MAKEFUN_OUTPUT_DIR || '/output';
  let input = flagValue('input');
  let output = flagValue('output');
  if (!input && process.argv[2] && !process.argv[2].startsWith('--')) {
    input = join(inputDir, `${process.argv[2]}.in`);
    output = output || join(outputDir, `${process.argv[2]}.out`);
  }
  if (!input) {
    const first = readdirSync(inputDir).filter((f) => f.endsWith('.in')).sort()[0];
    if (!first) throw new Error(`no input file under ${inputDir}`);
    input = join(inputDir, first);
  }
  if (!output) output = join(outputDir, basename(input).replace(/\.in$/, '') + '.out');
  return { input, output };
}

function main(): void {
  const { input, output } = resolvePaths();
  const snapshot = JSON.parse(readFileSync(input, 'utf8')) as { games: Game[] };
  const ranked = rankGames(snapshot.games);
  mkdirSync(dirname(output), { recursive: true });
  writeFileSync(output, JSON.stringify({ ranked }) + '\n');
}

main();
