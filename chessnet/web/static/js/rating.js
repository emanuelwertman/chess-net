// rating.js - pure helpers for Elo display and the player's performance rating (no DOM, no storage).
//
// Bot rating: models carry Elo measured at a few node counts ({"0": {elo, ci95, censored, puzzles}, ...}).
//   botEloAt() returns the value at the requested node count, interpolating linearly in log2(nodes+1)
//   between the nearest measured counts, or clamping to the nearest measured one outside the range.
// Player rating: maximum-likelihood performance rating under the Elo logistic model
//   E(r, b) = 1 / (1 + 10^((b - r) / 400)),
//   with a weak prior of one virtual draw against 1500 so all-wins / all-losses stay finite.

export const LN10_400 = Math.LN10 / 400;
export const PRIOR_ELO = 1500;
export const MIN_FULL_MOVES = 10;
export const R_MIN = 0, R_MAX = 4000;

export const expectedScore = (r, b) => 1 / (1 + Math.pow(10, (b - r) / 400));

/**
 * @param {Object|null} eloByNodes  {"200": {elo, ci95, censored, puzzles}, ...} from /api/models
 * @param {number} nodes
 * @returns {null | {elo, ci95, censored, puzzles, kind, nodes, lo, hi}}
 *   kind: 'exact' | 'interpolated' | 'clamped' ; lo/hi: measured node counts used.
 */
export function botEloAt(eloByNodes, nodes) {
  if (!eloByNodes || typeof eloByNodes !== 'object') return null;
  const pts = Object.keys(eloByNodes)
    .map((k) => ({ n: Number(k), d: eloByNodes[k] }))
    .filter((p) => Number.isFinite(p.n) && p.d && Number.isFinite(p.d.elo))
    .sort((a, b) => a.n - b.n);
  if (!pts.length) return null;
  const pick = (p, kind) => ({
    elo: p.d.elo, ci95: p.d.ci95 ?? null, censored: p.d.censored ?? null, puzzles: p.d.puzzles ?? null,
    kind, nodes, lo: p.n, hi: p.n,
  });
  const exact = pts.find((p) => p.n === nodes);
  if (exact) return pick(exact, 'exact');
  if (nodes < pts[0].n) return pick(pts[0], 'clamped');
  if (nodes > pts[pts.length - 1].n) return pick(pts[pts.length - 1], 'clamped');
  let i = 0;
  while (pts[i + 1].n < nodes) i++;
  const a = pts[i], b = pts[i + 1];
  const x = (Math.log2(nodes + 1) - Math.log2(a.n + 1)) / (Math.log2(b.n + 1) - Math.log2(a.n + 1));
  const lerp = (u, v) => u + (v - u) * x;
  const ci = Number.isFinite(a.d.ci95) && Number.isFinite(b.d.ci95) ? lerp(a.d.ci95, b.d.ci95) : null;
  return {
    elo: lerp(a.d.elo, b.d.elo), ci95: ci, censored: a.d.censored || b.d.censored || null,
    puzzles: a.d.puzzles === b.d.puzzles ? (a.d.puzzles ?? null) : null,
    kind: 'interpolated', nodes, lo: a.n, hi: b.n,
  };
}

/** Short text: "≈ 2100 Elo", "~2010 Elo (interpolated)", "≥ 2900 Elo". null estimate -> "Elo: not measured". */
export function formatBotElo(est) {
  if (!est) return 'Elo: not measured';
  const v = Math.round(est.elo);
  const num = est.censored === 'above' ? `≥ ${v}` : est.censored === 'below' ? `≤ ${v}` : null;
  if (est.kind === 'interpolated') return `${num ? num.replace(' ', ' ~') : '~' + v} Elo (interpolated)`;
  return `${num || '≈ ' + v} Elo`;
}

/** Detail sentence for tooltip / sub-line. */
export function describeBotElo(est, note) {
  if (!est) return 'No Elo estimate for this model.' + (note ? ' ' + note : '');
  const parts = [];
  if (est.ci95 != null) parts.push(`±${Math.round(est.ci95)} (95%)`);
  const pz = est.puzzles != null ? ` from ${est.puzzles} Lichess puzzles` : '';
  if (est.kind === 'interpolated') parts.push(`puzzle-based estimate${pz}, interpolated between ${est.lo} and ${est.hi} nodes`);
  else if (est.kind === 'clamped') parts.push(`puzzle-based estimate${pz} at ${est.lo} nodes (the nearest measured value; ${est.nodes} nodes was not measured)`);
  else parts.push(`puzzle-based estimate${pz} at ${est.lo} nodes`);
  if (est.censored) parts.push(est.censored === 'above' ? 'true strength is at least this high' : 'true strength is at most this low');
  return parts.join(', ') + '.' + (note ? ' ' + note : '');
}

/**
 * Performance rating over rated games [{bot_elo, score}] with the weak prior.
 * Solves  sum_i (s_i - E(r, b_i)) + (0.5 - E(r, 1500)) = 0  by bisection (the left side decreases in r).
 * Returns {rating, se, ci95, n}; ci95 = 1.96 / sqrt(Fisher information), information = k^2 * sum p(1-p).
 */
export function estimatePlayerRating(games) {
  const g = (games || []).filter((x) => Number.isFinite(x.bot_elo) && Number.isFinite(x.score));
  const opp = [PRIOR_ELO, ...g.map((x) => x.bot_elo)];
  const sc = [0.5, ...g.map((x) => x.score)];
  const f = (r) => opp.reduce((s, b, i) => s + sc[i] - expectedScore(r, b), 0);
  let lo = R_MIN, hi = R_MAX;
  for (let i = 0; i < 80; i++) { const mid = (lo + hi) / 2; if (f(mid) > 0) lo = mid; else hi = mid; }
  const r = (lo + hi) / 2;
  const info = LN10_400 ** 2 * opp.reduce((s, b) => { const p = expectedScore(r, b); return s + p * (1 - p); }, 0);
  return { rating: r, ci95: 1.96 / Math.sqrt(info), n: g.length };
}

/** Rated-game rule. info: {botElo, usedUndo, usedHint, settingsChanged, plies}. */
export function isRated({ botElo, usedUndo, usedHint, settingsChanged, plies }) {
  return Number.isFinite(botElo) && !usedUndo && !usedHint && !settingsChanged && Math.ceil(plies / 2) >= MIN_FULL_MOVES;
}
