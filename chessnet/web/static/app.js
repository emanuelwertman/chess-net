// app.js - barebones ChessNet UI: board, controls, Elo lines. Rules by chess.js; HTTP in js/api.js; Elo maths in js/rating.js.
import { Chess } from 'https://cdn.jsdelivr.net/npm/chess.js@1.4.0/+esm';
import * as api from './js/api.js';
import { botEloAt, formatBotElo, describeBotElo, estimatePlayerRating, isRated } from './js/rating.js';

const $ = (id) => document.getElementById(id);
const NODES = [0, 50, 200, 400, 800, 1600];
const REASONS = { checkmate: 'Checkmate', stalemate: 'Stalemate', insufficient_material: 'Insufficient material',
  fifty_moves: 'Fifty-move rule', threefold_repetition: 'Threefold repetition', resignation: 'Resignation' };
const GAMES_KEY = 'chessnet.games', PREFS_KEY = 'chessnet.prefs';
const store = {
  get(k, d) { try { const v = JSON.parse(localStorage.getItem(k)); return v ?? d; } catch { return d; } },
  set(k, v) { try { localStorage.setItem(k, JSON.stringify(v)); } catch { /* no storage */ } },
};
const prefs = Object.assign({ strength: 400, evalbar: true }, store.get(PREFS_KEY, {}));

let chess = new Chess();
let moves = [];                       // {uci, san, from, to}
const S = { human: 'w', over: null, pending: false, req: 0, abort: null, model: null, models: [], maxNodes: 3000,
  note: null, sel: null, hint: null, promo: null, loading: false, evalText: '', evalNum: '', whiteScore: 0.5 };
let gm = { undo: false, hint: false, changed: false, rec: null, text: '' };

const nodes = () => Math.min(Number($('strength').value), S.maxNodes);
const flipped = () => S.human === 'b';

// ---- board ----------------------------------------------------------------------
function targets(sq) { return chess.moves({ square: sq, verbose: true }); }
function interactive() { return !S.over && !S.pending && !S.loading && !S.promo && chess.turn() === S.human; }

function renderBoard() {
  const el = $('board'); el.innerHTML = '';
  const last = moves[moves.length - 1];
  const tg = S.sel ? targets(S.sel) : [];
  let checkSq = null;
  if (chess.isCheck()) for (const row of chess.board()) for (const p of row) if (p && p.type === 'k' && p.color === chess.turn()) checkSq = p.square;
  for (let r = 0; r < 8; r++) for (let c = 0; c < 8; c++) {
    const f = flipped() ? 7 - c : c, rk = flipped() ? r : 7 - r;   // rk: 0 = rank 1
    const sq = 'abcdefgh'[f] + (rk + 1);
    const d = document.createElement('div');
    d.className = 'sq' + ((f + rk) % 2 === 0 ? ' d' : '');
    d.dataset.sq = sq;
    const m = tg.find((t) => t.to === sq);
    if (last && (sq === last.from || sq === last.to)) d.classList.add('last');
    if (sq === S.sel) d.classList.add('sel');
    if (sq === checkSq) d.classList.add('chk');
    if (S.hint && (sq === S.hint.from || sq === S.hint.to)) d.classList.add('hint');
    if (m) d.classList.add('dot', ...(m.captured ? ['cap'] : []));
    const p = chess.get(sq);
    if (p) { const img = document.createElement('img'); img.alt = ''; img.draggable = false; img.src = `/static/pieces/${p.color}${p.type.toUpperCase()}.svg`; d.append(img); }
    if (c === 0) { const i = document.createElement('i'); i.className = 'r'; i.textContent = rk + 1; d.append(i); }
    if (r === 7) { const i = document.createElement('i'); i.className = 'f'; i.textContent = 'abcdefgh'[f]; d.append(i); }
    el.append(d);
  }
  if (S.promo) {
    const box = document.createElement('div'); box.id = 'promo';
    for (const t of ['q', 'r', 'b', 'n']) {
      const b = document.createElement('button'); b.title = { q: 'Queen', r: 'Rook', b: 'Bishop', n: 'Knight' }[t];
      b.innerHTML = `<img alt="${b.title}" src="/static/pieces/${S.human}${t.toUpperCase()}.svg">`;
      b.onclick = () => { const { from, to } = S.promo; S.promo = null; humanMove(from, to, t); };
      box.append(b);
    }
    const x = document.createElement('button'); x.textContent = 'x'; x.setAttribute('aria-label', 'Cancel');
    x.onclick = () => { S.promo = null; S.sel = null; render(); }; box.append(x);
    el.append(box);
  }
}

// click + drag (pointer events cover mouse and touch)
let drag = null;
$('board').addEventListener('pointerdown', (e) => {
  const sqEl = e.target.closest('.sq'); if (!sqEl || !interactive()) return;
  const sq = sqEl.dataset.sq;
  if (S.sel && targets(S.sel).some((t) => t.to === sq)) { tryMove(S.sel, sq); return; }
  const p = chess.get(sq);
  if (p && p.color === S.human) {
    S.sel = sq; S.hint = null; render();
    const img = $('board').querySelector(`[data-sq="${sq}"] img`);
    drag = { sq, x: e.clientX, y: e.clientY, img, ghost: null };
    try { $('board').setPointerCapture(e.pointerId); } catch { /* ignore */ }
  } else { S.sel = null; render(); }
});
$('board').addEventListener('pointermove', (e) => {
  if (!drag) return;
  if (!drag.ghost && Math.hypot(e.clientX - drag.x, e.clientY - drag.y) > 5 && drag.img) {
    const g = drag.img.cloneNode(); g.className = 'ghost'; g.style.width = drag.img.getBoundingClientRect().width + 'px';
    document.body.append(g); drag.ghost = g; drag.img.style.opacity = '.3';
  }
  if (drag.ghost) { drag.ghost.style.left = e.clientX + 'px'; drag.ghost.style.top = e.clientY + 'px'; }
});
const endDrag = (e) => {
  if (!drag) return;
  const d = drag; drag = null;
  if (!d.ghost) return;
  d.ghost.remove();
  const t = document.elementFromPoint(e.clientX, e.clientY);
  const to = t && t.closest && t.closest('.sq') ? t.closest('.sq').dataset.sq : null;
  if (to && to !== d.sq && targets(d.sq).some((m) => m.to === to)) tryMove(d.sq, to); else render();
};
$('board').addEventListener('pointerup', endDrag);
$('board').addEventListener('pointercancel', () => { if (drag) { if (drag.ghost) drag.ghost.remove(); drag = null; render(); } });

function tryMove(from, to) {
  if (targets(from).some((m) => m.to === to && m.promotion)) { S.promo = { from, to }; render(); return; }
  humanMove(from, to);
}

// ---- moves / game flow -----------------------------------------------------------
function push(from, to, promotion) {
  let m; try { m = chess.move({ from, to, promotion }); } catch { return null; }
  if (!m) return null;
  moves.push({ uci: from + to + (m.promotion || ''), san: m.san, from, to });
  return m;
}

function humanMove(from, to, promotion) {
  if (!push(from, to, promotion)) { render(); return; }
  S.sel = null; S.hint = null; refreshOver(); render(); botMove();
}

function refreshOver(apiReason) {
  let reason = null, result = '1/2-1/2';
  if (S.resigned) { reason = 'resignation'; result = S.resigned === 'w' ? '0-1' : '1-0'; }
  else if (chess.isCheckmate()) { reason = 'checkmate'; result = chess.turn() === 'w' ? '0-1' : '1-0'; }
  else if (chess.isStalemate()) reason = 'stalemate';
  else if (chess.isInsufficientMaterial()) reason = 'insufficient_material';
  else if (chess.isThreefoldRepetition()) reason = 'threefold_repetition';
  else if (chess.isDrawByFiftyMoves()) reason = 'fifty_moves';
  else if (apiReason) { reason = apiReason; if (reason === 'checkmate') result = chess.turn() === 'w' ? '0-1' : '1-0'; }
  S.over = reason ? { reason, result } : null;
  if (S.over) recordGame();
}

async function botMove() {
  if (S.over || S.loading || chess.turn() === S.human) return;
  const id = ++S.req; S.abort && S.abort.abort(); S.abort = new AbortController();
  S.pending = true; render();
  try {
    const res = await api.botMove({ start_fen: null, moves: moves.map((m) => m.uci), nodes: nodes(), temperature: 0 }, S.abort.signal);
    if (id !== S.req) return;
    S.pending = false;
    if (!push(res.move.slice(0, 2), res.move.slice(2, 4), res.move[4])) throw new Error('illegal bot move ' + res.move);
    setEval(res.eval); refreshOver(res.game_over);
  } catch (e) {
    if (e.name === 'AbortError' || id !== S.req) return;
    S.pending = false; msg(`Bot move failed: ${e.message}`);
  }
  render();
}

// Pawn-unit eval from White's side: "+0.6", "-2.4", "+12" (>= 10 pawns: no decimal), "+#"/"-#" only for mate (|q| = 1).
function evalNumber(ev) {
  const q = ev.white_score * 2 - 1;
  if (Math.abs(q) >= 0.9995) return q > 0 ? '+#' : '-#';
  const p = (Number.isFinite(ev.cp_white) ? ev.cp_white : q * 500) / 100;
  const t = Math.abs(p) >= 10 ? Math.round(Math.abs(p)).toString() : Math.abs(p).toFixed(1);
  return (t === '0.0' ? '' : p >= 0 ? '+' : '-') + t;
}

function setEval(ev) {
  if (!ev || typeof ev.white_score !== 'number') return;
  S.evalNum = evalNumber(ev);
  S.evalText = `Eval ${S.evalNum} (White)`;
  S.whiteScore = Math.min(Math.max(ev.white_score, 0), 1);
}

function cancelBot() { S.req++; S.abort && S.abort.abort(); S.abort = null; S.pending = false; }

function newGame(color) {
  cancelBot(); chess = new Chess(); moves = [];
  S.human = color === 'random' ? (Math.random() < 0.5 ? 'w' : 'b') : color;
  Object.assign(S, { over: null, resigned: null, sel: null, hint: null, promo: null, evalText: '', evalNum: '', whiteScore: 0.5 });
  gm = { undo: false, hint: false, changed: false, rec: null, text: '' };
  render(); botMove();
}

const canUndo = () => !S.loading && moves.length > (S.human === 'w' ? 0 : 1) && (S.over || chess.turn() === S.human || S.pending);
function undo() {
  if (!canUndo()) return;
  const wasBotTurn = chess.turn() !== S.human && !S.over;
  const n = wasBotTurn ? 1 : 2;
  cancelBot(); gm.undo = true; retractRecord();
  for (let i = 0; i < n && moves.length > (S.human === 'w' ? 0 : 1); i++) { chess.undo(); moves.pop(); }
  Object.assign(S, { over: null, resigned: null, sel: null, hint: null }); S.evalText = ''; S.evalNum = '';
  render();
}

async function hint() {
  if (!interactive()) return;
  gm.hint = true;
  try {
    const r = await api.analyze({ start_fen: null, moves: moves.map((m) => m.uci), nodes: Math.min(200, S.maxNodes) });
    if (!r.move) return;
    S.hint = { from: r.move.slice(0, 2), to: r.move.slice(2, 4) }; setEval(r.eval); msg(`Hint: ${r.san}`);
  } catch (e) { msg(`Hint failed: ${e.message}`); }
  render();
}

function resign() {
  if (S.over || !moves.length || !window.confirm('Resign this game?')) return;
  cancelBot(); S.resigned = S.human; refreshOver(); render();
}

function msg(t) { $('msg').textContent = t; clearTimeout(msg.t); msg.t = setTimeout(() => { $('msg').textContent = ''; }, 4000); }

async function copyPgn() {
  const c = new Chess(); for (const m of moves) c.move({ from: m.from, to: m.to, promotion: m.uci[4] });
  const name = `ChessNet (${(S.model || '?').replace(/\.pt$/, '')})`;
  c.setHeader('White', S.human === 'w' ? 'You' : name); c.setHeader('Black', S.human === 'b' ? 'You' : name);
  if (S.over) c.setHeader('Result', S.over.result);
  try { await navigator.clipboard.writeText(c.pgn()); msg('PGN copied'); } catch { msg('Copy failed'); }
}

// ---- Elo ---------------------------------------------------------------------------
// Three sources, best first:
//   engine: rating from matches against Stockfish 19 at calibrated strength levels (scripts/sf_match.py), with a
//           FIDE estimate derived from it (scripts/sf_to_elo.py). Shown as "FIDE ≈x (est.) · Elo y ±ci".
//   game:   human-calibrated move-quality rating (chessnet.gamerating), for models without engine matches.
//   puzzle: puzzle rating (chessnet.elo), last resort.
// Each is a {nodes: {elo, ci95, ...}} map so botEloAt() can interpolate it.
const curModel = () => S.models.find((x) => x.name === S.model);
function mapOf(m, f) {
  if (!m || !m.elo) return null;
  const out = {};
  for (const [n, v] of Object.entries(m.elo)) { const d = v ? f(v) : null; if (d && Number.isFinite(d.elo)) out[n] = d; }
  return Object.keys(out).length ? out : null;
}
const gameMap = (m, tc = 'rapid', key = 'chesscom') => mapOf(m, (v) => {
  const g = v.game && v.game[tc]; if (!g || !Number.isFinite(g[key])) return null;
  const ci = key === 'chesscom' && Number.isFinite(g.lo) && Number.isFinite(g.hi) ? (g.hi - g.lo) / 2 : null;
  return { elo: g[key], ci95: ci, censored: null, puzzles: null, extrapolated: !!g.extrapolated };
});
const engineMap = (m, key = 'elo') => mapOf(m, (v) => {
  const e = v.engine; if (!e || !Number.isFinite(e[key])) return null;
  return { elo: e[key], ci95: key === 'fide' ? e.fide_range : e.ci95, censored: null, puzzles: null };
});
const puzzleMap = (m) => mapOf(m, (v) => (Number.isFinite(v.elo) ? v : null));
function botRating(m, n) {           // -> {est, scale, engine?} | null
  const f = botEloAt(engineMap(m, 'fide'), n);
  if (f) return { est: f, scale: 'fide', engine: botEloAt(engineMap(m, 'elo'), n) };
  const g = botEloAt(gameMap(m), n);
  if (g) return { est: g, scale: 'chesscom_rapid' };
  const p = botEloAt(puzzleMap(m), n);
  return p ? { est: p, scale: 'puzzle' } : null;
}
const currentBotElo = () => botRating(curModel(), nodes());
const sym = (e) => (e.censored === 'above' ? '≥' : e.censored === 'below' ? '≤' : e.kind === 'interpolated' ? '~' : '≈');
const shortElo = (e, round = 1) => `${sym(e)}${Math.round(e.elo / round) * round}`;
const SCALE_NAME = { fide: 'FIDE (est.)', chesscom_rapid: 'Elo (est.)', puzzle: 'puzzle rating' };
const modelLabel = (m, n) => {
  const r = botRating(m, n);
  const tag = r ? (r.scale === 'fide' ? `FIDE ${shortElo(r.est, 10)}` : `${shortElo(r.est)}${r.scale === 'puzzle' ? ' puzzle' : ''}`) : '';
  return `${m.name.replace(/\.pt$/, '')} · ${m.step == null ? 'step ?' : 'step ' + (m.step >= 1000 ? Math.round(m.step / 1000) + 'k' : m.step)}` +
    (r ? ` · ${tag} @${n}` : '');
};

function where(est) {
  if (est.kind === 'interpolated') return ` Interpolated between ${est.lo} and ${est.hi} nodes.`;
  if (est.kind === 'clamped') return ` Measured at ${est.lo} nodes (nearest to ${est.nodes}).`;
  return '';
}

function crossChecks(m, n) {
  const parts = [];
  const lr = botEloAt(gameMap(m, 'rapid', 'lichess'), n), lb = botEloAt(gameMap(m, 'blitz', 'lichess'), n);
  if (lr || lb) parts.push(`human move-quality estimate: Lichess ${lr ? 'rapid ' + shortElo(lr) : ''}${lr && lb ? ', ' : ''}${lb ? 'blitz ' + shortElo(lb) : ''}`);
  const p = botEloAt(puzzleMap(m), n); if (p) parts.push(`puzzle rating ${shortElo(p)}`);
  return parts;
}

function engineTooltip(m, n, r) {
  const e = (m.elo[String(r.engine.lo)] || {}).engine || {};
  const rec = r.engine.kind === 'exact' && Number.isFinite(e.games) ? ` from ${e.games} games (+${e.w} =${e.d} −${e.l})` : '';
  const lines = [
    `Elo ${Math.round(r.engine.elo)}${r.engine.ci95 != null ? ' ±' + Math.round(r.engine.ci95) : ''} (95%)${rec} against Stockfish 19 at calibrated strength levels (UCI_Elo, CCRL 40/4 scale).`,
    `FIDE estimate ${shortElo(r.est, 10)} ±${Math.round(r.est.ci95 || 0)}: Elo minus ~60, a judgement-based translation (engine lists and FIDE roughly coincide at this level; humans at classical time controls exploit long-term weaknesses a bit better).`,
  ];
  const cc = crossChecks(m, n); if (cc.length) lines.push('Cross-checks: ' + cc.join(' · ') + '.');
  return lines.join(' ') + where(r.est);
}

function gameTooltip(m, n, est) {
  const parts = [];
  if (est.ci95 != null) parts.push(`95% range ±${Math.round(est.ci95)}`);
  parts.push(...crossChecks(m, n));
  let how = 'Estimate from the bot\'s move quality (judged by Stockfish lines from the Lichess eval database) compared with rated Lichess players on the same positions. Approximate; the bot has no clock.';
  how += where(est);
  const gm = gameMap(m) || {};
  if ([est.lo, est.hi].some((k) => gm[k] && gm[k].extrapolated)) how += ' Beyond the range of the human data: extrapolated.';
  return parts.join(' · ') + '. ' + how;
}

function ratedGames() {           // the player's rated games on the best scale that has any (FIDE > game > puzzle)
  const all = store.get(GAMES_KEY, []).filter((g) => g.rated && Number.isFinite(g.bot_elo));
  for (const scale of ['fide', 'chesscom_rapid']) {
    const games = all.filter((g) => g.scale === scale);
    if (games.length) return { games, scale };
  }
  return { games: all.filter((g) => (g.scale || 'puzzle') === 'puzzle'), scale: 'puzzle' };
}

function renderElo() {
  const m = curModel(), r = currentBotElo();
  const box = $('bot-elo');
  if (!r) { box.textContent = 'Bot rating: not measured'; box.title = describeBotElo(null, S.note); }
  else if (r.scale === 'fide') {
    const e = r.engine;
    box.textContent = `Bot: FIDE ${shortElo(r.est, 10)} (est.)` + (e ? ` · Elo ${Math.round(e.elo)}${e.ci95 != null ? ' ±' + Math.round(e.ci95) : ''}` : '');
    box.title = e ? engineTooltip(m, nodes(), r) : '';
  } else if (r.scale === 'chesscom_rapid') { box.textContent = `Bot ${shortElo(r.est)} Elo (est.)`; box.title = gameTooltip(m, nodes(), r.est); }
  else { box.textContent = `Bot ${formatBotElo(r.est)} (puzzle est.)`; box.title = describeBotElo(r.est, S.note); }
  for (const o of $('model').options) { const mm = S.models.find((x) => x.name === o.value); if (mm) o.textContent = modelLabel(mm, nodes()); }
  const { games, scale } = ratedGames();
  const y = $('you-elo'); y.textContent = '';
  if (!games.length) y.append('You: no rated games yet');
  else { const pr = estimatePlayerRating(games); y.append(`You ≈ ${Math.round(pr.rating)} ± ${Math.round(pr.ci95)} ${SCALE_NAME[scale]} (${pr.n} rated game${pr.n === 1 ? '' : 's'}) · `); }
  if (store.get(GAMES_KEY, []).length) {
    const b = document.createElement('button'); b.className = 'link'; b.textContent = 'reset';
    b.onclick = () => { if (window.confirm('Reset your rating estimate and game history?')) { try { localStorage.removeItem(GAMES_KEY); } catch { /* ignore */ } renderElo(); } };
    y.append(b);
  }
}

function recordGame() {
  if (!S.over || gm.rec) return;
  const o = S.over;
  const score = o.result === '1/2-1/2' ? 0.5 : (o.result === '1-0') === (S.human === 'w') ? 1 : 0;
  const cur = currentBotElo(), botElo = cur ? Math.round(cur.est.elo) : null, scale = cur ? cur.scale : null;
  const rated = isRated({ botElo, usedUndo: gm.undo, usedHint: gm.hint, settingsChanged: gm.changed, plies: moves.length });
  const rec = { id: Date.now(), date: new Date().toISOString(), model: S.model, nodes: nodes(), bot_elo: botElo, scale, score, moves: Math.ceil(moves.length / 2), rated };
  const games = store.get(GAMES_KEY, []); games.push(rec); store.set(GAMES_KEY, games.slice(-500));
  gm.rec = rec.id;
  const why = botElo == null ? 'no bot Elo for this model' : gm.undo ? 'undo used' : gm.hint ? 'hint used' : gm.changed ? 'settings changed mid-game' : 'under 10 moves';
  const rr = estimatePlayerRating(ratedGames().games);
  const est2 = rr.n ? ` Your estimate: ${Math.round(rr.rating)} ± ${Math.round(rr.ci95)}.` : '';
  gm.text = rated ? ` Rated game.${est2}` : ` Unrated (${why}).${est2}`;
}

function retractRecord() {
  if (!gm.rec) return;
  store.set(GAMES_KEY, store.get(GAMES_KEY, []).filter((g) => g.id !== gm.rec)); gm.rec = null; gm.text = '';
}

// ---- rendering ------------------------------------------------------------------------
function render() {
  renderBoard();
  let t;
  if (S.over) {
    const w = S.over.result === '1/2-1/2' ? 'Draw' : (S.over.result === '1-0') === (S.human === 'w') ? 'You win' : 'You lose';
    t = `${w}: ${REASONS[S.over.reason] || S.over.reason} (${S.over.result}).${gm.text}`;
  } else if (S.loading) t = 'Loading model…';
  else if (S.pending) t = 'Bot is thinking…';
  else t = 'Your turn' + (chess.isCheck() ? ' (check)' : '');
  $('status').textContent = t;
  $('eval').textContent = S.evalText;
  const bar = $('evalbar');
  bar.classList.toggle('off', !prefs.evalbar); bar.classList.toggle('flip', flipped());
  $('evalfill').style.height = `${(S.whiteScore * 100).toFixed(1)}%`;
  bar.title = S.evalText || 'Eval bar';
  const num = $('evalnum'), whiteAhead = S.whiteScore >= 0.5;
  num.textContent = S.evalNum;
  num.className = (whiteAhead ? 'w' : 'b') + (whiteAhead !== flipped() ? ' bot' : ' top');
  const box = $('moves'); box.textContent = '';
  for (let i = 0; i < moves.length; i += 2) box.append(`${i / 2 + 1}. ${moves[i].san}${moves[i + 1] ? ' ' + moves[i + 1].san : ''}  `);
  box.scrollTop = box.scrollHeight;
  $('undo').disabled = !canUndo();
  $('hint').disabled = !interactive();
  $('resign').disabled = !!S.over || !moves.length;
  renderElo();
}

function buildStrength() {
  const sel = $('strength'); sel.innerHTML = '';
  for (const n of NODES.filter((n) => n <= S.maxNodes)) {
    const o = document.createElement('option'); o.value = n; o.textContent = n === 0 ? 'Instant (0 nodes)' : `${n} nodes`; sel.append(o);
  }
  sel.value = NODES.includes(Number(prefs.strength)) ? prefs.strength : 400;
  if (!sel.value) sel.selectedIndex = sel.options.length - 1;
}

async function refreshModels() {
  try {
    const m = await api.getModels();
    S.models = m.models || []; S.note = m.elo_note ?? null; S.model = S.model || m.current;
    const sel = $('model'); sel.innerHTML = '';
    for (const x of S.models) { const o = document.createElement('option'); o.value = x.name; sel.append(o); }
    if (S.model) sel.value = S.model;
  } catch (e) { msg(`Could not list models: ${e.message}`); }
}

async function changeModel(name) {
  if (name === S.model) return;
  if (!S.over && moves.length) gm.changed = true;
  const prev = S.model; cancelBot(); S.loading = true; render();
  try { const r = await api.loadModel(name); S.model = r.name; }
  catch (e) { msg(`Could not load model: ${e.message}`); $('model').value = prev || ''; }
  S.loading = false; render(); botMove();
}

$('new-w').onclick = () => newGame('w'); $('new-b').onclick = () => newGame('b'); $('new-r').onclick = () => newGame('random');
$('undo').onclick = undo; $('hint').onclick = hint; $('resign').onclick = resign; $('copy').onclick = copyPgn;
$('model').onchange = (e) => changeModel(e.target.value);
$('evalbar-on').checked = !!prefs.evalbar;
$('evalbar-on').onchange = (e) => { prefs.evalbar = e.target.checked; store.set(PREFS_KEY, prefs); render(); };
$('strength').onchange = (e) => { if (!S.over && moves.length) gm.changed = true; prefs.strength = Number(e.target.value); store.set(PREFS_KEY, prefs); render(); };

(async function init() {
  buildStrength(); render();
  try { const st = await api.getStatus(); S.maxNodes = st.max_nodes ?? S.maxNodes; S.model = st.model; buildStrength(); }
  catch (e) { msg(`Cannot reach server: ${e.message}`); }
  await refreshModels();
  newGame('w');
})();
