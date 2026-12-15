/* Alpha Chess Master dashboard. All chess logic lives in the Python engine; this file only
   displays what /api returns and sends the user's choices back. */
(() => {
'use strict';
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));
const sleep = ms => new Promise(r => setTimeout(r, ms));
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const S = { st: null, A: null, N: null, evalData: null, running: false, sel: null, flipped: false, tab: 'play',
            tree: { which: 'completed', meta: null, kids: new Map(), brief: new Map(), open: new Set(), selected: null } };
const GLYPH = { k:'♚', q:'♛', r:'♜', b:'♝', n:'♞', p:'♟' };   // same glyph for both colours, coloured by CSS
const VS15 = '\uFE0E';
const MATE = 30000, MATE_BOUND = MATE - 129;

/* ---------------------------------------------------------------- helpers */
async function api(path, body) {
  const opt = body === undefined ? {} : { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) };
  const res = await fetch(path, opt);
  let data = null;
  try { data = await res.json(); } catch (e) { /* non-JSON */ }
  if (!res.ok) throw new Error((data && data.error) || `Request failed (${res.status})`);
  return data;
}
function toast(msg, ok = false) {
  const t = document.createElement('div');
  t.className = 'toast' + (ok ? ' ok' : ''); t.textContent = msg;
  $('#toasts').appendChild(t); setTimeout(() => t.remove(), ok ? 3000 : 7000);
}
const guard = fn => async (...a) => { try { await fn(...a); } catch (e) { toast(e.message); } };
function fmtCp(cp) {
  if (cp === null || cp === undefined) return '–';
  if (Math.abs(cp) > MATE_BOUND) { const m = Math.floor((MATE - Math.abs(cp) + 1) / 2); return (cp > 0 ? '#' : '#-') + m; }
  return (cp > 0 ? '+' : '') + (cp / 100).toFixed(2);
}
const whiteOf = (cp, stm) => (cp === null || cp === undefined) ? null : (stm === 'white' || stm === 'w' ? cp : -cp);
const clampCp = cp => Math.max(-1500, Math.min(1500, cp));
const fmtNum = n => n === null || n === undefined ? '–' : Number(n).toLocaleString('en-US');
const pct = x => (100 * x).toFixed(1) + '%';
const signCls = v => v > 0 ? 'pos' : v < 0 ? 'neg' : '';

/* ---------------------------------------------------------------- board */
function renderBoard(host, pieces, o = {}) {
  const flipped = !!o.flipped;
  host.innerHTML = '';
  const files = 'abcdefgh';
  for (let i = 0; i < 64; i++) {
    const r = flipped ? Math.floor(i / 8) : 7 - Math.floor(i / 8);
    const f = flipped ? 7 - (i % 8) : i % 8;
    const name = files[f] + (r + 1);
    const d = document.createElement('div');
    d.className = 'sq ' + ((f + r) % 2 === 0 ? 'd' : 'l'); d.dataset.sq = name;
    if (o.last && (o.last.slice(0, 2) === name || o.last.slice(2, 4) === name)) d.classList.add('last');
    if (o.selected === name) d.classList.add('sel');
    if (o.check === name) d.classList.add(o.mate ? 'mate' : 'check');
    if (o.hint && (o.hint.slice(0, 2) === name || o.hint.slice(2, 4) === name)) d.classList.add('hint');
    const p = pieces[name];
    if (o.targets && o.targets.has(name)) { d.classList.add('tgt'); if (p) d.classList.add('cap'); }
    if (p) { const s = document.createElement('span'); s.className = 'pc ' + (p === p.toUpperCase() ? 'w' : 'b'); s.textContent = GLYPH[p.toLowerCase()] + VS15; d.appendChild(s); }
    if (!o.mini) {
      if (i % 8 === 0) { const c = document.createElement('span'); c.className = 'co r'; c.textContent = r + 1; d.appendChild(c); }
      if (i >= 56) { const c = document.createElement('span'); c.className = 'co f'; c.textContent = files[f]; d.appendChild(c); }
    }
    host.appendChild(d);
  }
}
function fenPieces(fen) {
  const out = {}, rows = fen.split(' ')[0].split('/');
  rows.forEach((row, i) => { let f = 0; for (const ch of row) { if (/\d/.test(ch)) f += +ch; else { out['abcdefgh'[f] + (8 - i)] = ch; f++; } } });
  return out;
}

function drawPlay() {
  const st = S.st; if (!st) return;
  const targets = new Set();
  if (S.sel) st.legal_moves.filter(m => m.from === S.sel).forEach(m => targets.add(m.to));
  let hint = null;
  if ($('#p-hint').checked && S.A && S.A.state === 'done' && !S.A.stale && S.A.best_move && !S.A.best_move_is_fallback) hint = S.A.best_move;
  const mate = st.outcome && st.outcome.status === 'checkmate';
  renderBoard($('#board'), st.pieces, { flipped: S.flipped, selected: S.sel, targets, last: st.last_move, check: st.check_square, mate, hint });
  const chip = $('#turn-chip');
  chip.textContent = st.outcome ? 'Game over' : (st.turn === 'white' ? 'White to move' : 'Black to move') + (st.in_check ? ' – check' : '');
  chip.className = 'chip ' + (st.outcome ? 'bad' : st.in_check ? 'warn' : '');
  $('#status-text').textContent = st.outcome ? st.outcome.reason : (st.history.history_complete ? '' : 'History before this position is unknown (FEN start).');
  const ml = $('#movelist'); ml.innerHTML = '';
  st.san_history.forEach((m, i) => {
    if (i % 2 === 0) { const n = document.createElement('span'); n.className = 'n'; n.textContent = (i / 2 + 1) + '.'; ml.appendChild(n); }
    const s = document.createElement('span'); s.textContent = m; ml.appendChild(s);
  });
  ml.scrollTop = ml.scrollHeight;
  $('#btn-undo').disabled = !st.can_undo || S.running; $('#btn-redo').disabled = !st.can_redo || S.running;
  const cb = $('#claim-box'); cb.innerHTML = '';
  if (st.claims.length) {
    const kinds = [...new Set(st.claims.map(c => c.kind))];
    kinds.forEach(k => {
      const b = document.createElement('button');
      const c = st.claims.find(x => x.kind === k);
      b.textContent = 'Claim draw: ' + k.replace(/_/g, ' ') + (c.intended_move ? ` (intended ${c.intended_move})` : '');
      b.onclick = guard(async () => { S.st = await api('/api/claim', { kind: k }); refreshAll(); });
      cb.appendChild(b);
    });
  }
  drawReading();
  drawNeural();
}
function drawReading() {
  const el = $('#play-reading'), A = S.A;

  if (!A || A.state === 'none') {
    el.innerHTML = '<span class="muted">No analysis yet.</span>';
    return;
  }

  if (A.state === 'running') {
    const last = A.iterations[A.iterations.length - 1];
    el.innerHTML = `Searching… depth ${last ? last.depth : 0} of ${A.requested_depth}` +
      (last ? ` · best <b>${esc(last.pv[0] || '')}</b> · ${fmtCp(whiteOf(last.score, S.st.turn))}` : '');
    return;
  }

  const sc = whiteOf(A.score, A.side_to_move);

  if (A.applied) {
    el.innerHTML = `Engine played <b>${esc(A.best_move_san || '')}</b> · <span class="${signCls(sc)}">${fmtCp(sc)}</span> <span class="muted">(White’s view)</span> · depth ${A.completed_depth}/${A.requested_depth} · ${fmtNum(A.total_nodes)} nodes`;
    return;
  }

  el.innerHTML = `<span class="big-score ${signCls(sc)}">${fmtCp(sc)}</span> <span class="muted">White’s view</span><br>` +
    `Best <b>${esc(A.best_move_san || '–')}</b> · depth ${A.completed_depth}/${A.requested_depth} · ${fmtNum(A.total_nodes)} nodes` +
    (A.completed ? '' : `<br><span class="neg">${A.status === 'cancelled' ? 'Cancelled' : 'Limit reached'}: depth ${A.completed_depth} was the last completed.</span>`) +
    (A.stale ? '<br><span class="neg">Stale: the position has changed since this analysis.</span>' : '');
}
function drawNeural() {
  const el = $('#neural-reading');
  const N = S.N;

  if (!N) {
    el.innerHTML = '<span class="muted">Click "Suggest move" to rank legal moves.</span>';
    return;
  }

  if (!S.st || N.fen !== S.st.fen) {
    el.innerHTML = '<span class="neg">Position changed. Click "Suggest move" again.</span>';
    return;
  }

  if (!N.recommendations.length) {
    el.innerHTML = '<span class="muted">No legal moves.</span>';
    return;
  }

  el.innerHTML =
    '<div class="muted">CNN move ranking · higher score = preferred</div>' +
    '<ol>' + N.recommendations.map(m =>
      `<li><b>${esc(m.san)}</b> <span class="muted">(${esc(m.uci)}) · ${m.score >= 0 ? '+' : ''}${m.score.toFixed(3)}</span></li>`
    ).join('') + '</ol>' +
    `<div class="muted">Top recommendation: <b>${esc(N.recommendations[0].san)}</b></div>`;
}
/* ---------------------------------------------------------------- game actions */
async function refreshState() { S.st = await api('/api/state'); S.sel = null; }
async function refreshAll() {
  await refreshState(); drawPlay(); updateChips();
  try { S.evalData = await api('/api/eval'); drawEvalBar(); if (S.tab === 'eval') drawEval(); } catch (e) { /* game over etc. */ }
  if (S.tab === 'position') drawPosition();
  if (S.tab === 'analysis') drawAnalysis();
}
function drawEvalBar() {
  if (!S.evalData) return;
  const cp = S.evalData.final_white;
  const frac = 1 / (1 + Math.exp(-cp / 250));
  $('#evalbar-fill').style.height = (100 * frac).toFixed(1) + '%';
  $('#evalbar').title = `Static evaluation ${fmtCp(cp)} (White’s perspective, from the evaluator)`;
}
function promotionChoice(cands) {
  return new Promise(res => {
    const dlg = document.createElement('dialog'); const box = document.createElement('div'); box.className = 'promo';
    cands.forEach(m => { const b = document.createElement('button'); b.textContent = GLYPH[m.promotion] + VS15; b.title = m.san; b.onclick = () => { dlg.close(); res(m.uci); }; box.appendChild(b); });
    dlg.appendChild(box); document.body.appendChild(dlg); dlg.addEventListener('close', () => dlg.remove()); dlg.showModal();
  });
}
const onSquare = guard(async sq => {
  const st = S.st; if (!st || st.outcome || S.running) return;
  if ($('#p-auto').checked && st.turn !== st.player_color) return;     // the engine's turn
  if (S.sel) {
    const c = st.legal_moves.filter(m => m.from === S.sel && m.to === sq);
    if (c.length) { const uci = c[0].promotion ? await promotionChoice(c) : c[0].uci; await doMove(uci); return; }
  }
  S.sel = st.legal_moves.some(m => m.from === sq) ? sq : null; drawPlay();
});
async function doMove(uci) {
  S.st = await api('/api/move', { uci }); S.sel = null; S.A = null;
  await refreshAll(); await maybeEngine();
}
async function maybeEngine() {
  const st = S.st;
  if ($('#p-auto').checked && !st.outcome && st.turn !== st.player_color && !S.running) await startAnalysis({ play: true });
}
function settings() {
  const t = parseFloat($('#s-time').value) || 0, n = parseInt($('#s-nodes').value) || 0;
  return { depth: parseInt($('#s-depth').value) || 4, time_ms: t > 0 ? Math.round(t * 1000) : null, node_limit: n > 0 ? n : null,
           exact_root_scores: $('#s-exact').checked, tt_score_reuse: $('#s-ttreuse').checked };
}
function updateChips() {
  const c = $('#run-chip'); $('#btn-stop').disabled = !S.running; $('#btn-analyze').disabled = S.running;
  if (S.running) { c.textContent = 'searching'; c.className = 'chip run'; return; }
  const A = S.A;
  if (A && A.state === 'done') { c.textContent = A.completed ? 'completed' : (A.status === 'cancelled' ? 'cancelled' : 'limit reached'); c.className = 'chip ' + (A.completed ? 'ok' : 'warn'); }
  else { c.textContent = 'idle'; c.className = 'chip idle'; }
}
async function startAnalysis(extra = {}) {
  if (S.running) return;
  const body = Object.assign(settings(), extra);
  await api('/api/analyze', body);
  S.running = true; S.A = { state: 'running', iterations: [], requested_depth: body.depth }; updateChips(); drawPlay();
  try {
    for (;;) {
      await sleep(200);
      const A = await api('/api/analysis'); S.A = A;
      if (A.state === 'running') { drawReading(); if (S.tab === 'analysis') drawAnalysis(); if (S.tab === 'graphs') drawGraphs(); continue; }
      break;
    }
  } finally { S.running = false; }
  updateChips(); drawPlay();
  if (S.tab === 'analysis') drawAnalysis();
  if (S.tab === 'graphs') drawGraphs();
  if (extra.trace) await loadTree();
  if (extra.play && S.A.state === 'done' && !S.A.stale && S.A.completed_depth > 0 && S.A.status !== 'cancelled') {
    S.st = await api('/api/apply', {}); S.A.applied = true; S.A.stale = true; await refreshAll();
  }
}

/* ---------------------------------------------------------------- charts (inline SVG) */
function niceTicks(lo, hi, n = 5) {
  if (lo === hi) { lo -= 1; hi += 1; }
  const raw = (hi - lo) / n, mag = Math.pow(10, Math.floor(Math.log10(raw))), norm = raw / mag;
  const step = (norm < 1.5 ? 1 : norm < 3 ? 2 : norm < 7 ? 5 : 10) * mag;
  const out = []; for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(+v.toFixed(10));
  return out;
}
function svgWrap(w, h, inner) { return `<svg viewBox="0 0 ${w} ${h}" width="100%" role="img" preserveAspectRatio="xMidYMid meet">${inner}</svg>`; }
function hbars(items, o = {}) {      // diverging horizontal bars: items [{label, v, tip, color?}]
  const W = 620, rowH = 25, padL = o.padL || 110, padR = 64, top = 8, H = top + items.length * rowH + 26;
  const vals = items.map(i => i.v); let lo = Math.min(0, ...vals), hi = Math.max(0, ...vals); if (lo === hi) hi = lo + 1;
  const x = v => padL + (v - lo) / (hi - lo) * (W - padL - padR), zero = x(0);
  let s = niceTicks(lo, hi, 5).map(t => `<line class="grid" x1="${x(t)}" x2="${x(t)}" y1="${top}" y2="${H - 20}"/><text x="${x(t)}" y="${H - 6}" text-anchor="middle">${t}</text>`).join('');
  s += `<line class="axis" x1="${zero}" x2="${zero}" y1="${top}" y2="${H - 20}"/>`;
  items.forEach((it, i) => {
    const y = top + i * rowH, x1 = x(Math.min(0, it.v)), w = Math.max(1, Math.abs(x(it.v) - zero));
    const col = it.color || (it.v >= 0 ? 'var(--teal)' : 'var(--coral)');
    s += `<g><title>${esc(it.tip || it.label + ': ' + it.v)}</title><text class="lab" x="${padL - 8}" y="${y + 16}" text-anchor="end">${esc(it.label)}</text>` +
         `<rect x="${x1}" y="${y + 4}" width="${w}" height="${rowH - 9}" rx="3" fill="${col}" ${it.dash ? 'fill-opacity=".35" stroke="' + col + '" stroke-dasharray="4 3"' : ''}/>` +
         `<text class="val" x="${it.v >= 0 ? x(it.v) + 5 : x(it.v) - 5}" y="${y + 16}" text-anchor="${it.v >= 0 ? 'start' : 'end'}">${esc(it.text ?? it.v)}</text></g>`;
  });
  return svgWrap(W, H, s);
}
function grouped(items, names, colors, o = {}) {   // items [{label, a, b}]
  const W = 620, rowH = 34, padL = o.padL || 110, padR = 56, top = 8, H = top + items.length * rowH + 40;
  const vals = items.flatMap(i => [i.a, i.b]); let lo = Math.min(0, ...vals), hi = Math.max(0, ...vals); if (lo === hi) hi = lo + 1;
  const x = v => padL + (v - lo) / (hi - lo) * (W - padL - padR), zero = x(0);
  let s = niceTicks(lo, hi, 5).map(t => `<line class="grid" x1="${x(t)}" x2="${x(t)}" y1="${top}" y2="${H - 36}"/><text x="${x(t)}" y="${H - 22}" text-anchor="middle">${t}</text>`).join('');
  s += `<line class="axis" x1="${zero}" x2="${zero}" y1="${top}" y2="${H - 36}"/>`;
  items.forEach((it, i) => {
    const y = top + i * rowH; s += `<text class="lab" x="${padL - 8}" y="${y + 20}" text-anchor="end">${esc(it.label)}</text>`;
    [['a', 0], ['b', 1]].forEach(([k, j]) => {
      const v = it[k], by = y + 3 + j * 13;
      s += `<g><title>${esc(it.label + ' – ' + names[j] + ': ' + v)}</title><rect x="${x(Math.min(0, v))}" y="${by}" width="${Math.max(1, Math.abs(x(v) - zero))}" height="11" rx="2" fill="${colors[j]}"/>` +
           `<text class="val" x="${v >= 0 ? x(v) + 4 : x(v) - 4}" y="${by + 9.5}" text-anchor="${v >= 0 ? 'start' : 'end'}" style="font-size:10.5px">${+v.toFixed(1)}</text></g>`;
    });
  });
  s += names.map((n, j) => `<rect x="${padL + j * 130}" y="${H - 14}" width="10" height="10" rx="2" fill="${colors[j]}"/><text x="${padL + j * 130 + 15}" y="${H - 5}">${esc(n)}</text>`).join('');
  return svgWrap(W, H, s);
}
function lines(series, o = {}) {      // series [{name,color,pts:[[x,y,tip]]}]
  const W = 620, H = 300, L = 58, R = 16, T = 14, B = 52;
  const xs = series.flatMap(s => s.pts.map(p => p[0])), ys = series.flatMap(s => s.pts.map(p => p[1]));
  if (!xs.length) return '<p class="muted">No data yet.</p>';
  let x0 = Math.min(...xs), x1 = Math.max(...xs); if (x0 === x1) { x0 -= 1; x1 += 1; }
  let y0 = o.ymin ?? Math.min(...ys), y1 = o.ymax ?? Math.max(...ys); if (y0 === y1) { y0 -= 1; y1 += 1; }
  const pad = (y1 - y0) * 0.08; if (o.ymin === undefined) y0 -= pad; if (o.ymax === undefined) y1 += pad;
  const X = v => L + (v - x0) / (x1 - x0) * (W - L - R), Y = v => H - B - (v - y0) / (y1 - y0) * (H - B - T);
  let s = niceTicks(y0, y1, 5).map(t => `<line class="grid" x1="${L}" x2="${W - R}" y1="${Y(t)}" y2="${Y(t)}"/><text x="${L - 6}" y="${Y(t) + 4}" text-anchor="end">${o.yfmt ? o.yfmt(t) : t}</text>`).join('');
  s += xs.filter((v, i, a) => a.indexOf(v) === i).sort((a, b) => a - b).map(v => `<text x="${X(v)}" y="${H - B + 16}" text-anchor="middle">${v}</text>`).join('');
  s += `<line class="axis" x1="${L}" x2="${W - R}" y1="${H - B}" y2="${H - B}"/><line class="axis" x1="${L}" x2="${L}" y1="${T}" y2="${H - B}"/>`;
  s += `<text x="${(L + W - R) / 2}" y="${H - B + 34}" text-anchor="middle">${esc(o.xlabel || 'Depth')}</text>`;
  s += `<text transform="translate(13 ${(T + H - B) / 2}) rotate(-90)" text-anchor="middle">${esc(o.ylabel || '')}</text>`;
  series.forEach(sr => {
    s += `<polyline fill="none" stroke="${sr.color}" stroke-width="2" points="${sr.pts.map(p => X(p[0]) + ',' + Y(p[1])).join(' ')}"/>`;
    sr.pts.forEach(p => { s += `<circle cx="${X(p[0])}" cy="${Y(p[1])}" r="4" fill="${sr.color}"><title>${esc(p[2] || (sr.name + ' @ depth ' + p[0] + ': ' + p[1]))}</title></circle>`; });
  });
  if (series.length > 1) s += series.map((sr, j) => `<rect x="${L + j * 140}" y="${H - 14}" width="10" height="10" rx="2" fill="${sr.color}"/><text x="${L + j * 140 + 15}" y="${H - 5}">${esc(sr.name)}</text>`).join('');
  return svgWrap(W, H, s);
}
function stackedBars(items, names, colors, o = {}) {   // items [{x, parts:[v1,v2]}]
  const W = 620, H = 300, L = 62, R = 16, T = 14, B = 52;
  if (!items.length) return '<p class="muted">No data yet.</p>';
  const max = Math.max(...items.map(i => i.parts.reduce((a, b) => a + b, 0))) || 1;
  const bw = Math.min(60, (W - L - R) / items.length * 0.6), Y = v => H - B - v / max * (H - B - T);
  let s = niceTicks(0, max, 5).map(t => `<line class="grid" x1="${L}" x2="${W - R}" y1="${Y(t)}" y2="${Y(t)}"/><text x="${L - 6}" y="${Y(t) + 4}" text-anchor="end">${fmtNum(t)}</text>`).join('');
  items.forEach((it, i) => {
    const cx = L + (i + 0.5) * (W - L - R) / items.length; let acc = 0;
    it.parts.forEach((v, j) => { s += `<rect x="${cx - bw / 2}" y="${Y(acc + v)}" width="${bw}" height="${Math.max(0, Y(acc) - Y(acc + v))}" fill="${colors[j]}"><title>${esc('Depth ' + it.x + ' – ' + names[j] + ': ' + fmtNum(v))}</title></rect>`; acc += v; });
    s += `<text x="${cx}" y="${H - B + 16}" text-anchor="middle">${it.x}</text>`;
  });
  s += `<text x="${(L + W - R) / 2}" y="${H - B + 34}" text-anchor="middle">Iteration depth</text><text transform="translate(13 ${(T + H - B) / 2}) rotate(-90)" text-anchor="middle">${esc(o.ylabel || 'Nodes')}</text>`;
  s += names.map((n, j) => `<rect x="${L + j * 150}" y="${H - 14}" width="10" height="10" rx="2" fill="${colors[j]}"/><text x="${L + j * 150 + 15}" y="${H - 5}">${esc(n)}</text>`).join('');
  return svgWrap(W, H, s);
}

/* ---------------------------------------------------------------- analysis tab */
function pvHtml(A) {
  if (!A.pv_san || !A.pv_san.length) return '<span class="muted">–</span>';
  const fen = A.fen.split(' '); let num = parseInt(fen[5]) || 1, white = fen[1] === 'w', out = '';
  A.pv_san.forEach((m, i) => { if (white) out += `<span class="mv muted">${num}.</span>`; else if (i === 0) out += `<span class="mv muted">${num}…</span>`; out += `<span class="mv">${esc(m)}</span>`; if (!white) num++; white = !white; });
  if (A.pv_ends_with_claim) out += `<span class="chip warn">then draw claim (${esc(A.pv_ends_with_claim.replace(/_/g, ' '))})</span>`;
  return out;
}
function drawAnalysis() {
  const A = S.A, host = $('#analysis-body');
  if (!A || A.state === 'none') { host.innerHTML = '<p class="muted">Run “Analyse” to see the engine’s search results here.</p>'; return; }
  const its = A.iterations || [];
  if (A.state === 'running') {
    host.innerHTML = `<div class="card"><h3>Searching… <small>${A.elapsed_s ?? 0}s – requested depth ${A.requested_depth}</small></h3>${iterTable(its, S.st.turn)}<p class="muted">Only fully completed iterations are shown while the search runs.</p></div>`; return;
  }
  const sc = whiteOf(A.score, A.side_to_move), badge = A.status === 'completed' ? '<span class="chip ok">completed</span>' : A.status === 'terminal' ? '<span class="chip warn">game over</span>' :
    A.status === 'cancelled' ? '<span class="chip bad">cancelled – partial</span>' : '<span class="chip warn">limit reached – partial</span>';
  if (A.status === 'terminal') { host.innerHTML = `<div class="card"><h3>Position is terminal</h3><p>${esc(A.terminal.kind.replace(/_/g, ' '))}${A.terminal.winner ? ' – ' + A.terminal.winner + ' wins' : ''}. No search was run.</p></div>`; return; }
  let h = `<div class="card"><div class="row wrap"><span class="big-score ${signCls(sc)}">${A.score === null ? '–' : fmtCp(sc)}</span><span class="muted">White’s perspective (${A.score === null ? '' : 'side to move ' + A.side_to_move + ': ' + A.score_text})</span>${badge}${A.applied ? '<span class="chip">move played</span>' : A.stale ? '<span class="chip bad">stale – position changed</span>' : ''}</div>`;
  if (!A.completed) h += `<div class="banner warn">${A.status === 'cancelled' ? 'The search was cancelled' : 'A limit stopped the search'} (${esc(A.stop_reason || '')}). The result below comes from the last <b>completed</b> iteration (depth ${A.completed_depth} of ${A.requested_depth}); the unfinished iteration is not shown as a result.${A.best_move_is_fallback ? ' No iteration completed, so the move shown is only a fallback.' : ''}</div>`;
  if (!A.history_complete) h += `<div class="banner warn">The game history before this position is unknown (loaded from a FEN), so repetition counts and draw claims rely only on the known moves.</div>`;
  h += `<dl class="kv" style="margin-top:12px"><dt>Best move</dt><dd>${esc(A.best_move_san || '–')} ${A.best_move ? '(' + A.best_move + ')' : ''}</dd>` +
       `<dt>Principal variation</dt><dd class="pv">${pvHtml(A)}</dd>` +
       `<dt>Recommended action</dt><dd>${A.recommended_action ? (A.recommended_action.type === 'claim_draw' ? 'Claim a draw: ' + A.recommended_action.kind.replace(/_/g, ' ') + (A.recommended_action.intended_move ? ' (declare ' + A.recommended_action.intended_move + ')' : ' (in the current position)') : 'Play ' + esc(A.best_move_san)) : '–'}</dd>` +
       (A.mate_in !== null && A.mate_in !== undefined ? `<dt>Mate</dt><dd>${A.mate_in > 0 ? 'side to move mates' : 'side to move is mated'} in ${Math.abs(A.mate_in)}</dd>` : '') + `</dl></div>`;
  h += `<div class="card"><h3>Search statistics</h3><div class="stat-grid">` + [
    ['Completed depth', `${A.completed_depth} / ${A.requested_depth}`], ['Selective depth', A.seldepth], ['Total nodes', fmtNum(A.total_nodes)], ['Main-search nodes', fmtNum(A.nodes)],
    ['Quiescence nodes', fmtNum(A.qnodes)], ['Cutoffs', fmtNum(A.cutoffs)], ['First-move cutoffs', A.cutoffs ? pct(A.first_move_cutoffs / A.cutoffs) : '–'], ['Time', (A.time_ms / 1000).toFixed(2) + ' s'], ['Nodes / second', fmtNum(A.nps)],
    ['TT entries', fmtNum(A.tt.entries)], ['TT probes / hits', `${fmtNum(A.tt.probes)} / ${fmtNum(A.tt.hits)}`], ['TT hit rate', pct(A.tt.hit_rate || 0)], ['TT move used', fmtNum(A.tt.move_used)],
    ['TT score cutoffs', A.tt.score_reuse_enabled ? fmtNum(A.tt.cutoffs) : 'off (ordering only)'], ['TT stores', fmtNum(A.tt.stores)]].map(([k, v]) => `<div class="stat"><b>${v}</b><span>${k}</span></div>`).join('') + `</div></div>`;
  h += `<div class="card"><h3>Completed iterations <small>scores from White’s perspective</small></h3>${iterTable(its, A.side_to_move)}</div>`;
  if (A.claim_options && A.claim_options.length) h += `<div class="card"><h3>Draw claims available to the side to move</h3><ul>${A.claim_options.map(c => `<li>${esc(c.kind.replace(/_/g, ' '))} – ${c.intended_move ? 'by declaring ' + esc(c.intended_move) : 'in the current position'}</li>`).join('')}</ul></div>`;
  host.innerHTML = h;
}
function iterTable(its, stm) {
  if (!its.length) return '<p class="muted">No iteration has completed yet.</p>';
  return `<table class="t"><tr><th>Depth</th><th>Sel.</th><th>Score</th><th>Best move</th><th>Nodes</th><th>Q-nodes</th><th>Cutoffs</th><th>TT hits</th><th>Time</th><th>kN/s</th></tr>` +
    its.map(i => { const w = whiteOf(i.score, stm); return `<tr><td>${i.depth}</td><td>${i.seldepth}</td><td class="${signCls(w)}">${fmtCp(w)}</td><td>${esc(i.best_move || '')}</td><td>${fmtNum(i.nodes)}</td><td>${fmtNum(i.qnodes)}</td><td>${fmtNum(i.cutoffs)}</td><td>${fmtNum(i.tt_hits)}</td><td>${(i.time_ms / 1000).toFixed(2)}s</td><td>${(i.nps / 1000).toFixed(1)}</td></tr>`; }).join('') + '</table>';
}

/* ---------------------------------------------------------------- evaluation lab */
async function drawEval() {
  const guardEval = async () => { try { S.evalData = await api('/api/eval'); } catch (e) { $('#eval-summary').innerHTML = '<p class="muted">The game is over; nothing to evaluate.</p>'; return false; } return true; };
  if (!(await guardEval())) return;
  const E = S.evalData, T = E.terms;
  renderBoard($('#eval-board'), fenPieces(E.fen), { mini: true, flipped: S.flipped });
  $('#eval-summary').innerHTML = `<h3>Evaluation summary <small>${esc(E.fen)}</small></h3><div class="stat-grid">` + [
    ['Final (tapered), White’s view', `<span class="${signCls(E.final_white)}">${fmtCp(E.final_white)}</span>`], [`Final, side to move (${E.side_to_move})`, fmtCp(E.final_stm)],
    ['Middlegame total', fmtCp(E.mg_total)], ['Endgame total', fmtCp(E.eg_total)], ['Phase', `${E.phase} / ${E.max_phase}`], ['Rounding residual', E.residual.toFixed(3) + ' cp']].map(([k, v]) => `<div class="stat"><b>${v}</b><span>${k}</span></div>`).join('') +
    `</div><p class="muted" style="margin-top:10px">${esc(E.weights_note)} Tapered = (MG × phase + EG × (24 − phase)) / 24, truncated toward zero.</p>`;
  $('#ch-eval-net').innerHTML = hbars(T.map(t => ({ label: t.name, v: t.net_tapered, text: (t.net_tapered > 0 ? '+' : '') + t.net_tapered.toFixed(1), tip: `${t.name}: ${t.net_tapered} cp (MG ${t.net_mg}, EG ${t.net_eg}) – ${t.description}` })));
  const pos = E.phase / E.max_phase * 100;
  $('#ch-phase').innerHTML = `<div class="phase-bar"><i style="left:calc(${(100 - pos).toFixed(1)}% - 2px)"></i></div><div class="phase-labels"><span>Endgame (0)</span><span>phase ${E.phase} / ${E.max_phase}: ${(E.phase / E.max_phase * 100).toFixed(0)}% middlegame weight</span><span>Middlegame (24)</span></div>`;
  // the phase marker: left = endgame side, right = middlegame side
  $('#ch-phase i').style.left = `calc(${(E.phase / E.max_phase * 100).toFixed(1)}% - 2px)`;
  $('#ch-eval-mgeg').innerHTML = grouped(T.map(t => ({ label: t.name, a: t.net_mg, b: t.net_eg })), ['Middlegame net', 'Endgame net'], ['var(--blue)', 'var(--amber)']);
  $('#ch-eval-wb').innerHTML = grouped(T.map(t => ({ label: t.name, a: t.white_tapered, b: t.black_tapered })), ['White', 'Black'], ['#efe6cc', '#6b7d74']);
  $('#eval-table').innerHTML = `<table class="t"><tr><th>Term</th><th>White MG</th><th>White EG</th><th>Black MG</th><th>Black EG</th><th>Net MG</th><th>Net EG</th><th>Net tapered</th></tr>` +
    T.map(t => `<tr title="${esc(t.description)}"><td>${esc(t.name)}</td><td>${t.white_mg}</td><td>${t.white_eg}</td><td>${t.black_mg}</td><td>${t.black_eg}</td><td>${t.net_mg}</td><td>${t.net_eg}</td><td class="${signCls(t.net_tapered)}">${t.net_tapered.toFixed(1)}</td></tr>`).join('') +
    `<tr><td><b>Total</b></td><td colspan="4"></td><td>${E.mg_total}</td><td>${E.eg_total}</td><td><b>${E.final_white}</b></td></tr></table>`;
}

/* ---------------------------------------------------------------- graphs */
function drawGraphs() {
  const A = S.A, note = $('#graphs-note');
  const ids = ['g-score', 'g-root', 'g-feat', 'g-nodes', 'g-prune', 'g-speed'];
  if (!A || A.state === 'none' || !(A.iterations || []).length) { note.textContent = 'Run an analysis to populate the graphs. All graphs use real engine output only.'; note.className = 'banner'; ids.forEach(i => $('#' + i).innerHTML = '<p class="muted">No data yet.</p>'); return; }
  const stm = A.side_to_move || S.st.turn, its = A.iterations;
  note.className = 'banner' + (A.state === 'running' || A.completed === false ? ' warn' : '');
  note.textContent = A.state === 'running' ? 'Search in progress: showing completed iterations so far.' : (A.completed ? `Search completed to depth ${A.completed_depth}. Scores are centipawns from White’s perspective; |score| > 1500 is clipped in the plot (hover for the real value).` : `Partial search: depth ${A.completed_depth} of ${A.requested_depth} completed. Only completed iterations are plotted.`);
  $('#g-score').innerHTML = lines([{ name: 'Score', color: 'var(--teal)', pts: its.map(i => { const w = whiteOf(i.score, stm); return [i.depth, clampCp(w), `Depth ${i.depth}: ${fmtCp(w)} (best ${i.best_move})`]; }) }], { ylabel: 'Score (centipawns, White’s perspective)', xlabel: 'Iteration depth' });
  if (A.state === 'done') {
    const rm = (A.root_moves || []).slice(0, 14);
    $('#g-root').innerHTML = rm.length ? hbars(rm.map(r => { const w = whiteOf(r.score, stm); const ub = r.bound === 'upper'; return { label: r.san, v: clampCp(w), text: (ub ? (stm === 'white' ? '≤ ' : '≥ ') : '') + fmtCp(w) + (r.claim ? ' (claim)' : ''), dash: ub, tip: `${r.san}: ${fmtCp(w)} (White) – ${ub ? 'fail-low bound (not exact); enable “Exact root scores” for exact values' : 'exact'} ${r.claim ? '– draw-claim edge' : ''}`, color: r.move === A.best_move ? 'var(--teal)' : 'var(--blue)' }; })) + '<div class="legend-key"><span><i style="background:var(--teal)"></i>best</span><span><i style="background:var(--blue)"></i>other (solid = exact, hatched = bound)</span></div>' : '<p class="muted">No root data.</p>';
    const E = A.eval_breakdown;
    $('#g-feat').innerHTML = E ? hbars(E.terms.map(t => ({ label: t.name, v: t.net_tapered, text: (t.net_tapered > 0 ? '+' : '') + t.net_tapered.toFixed(1), tip: t.description }))) : '';
  } else { $('#g-root').innerHTML = '<p class="muted">Available when the search finishes.</p>'; $('#g-feat').innerHTML = '<p class="muted">Available when the search finishes.</p>'; }
  $('#g-nodes').innerHTML = stackedBars(its.map(i => ({ x: i.depth, parts: [i.nodes, i.qnodes] })), ['Main-search nodes', 'Quiescence nodes'], ['var(--teal)', 'var(--violet)'], { ylabel: 'Nodes searched in that iteration' });
  $('#g-prune').innerHTML = lines([
    { name: 'Cutoffs per main node', color: 'var(--amber)', pts: its.map(i => [i.depth, +(i.cutoff_rate * 100).toFixed(1), `Depth ${i.depth}: ${i.cutoffs} cutoffs / ${i.nodes} main nodes`]) },
    { name: 'First-move cutoff share', color: 'var(--green)', pts: its.map(i => [i.depth, i.cutoffs ? +(100 * i.first_move_cutoffs / i.cutoffs).toFixed(1) : 0]) },
    { name: 'Quiescence share', color: 'var(--violet)', pts: its.map(i => [i.depth, +(i.qnode_share * 100).toFixed(1)]) },
    { name: 'TT hit rate', color: 'var(--blue)', pts: its.map(i => [i.depth, +(i.tt_hit_rate * 100).toFixed(1)]) }], { ylabel: 'Percent', ymin: 0 });
  $('#g-speed').innerHTML = lines([{ name: 'kN/s', color: 'var(--teal)', pts: its.map(i => [i.depth, +(i.nps / 1000).toFixed(2), `Depth ${i.depth}: ${fmtNum(i.nps)} nodes/s`]) }], { ylabel: 'Nodes per second (thousands)', ymin: 0 }) +
    lines([{ name: 'Time (s)', color: 'var(--amber)', pts: its.map(i => [i.depth, +(i.time_ms / 1000).toFixed(3)]) }], { ylabel: 'Time for the iteration (s)', ymin: 0 });
}

/* ---------------------------------------------------------------- search tree */
const STATUS_LABEL = { searched: 'searched', cutoff: 'β-cutoff', terminal: 'terminal', draw: 'draw', qs: 'quiescence', tt_cutoff: 'TT reuse', aborted: 'aborted' };
function legendHtml() {
  return [['b-searched', 'searched (all moves)'], ['b-cutoff', 'β-cutoff: later moves pruned'], ['b-qs', 'quiescence'], ['b-terminal', 'terminal (mate/stalemate)'], ['b-draw', 'draw / claim edge'], ['b-tt_cutoff', 'TT score reuse'], ['b-aborted', 'aborted (search stopped)']]
    .map(([c, t]) => `<span><span class="badge ${c}">${t.split(' ')[0]}</span> ${t}</span>`).join('') +
    '<span class="stub pruned">pruned stub: never searched (α-β)</span><span class="stub omitted">omitted: searched, not recorded (trace limit)</span><span class="stub unsearched">not searched: search stopped</span>';
}
async function loadTree() {
  const T = S.tree; T.which = $('#t-which').value;
  T.kids = new Map(); T.brief = new Map(); T.open = new Set(); T.selected = null;
  try { T.meta = await api('/api/trace/summary?which=' + T.which); } catch (e) { T.meta = null; $('#tree-banner').textContent = e.message; $('#tree-banner').className = 'banner'; $('#tree-rows').innerHTML = ''; $('#tree-detail').innerHTML = '<p class="muted">No trace.</p>'; return; }
  T.brief.set(0, T.meta.root);
  const m = T.meta, notes = [];
  if (m.complete) notes.push(`Complete trace of the depth-${m.iteration_depth} iteration (${m.recorded_nodes} nodes recorded).`);
  else {
    if (!m.iteration_completed) notes.push('This iteration was INTERRUPTED: unfinished nodes are marked aborted and their values are not final.');
    if (m.truncated_by_event_cap) notes.push(`The ${m.max_events}-node cap was reached; the rest of the search is not recorded.`);
    if (m.omitted_children) notes.push(`${m.omitted_children} searched move(s) are not recorded because of trace limits (depth ≤ ${m.max_ply} plies${m.include_quiescence ? '' : ', quiescence off'}${m.truncated_by_event_cap ? ', event cap' : ''}); their subtrees are unknown, not pruned.`);
  }
  $('#tree-banner').textContent = notes.join(' '); $('#tree-banner').className = 'banner ' + (m.complete ? 'ok' : 'warn');
  await toggleNode(0, true); selectNode(0);
}
async function fetchKids(id) {
  const T = S.tree; if (T.kids.has(id)) return T.kids.get(id);
  const r = await api(`/api/trace/children?which=${T.which}&id=${id}`); T.kids.set(id, r);
  r.children.forEach(c => T.brief.set(c.id, c)); return r;
}
async function toggleNode(id, forceOpen) {
  const T = S.tree;
  if (T.open.has(id) && !forceOpen) T.open.delete(id); else { await fetchKids(id); T.open.add(id); }
  renderTree();
}
function renderTree() {
  const T = S.tree, host = $('#tree-rows'), limit = parseInt($('#t-rows').value) || 400;
  const frag = document.createDocumentFragment(); let count = 0, cut = false;
  const row = (c, depth) => {
    const d = document.createElement('div'); d.className = 'trow' + (T.selected === c.id ? ' sel' : ''); d.style.paddingLeft = (depth * 16 + 4) + 'px'; d.dataset.id = c.id;
    const w = whiteOf(c.score, c.stm), isOpen = T.open.has(c.id);
    const label = c.move === null ? 'root' : `${c.stm === 'w' ? '…' : ''}${c.san}`;
    d.innerHTML = `<span class="caret">${c.expandable ? (isOpen ? '▾' : '▸') : ''}</span><span class="mvn">${esc(label)}</span><span class="badge b-${c.status}">${STATUS_LABEL[c.status] || c.status}</span><span class="sc ${signCls(w)}">${w === null ? '' : fmtCp(w)}</span><span class="muted">${c.bound ? (c.bound === 'lower' ? '≥' : c.bound === 'upper' ? '≤' : '=') : ''} d${c.depth}${c.qs ? ' q' : ''}${c.draw_kind ? ' · ' + c.draw_kind.replace(/_/g, ' ') : ''}</span>`;
    d.querySelector('.caret').onclick = ev => { ev.stopPropagation(); if (c.expandable) guard(() => toggleNode(c.id))(); };
    d.onclick = () => selectNode(c.id);
    return d;
  };
  const stub = (cls, text, title, depth) => { const d = document.createElement('div'); d.className = 'stub ' + cls; d.style.marginLeft = (depth * 16 + 24) + 'px'; d.textContent = text; d.title = title; return d; };
  const walk = (id, depth) => {
    if (count >= limit) { cut = true; return; }
    const c = T.brief.get(id); frag.appendChild(row(c, depth)); count++;
    if (!T.open.has(id)) return; const k = T.kids.get(id); if (!k) return;
    k.children.forEach(ch => walk(ch.id, depth + 1));
    if (k.pruned) frag.appendChild(stub('pruned', `✂ ${k.pruned.moves.length} move(s) pruned by the α-β cutoff – never searched`, k.pruned.moves.join(' '), depth + 1));
    if (k.unsearched) frag.appendChild(stub('unsearched', `⏹ ${k.unsearched.moves.length} move(s) not searched – search stopped`, k.unsearched.moves.join(' '), depth + 1));
    if (k.omitted.length) frag.appendChild(stub('omitted', `◌ ${k.omitted.length} searched move(s) not recorded (${[...new Set(k.omitted.map(o => o.reason.replace(/_/g, ' ')))].join(', ')})`, k.omitted.map(o => o.move).join(' '), depth + 1));
  };
  walk(0, 0);
  host.innerHTML = ''; host.appendChild(frag);
  if (cut) { const d = document.createElement('div'); d.className = 'stub'; d.textContent = `Display limited to ${limit} rows – collapse branches or raise “Max rows”.`; host.appendChild(d); }
}
async function selectNode(id) {
  const T = S.tree; T.selected = id; renderTree();
  const n = await api(`/api/trace/node?which=${T.which}&id=${id}`), k = await fetchKids(id);
  const w = whiteOf(n.score, n.stm);
  const klass = {}; (k.pruned ? k.pruned.moves : []).forEach(m => klass[m] = 'pruned'); (k.unsearched ? k.unsearched.moves : []).forEach(m => klass[m] = 'unsearched'); k.omitted.forEach(o => klass[o.move] = 'omitted');
  const chips = n.ordered.map((o, i) => { let c = klass[o.san] || 'searched'; if (n.cutoff_index === i) c = 'cut'; return `<span class="mchip ${c}" title="${c === 'cut' ? 'caused the cutoff' : c}">${i + 1}. ${esc(o.san)}</span>`; }).join('');
  $('#tree-detail').innerHTML = `<h3>${n.move ? 'After ' + esc(n.path_san.join(' ')) : 'Root position'} <span class="badge b-${n.status}">${STATUS_LABEL[n.status] || n.status}</span></h3>` +
    `<div class="board mini" id="tree-board" style="margin-bottom:10px"></div><p>${esc(n.explanation)}</p>` +
    `<dl class="kv" style="margin-top:10px"><dt>Move that led here</dt><dd>${n.san ? esc(n.san) + ' (' + n.move + ')' : '–'}</dd><dt>Ply / remaining depth</dt><dd>${n.ply} / ${n.depth}${n.qs ? ' (quiescence)' : ''}</dd>` +
    `<dt>Side to move</dt><dd>${n.stm === 'w' ? 'White' : 'Black'}</dd><dt>α / β window (entry)</dt><dd>${n.alpha} / ${n.beta}</dd>` +
    `<dt>Score (side to move)</dt><dd>${n.score_text ?? '–'}</dd><dt>Score (White)</dt><dd>${n.score_white_text ?? '–'}</dd>` +
    `<dt>Bound type</dt><dd>${n.bound ? n.bound + (n.bound === 'lower' ? ' (score ≥ true value bound: fail-high)' : n.bound === 'upper' ? ' (fail-low)' : '') : '–'}</dd>` +
    `<dt>Moves searched</dt><dd>${n.n_searched} of ${n.ordered.length}</dd>` + (n.stand_pat !== null && n.stand_pat !== undefined ? `<dt>Stand-pat eval</dt><dd>${fmtCp(n.stand_pat)}</dd>` : '') +
    (n.tt ? `<dt>Transposition table</dt><dd>${n.tt.hit ? `hit (depth ${n.tt.depth}, ${n.tt.bound}, move ${n.tt.move || '–'})${n.tt.cutoff ? ' – score reused' : ''}${n.tt.path_dependent ? ' – path-dependent' : ''}` : 'miss'}</dd>` : '') +
    `</dl>` + (n.ordered.length ? `<h3 style="margin-top:12px">Move order <small>searched · cutoff move · pruned · omitted · not searched</small></h3><div class="chips">${chips}</div>` : '') +
    `<p class="muted" style="margin-top:10px">${esc(n.fen)}</p>`;
  renderBoard($('#tree-board'), fenPieces(n.fen), { mini: true, last: n.last_move_uci, flipped: S.flipped });
}
async function expandTo() {
  const T = S.tree, target = parseInt($('#t-expand-ply').value) || 2, limit = parseInt($('#t-rows').value) || 400;
  if (!T.meta) return;
  const queue = [0]; let shown = 0;
  while (queue.length && shown < limit) {
    const id = queue.shift(), c = T.brief.get(id); shown++;
    if (c.ply >= target || !c.n_children) continue;
    const k = await fetchKids(id); T.open.add(id); k.children.forEach(ch => queue.push(ch.id));
  }
  renderTree();
}

/* ---------------------------------------------------------------- position tab */
function drawPosition() {
  const st = S.st; if (!st) return;
  $('#fen-box').value = st.fen;
  const d = st.details, h = st.history;
  $('#pos-details').innerHTML = `<dl class="kv"><dt>Side to move</dt><dd>${st.turn}</dd><dt>Move number</dt><dd>${d.fullmove}</dd><dt>Halfmove clock</dt><dd>${d.halfmove_clock}</dd>` +
    `<dt>Castling rights</dt><dd>${esc(d.castling)}</dd><dt>Legal en passant</dt><dd>${d.en_passant_legal || 'none'}</dd><dt>Legal moves</dt><dd>${d.legal_move_count}</dd>` +
    `<dt>Times this position occurred</dt><dd>${d.repetition_count} (known history)</dd><dt>History</dt><dd>${h.history_complete ? 'complete' : '<span class="neg">incomplete</span>'} · ${h.known_plies} plies known</dd></dl>` +
    `<p class="muted" style="margin-top:10px">${esc(h.note)}</p>` + (st.outcome ? `<p style="margin-top:10px"><b>${esc(st.outcome.reason)}</b></p>` : '') +
    (st.claims.length ? `<p style="margin-top:10px">Draw claims available: ${st.claims.map(c => esc(c.kind.replace(/_/g, ' ')) + (c.intended_move ? ' (declare ' + c.intended_move + ')' : ' (now)')).join('; ')}.</p>` : '');
}

/* ---------------------------------------------------------------- wiring */
function showTab(name) {
  S.tab = name; $$('#tabs button').forEach(b => b.classList.toggle('on', b.dataset.tab === name)); $$('.panel').forEach(p => p.classList.toggle('on', p.id === 'tab-' + name));
  if (name === 'analysis') drawAnalysis(); if (name === 'eval') guard(drawEval)(); if (name === 'graphs') drawGraphs(); if (name === 'position') drawPosition();
  if (name === 'tree' && !S.tree.meta && S.A && S.A.state === 'done' && S.A.trace) guard(loadTree)();
}
function init() {
  $('#board').addEventListener('click', e => { const sq = e.target.closest('.sq'); if (sq) onSquare(sq.dataset.sq); });
  $$('#tabs button').forEach(b => b.onclick = () => showTab(b.dataset.tab));
  $('#btn-new').onclick = guard(async () => { S.st = await api('/api/new', { color: $('#p-color').value }); S.flipped = $('#p-color').value === 'black'; S.A = null; S.tree.meta = null; await refreshAll(); await maybeEngine(); });
  $('#btn-undo').onclick = guard(async () => { S.st = await api('/api/undo', {}); S.A = null; await refreshAll(); });
  $('#btn-redo').onclick = guard(async () => { S.st = await api('/api/redo', {}); S.A = null; await refreshAll(); });
  $('#btn-flip').onclick = () => { S.flipped = !S.flipped; drawPlay(); };
  $('#btn-analyze').onclick = guard(() => startAnalysis({}));
  $('#btn-suggest').onclick = guard(async () => {
  if (S.running || !S.st) return;

  const fen = S.st.fen;
  S.N = null;
  drawNeural();

  S.N = await api('/api/neural-suggest', {});

  if (S.N.fen !== fen || S.st.fen !== fen) {
    drawNeural();
    toast('Position changed. Please suggest again.');
    return;
  }

  drawNeural();
  await startAnalysis({});
});
  $('#btn-engine-move').onclick = guard(() => startAnalysis({ play: true }));
  $('#btn-stop').onclick = guard(async () => { await api('/api/cancel', {}); });
  $('#p-hint').onchange = drawPlay;
  $('#btn-trace').onclick = guard(async () => { S.tree.meta = null; await startAnalysis({ trace: true, trace_max_ply: parseInt($('#t-ply').value) || 3, trace_max_events: parseInt($('#t-events').value) || 3000, trace_quiescence: $('#t-qs').checked }); });
  $('#t-which').onchange = guard(loadTree);
  $('#btn-expand').onclick = guard(expandTo);
  $('#btn-collapse').onclick = guard(async () => { S.tree.open = new Set([0]); renderTree(); });
  $('#t-rows').onchange = renderTree;
  $('#tree-legend').innerHTML = legendHtml();
  $('#btn-load-fen').onclick = guard(async () => { S.st = await api('/api/fen', { fen: $('#fen-box').value }); S.A = null; await refreshAll(); toast('FEN loaded.', true); });
  $('#btn-copy-fen').onclick = () => { navigator.clipboard && navigator.clipboard.writeText($('#fen-box').value); toast('FEN copied.', true); };
  $('#btn-export-pgn').onclick = guard(async () => { $('#pgn-box').value = (await api('/api/pgn')).pgn; });
  $('#btn-load-pgn').onclick = guard(async () => { S.st = await api('/api/pgn', { pgn: $('#pgn-box').value }); S.A = null; await refreshAll(); toast('PGN loaded.', true); });
  guard(async () => { await refreshAll(); })();
}
window.__ACM = { S, api, fmtCp, fenPieces, renderBoard };   // handy for debugging / DOM tests
if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init); else init();
})();
