// Optional DOM smoke test of the dashboard page (needs: npm install jsdom).
// Start the dashboard first (python -m dashboard --no-browser --port 8791), then:
//   node tools/dashboard_dom_smoke.js http://127.0.0.1:8791
const { JSDOM } = require('jsdom');
const base = process.argv[2];
const sleep = ms => new Promise(r => setTimeout(r, ms));
(async () => {
  const dom = await JSDOM.fromURL(base + '/', { runScripts: 'dangerously', resources: 'usable', pretendToBeVisual: true,
    beforeParse(w) { w.fetch = (u, o) => fetch(new URL(u, base), o); w.HTMLDialogElement.prototype.showModal = function () { this.open = true; }; w.navigator.clipboard = { writeText() {} }; } });
  const w = dom.window, d = w.document; const errors = [];
  w.addEventListener('error', e => errors.push(e.message));
  await sleep(1500);
  const $ = s => d.querySelector(s), $$ = s => [...d.querySelectorAll(s)];
  const click = el => el.dispatchEvent(new w.MouseEvent('click', { bubbles: true }));
  const sq = n => $(`#board .sq[data-sq="${n}"]`);
  console.log('squares', $$('#board .sq').length, 'pieces', $$('#board .pc').length);
  $('#s-depth').value = 3;
  click(sq('e2')); console.log('targets after selecting e2:', $$('#board .sq.tgt').length);
  click(sq('e4')); await sleep(300);
  // engine should reply automatically
  for (let i = 0; i < 80 && $$('#movelist span:not(.n)').length < 2; i++) await sleep(250);
  console.log('moves', $$('#movelist span:not(.n)').map(x => x.textContent).join(' '));
  console.log('turn chip:', $('#turn-chip').textContent, '| reading:', $('#play-reading').textContent.slice(0, 90));
  // analysis tab
  click($('#tabs [data-tab=analysis]')); console.log('analysis has cards:', $$('#analysis-body .card').length);
  click($('#btn-analyze')); for (let i = 0; i < 60 && ($('#run-chip').textContent === 'searching' || i < 3); i++) await sleep(200);
  click($('#tabs [data-tab=analysis]')); console.log('analysis:', $('#analysis-body').textContent.replace(/\s+/g, ' ').slice(0, 140));
  // eval
  click($('#tabs [data-tab=eval]')); await sleep(600);
  console.log('eval svgs', $$('#tab-eval svg').length, 'table rows', $$('#eval-table tr').length, 'summary:', $('#eval-summary').textContent.replace(/\s+/g, ' ').slice(0, 100));
  // graphs
  click($('#tabs [data-tab=graphs]')); await sleep(200); console.log('graph svgs', $$('#tab-graphs svg').length, '|', $('#graphs-note').textContent.slice(0, 80));
  // tree
  click($('#tabs [data-tab=tree]')); $('#t-ply').value = 3; click($('#btn-trace'));
  for (let i = 0; i < 80; i++) { await sleep(250); if ($$('#tree-rows .trow').length) break; }
  console.log('tree banner:', $('#tree-banner').textContent.slice(0, 120));
  console.log('tree rows', $$('#tree-rows .trow').length, 'stubs', $$('#tree-rows .stub').length);
  const rows = $$('#tree-rows .trow'); click(rows[1] || rows[0]); await sleep(500);
  console.log('detail:', $('#tree-detail').textContent.replace(/\s+/g, ' ').slice(0, 160));
  $('#t-expand-ply').value = 2; click($('#btn-expand')); await sleep(1500); console.log('rows after expand', $$('#tree-rows .trow').length, 'stubs', $$('#tree-rows .stub').length);
  // position tab: load bad FEN
  click($('#tabs [data-tab=position]')); $('#fen-box').value = 'garbage'; click($('#btn-load-fen')); await sleep(400);
  console.log('toast:', $$('#toasts .toast').map(t => t.textContent).join(' | '));
  $('#fen-box').value = '4k3/8/8/8/8/8/4P3/4K3 w - - 0 1'; click($('#btn-load-fen')); await sleep(500);
  console.log('after FEN load pieces', $$('#board .pc').length, 'history note:', $('#pos-details').textContent.includes('incomplete'));
  console.log('JS errors:', errors);
  process.exit(0);
})();
