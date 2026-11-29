/* Injected into the public release only; the private research app is unchanged. */
if (!T.public_demo || !RP.public_demo || !GR.public_demo) {
  throw new Error('The public release requires the data staged by build_public_site.py.');
}
const ILLU = 'Illustrative: quotes, seats, replay dots, scenarios and decisions are invented examples, not results.';
const demoMessage = '<section class="card public-scoring"><h2>Run the model locally</h2>' +
  '<p>GitHub Pages hosts the interface and our aggregate results, but cannot run the Python model. ' +
  'It does not accept or upload speeches, and it does not generate predictions.</p>' +
  '<p>To score speeches, install the repository with Python 3.11 and run the included model on an official-format CSV:</p>' +
  '<pre>python -m affect.predict IN.csv OUT.csv</pre>' +
  '<p><a href="https://github.com/liustone921/Democracy-AI#quickstart" rel="noopener noreferrer">Read the local setup instructions</a></p></section>';
function measureCard() { return demoMessage; }
function screen8() {
  $('#view').innerHTML = head({crumb:'Tools',title:'Speech scoring',lede:'Available locally with the Python model.'}) +
    '<div class="body">' + demoMessage + '</div>';
}
function measure() {}
function score8() {}
function screen7() {
  const M = T.model, bar = (v, max) => typeof v === 'string' ? '<b>'+v+'</b>' : v == null ? '–' :
    `<span class="abar" style="display:inline-block;width:120px;vertical-align:middle"><i style="width:${v/max*100}%"></i></span> ${fr(v,2)}`;
  const row = (l, V, A, b) => `<div class="prop" style="min-height:40px;grid-template-columns:minmax(0,1.4fr) 1fr 1fr"><span>${l}</span><span>${bar(V,1)}</span><span>${bar(A,1)}</span></div>`;
  $('#view').innerHTML = `<div class="crumbrow">${crumbHTML([['Model']])}</div>` +
    head({crumb:icon('gauge')+'Tools',title:'Can we trust the score?',lede:'Concordance (CCC) of our valence and arousal scores with the organisers’ held-out human labels, and held-out checks of our encoders.'}) +
    `<div class="body"><div class="card" style="padding:0"><div class="lhead" style="padding:0 16px">Leaderboard, CCC <span class="tag">${M.versions.length}</span></div>
      ${row('<b>Version</b>','Valence','Arousal')}${M.versions.map(v => row(`<span class="vchip">${esc(v.label)}</span>${v.shipped?' final':''}`, v.V, v.A)).join('')}</div>
     <div class="card" style="padding:0;margin-top:12px"><div class="lhead" style="padding:0 16px">Held-out human ratings, per encoder</div>
      ${M.held_out.map(h => row(esc(h.what.replace(/_/g,' ')), h.V, h.A)).join('')}
      <div class="dsrc" style="padding:10px 16px">${icon('database')}Source: ${esc(M.source)}. Per-chamber agreement is not measured; arousal is the weaker dimension in English.</div></div></div>`;
}
/* Opposition minus majority, one interval per chamber, from T.oppeffect. */
function oppBars({W=420,mini=false}={}) {
  const lab = {assemblee:'Assemblée (applause)', uk_commons:'Commons (question time)', italia:'Camera (word list)'};
  const keys = mini ? ['assemblee','uk_commons'] : Object.keys(lab);
  return hBars(keys.map(k => ({label:mini?CH[k].short:lab[k], v:OPP[k].eff, ci:mini?null:OPP[k].ic,
    txt:fr(OPP[k].eff,2,true)+(k==='italia'?' pt':' SD')})), {W, lw:mini?60:150, rh:mini?14:30, unit:'', chips:false, max:1.2});
}
/* The Assemblée's angry share per scored year; the relative majority from June 2022 shaded. */
function gapSteps({W=560,H=170,mini=false}={}) {
  const S = T.juin2022.sem, pad = mini?16:44, x = i => pad+i*(W-pad*2)/(S.length-1);
  const vs = S.map(p => p.gap), mn = 0, mx = Math.ceil(Math.max(...vs)+1), y = v => H-22-(v-mn)/(mx-mn)*(H-34);
  const j = S.findIndex(p => +p.s >= 2022), xj = j > 0 ? (x(j-1)+x(j))/2 : pad;
  let s = `<svg viewBox="0 0 ${W} ${H}" width="${W}" style="max-width:100%;height:auto;display:block"><rect x="${xj}" y="4" width="${W-pad+4-xj}" height="${H-26}" fill="#f3f3f9"/>`;
  if (!mini) { [0, mx/2, mx].forEach(v => s += `<text x="${pad-8}" y="${y(v)+4}" text-anchor="end">${fr(v,1)}%</text><line x1="${pad-4}" y1="${y(v)}" x2="${W-pad+4}" y2="${y(v)}" stroke="#f0f0f0"/>`);
    s += `<text class="an" x="${xj+10}" y="22">From June 2022: relative majority</text><text x="${xj+10}" y="38" style="font:510 14px var(--sans);fill:#3d47b5">${fr(T.juin2022.did,2,true)} pt angry share</text>`; }
  s += `<path d="${S.map((p,i)=>(i?'L':'M')+x(i)+' '+y(p.gap)).join(' ')}" fill="none" stroke="#5e6ad2" stroke-width="${mini?1.75:2.25}"/>`;
  S.forEach((p,i) => { s += `<circle class="${mini?'':'hit'}" data-i="${i}" cx="${x(i)}" cy="${y(p.gap)}" r="${mini?2.5:5}" fill="#fff" stroke="#5e6ad2" stroke-width="1.75"/>`;
    if (!mini) s += `<text x="${x(i)}" y="${y(p.gap)-10}" text-anchor="middle" class="val">${fr(p.gap,1)}</text>`;
    s += `<text x="${x(i)}" y="${H-6}" text-anchor="middle">${mini?(i%3?'':p.s):p.s}</text>`; });
  return s + '</svg>';
}
const originalPage = page;
EVTS.splice(0,EVTS.length,...EVTS.filter(event => event[0] >= 0 && event[0] < MN));
const AN = T.answers, TH_HOT = AN.hot.map(t => TH[t]).join(', ');
function pageFacts(o) {
  const top = (o.crumbs||[[]])[0][0], sub = ((o.crumbs||[])[1]||[''])[0];
  if (top === 'Flag for early warning') return sub === 'Replay' ? {src:ILLU} :
    {src:T.yearly.source+' · trend: '+T.trends.source, answer:AN.curves};
  if (top === 'Keep a finding') return sub.startsWith('Groups') ? {src:T.oppeffect.source+' · '+ILLU, answer:AN.groups} :
    {src:T.juin2022.source+' · '+T.contagion.source, answer:AN.regime};
  if (top === 'Add to the programme') return {src:T.horizon.source, answer:o.answer.includes('attention') ?
    'Attention is each theme’s share of themed speeches, 2013-2019; no trend is tested.' :
    (TH_HOT ? TH_HOT+': angrier than their chamber’s average in at least 3 chambers out of 5, 2013-2019.' : o.answer)};
  return {src:ILLU, answer:'Illustrative: '+o.answer};
}
page = function(options) { originalPage({...options, ...pageFacts(options)}); };
const demoIcons = {
  house:'⌂', 'play-circle':'▶', 'bell-ringing':'♧', 'file-plus':'⊞', 'calendar-plus':'▦',
  flask:'♧', 'text-aa':'Aa', gauge:'◴', check:'✓', 'check-circle':'✓', x:'×',
  'arrow-clockwise':'↻', 'arrow-counter-clockwise':'↶', moon:'◐', 'caret-right':'›',
  'caret-down':'⌄', 'dots-three':'⋯', 'file-text':'▤', 'bookmark-simple':'▯',
  'chart-line-up':'⌁', 'squares-four':'▦', quotes:'❞', database:'▤', fire:'♨',
  'users-three':'♟', flag:'⚑', rows:'☰', chair:'♟', 'paper-plane-tilt':'➤',
  archive:'▣', link:'⊕', cpu:'▦', waveform:'⌁', user:'○', eye:'◉', percent:'%',
  warning:'!', info:'i', pause:'Ⅱ', play:'▶', 'skip-back':'|◀', 'skip-forward':'▶|',
  'pencil-simple':'✎', clipboard:'▤', equals:'=', note:'▤'
};
function annotateDemo() {
  document.querySelectorAll('.ph:not([data-demo-icon])').forEach(el => {
    const cls = [...el.classList].find(c => c.startsWith('ph-'));
    el.textContent = demoIcons[(cls || '').slice(3)] || '·';
    el.dataset.demoIcon = 'true';
    el.setAttribute('aria-hidden','true');
  });
  document.querySelectorAll('.drawer .dsrc').forEach(el => {
    if (!el.dataset.demoSource) {
      el.textContent = 'Figures: thymos/results. Quotes are invented examples.';
      el.dataset.demoSource = 'true';
    }
  });
}
new MutationObserver(annotateDemo).observe(document.body,{childList:true,subtree:true});
document.documentElement.dataset.mode = 'public-results';
