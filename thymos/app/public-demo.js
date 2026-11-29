/* Injected into the public release only; the private research app is unchanged. */
if (!T.public_demo || !RP.public_demo || !GR.public_demo) {
  throw new Error('The public release requires synthetic demonstration data.');
}
const demoMessage = '<section class="card public-scoring"><h2>Run the model locally</h2>' +
  '<p>This public demo uses invented data. GitHub Pages hosts the interface, but cannot run the Python model. ' +
  'It does not accept or upload speeches, and it does not generate predictions.</p>' +
  '<p>For real predictions, install the repository with Python 3.11 and run the included model on an official-format CSV:</p>' +
  '<pre>python -m affect.predict IN.csv OUT.csv</pre>' +
  '<p><a href="https://github.com/liustone921/Democracy-AI#quickstart" rel="noopener noreferrer">Read the local setup instructions</a></p></section>';
function measureCard() { return demoMessage; }
function screen8() {
  $('#view').innerHTML = head({crumb:'Tools',title:'Speech scoring',lede:'Available locally with the Python model.'}) +
    '<div class="body">' + demoMessage + '</div>';
}
function measure() {}
function score8() {}
Object.keys(VTXT).forEach(k => { VTXT[k] = 'Invented version for demonstrating the interface; no measured performance.'; });
Object.keys(VLAB).forEach(k => { VLAB[k] = 'Demo ' + k; });
const originalPage = page;
EVTS.splice(0,EVTS.length,...EVTS.filter(event => event[0] >= 0 && event[0] < MN));
page = function(options) {
  originalPage({...options,src:'Synthetic illustration. All values are invented; scenarios are not forecasts.',
    answer:'Illustrative interpretation: ' + options.answer});
};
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
  document.querySelectorAll('.dsrc').forEach(el => {
    if (!el.dataset.demoSource) {
      el.textContent = 'Source: invented demonstration fixture. Quotes are fictional.';
      el.dataset.demoSource = 'true';
    }
  });
}
new MutationObserver(annotateDemo).observe(document.body,{childList:true,subtree:true});
document.documentElement.dataset.mode = 'synthetic-demo';
