/* SPDX-License-Identifier: MIT. See LICENSE.txt.
   The present code is developed during a contest called « HI!CKATHON » organized at the request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
   Synthetic interface fixture only. No competition records are included.
   Publication is pinned to this generator's reviewed SHA-256; no data imports. */
(() => {
  const sourceEffects = [0.013, -0.008, 0.006, -0.017, 0.021];
  const sources = ['assemblee', 'senat', 'italia', 'uk_commons', 'us_congress'];
  const topics = ['economy', 'finance', 'social', 'immigration', 'europe', 'climate', 'health', 'institutions', 'defense', 'digital'];
  const topicEffects = [-.008, -.013, .004, .023, -.004, .011, .008, -.009, .026, .002];
  const rows = [];
  for (let s = 0; s < sources.length; s++) {
    for (let year = 2008; year <= 2019; year++) {
      for (let t = 0; t < topics.length; t++) {
        for (const procedural of [false, true]) {
          for (const length of ['short', 'long']) {
            const wave = Math.sin((year - 2008) * .64 + s * .7) * .009;
            const drift = (year - 2008) * (.0007 + s * .00028);
            const short = length === 'short';
            const n = 30 + ((s * 31 + t * 17 + year * 7 + Number(procedural) * 13 + Number(short) * 19) % 115);
            const measured = Math.round(n * (short ? .70 : .94));
            const arousal = .445 + sourceEffects[s] + topicEffects[t] + wave + drift - (procedural ? .034 : 0) + (short ? .012 : 0);
            const valence = .55 - sourceEffects[s] * .65 - topicEffects[t] * .65 - wave * .45 - drift * .3 + (procedural ? .029 : 0) - (short ? .008 : 0);
            const negative = .029 + sourceEffects[s] * .25 + topicEffects[t] * .45 + drift * .5 + wave * .25 - (procedural ? .011 : 0) + (short ? .004 : 0);
            rows.push({source: sources[s], year, topic: topics[t], procedural, length, n, measured,
              valence: +valence.toFixed(6), arousal: +arousal.toFixed(6), negative: +negative.toFixed(6)});
          }
        }
      }
    }
  }
  const dataset = {
    version: 1,
    status: 'demo',
    synthetic: true,
    period: Object.freeze({start: 2008, end: 2019}),
    provenance: 'Deterministic synthetic strata for interface testing. These values are not estimates from parliamentary speech.',
    rows: Object.freeze(rows.map(row => Object.freeze(row)))
  };
  Object.defineProperty(window, 'BC_DEMO_DATA', {value: Object.freeze(dataset), writable: false, configurable: false});
})();
