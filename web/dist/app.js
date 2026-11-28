/* Dependency-free, file:// compatible explorer. All HTML values come from fixed
   UI dictionaries; imported provenance and file names are written as text only. */
(() => {
  'use strict';
  const SOURCES = [
    {id: 'assemblee', name: 'Assemblée nationale', short: 'Assemblée', country: 'France', color: '#3c65c7'},
    {id: 'senat', name: 'Sénat', short: 'Sénat', country: 'France', color: '#8a63a8'},
    {id: 'italia', name: 'Camera dei deputati', short: 'Camera', country: 'Italy', color: '#3a8c74'},
    {id: 'uk_commons', name: 'House of Commons', short: 'Commons', country: 'United Kingdom', color: '#aa782c'},
    {id: 'us_congress', name: 'US Congress corpus', short: 'Congress', country: 'United States', color: '#d6402a'}
  ];
  const TOPICS = [
    {id: 'economy', name: 'Economy & employment'}, {id: 'finance', name: 'Public finances'},
    {id: 'social', name: 'Pensions & social protection'}, {id: 'immigration', name: 'Immigration & asylum'},
    {id: 'europe', name: 'Europe & sovereignty'}, {id: 'climate', name: 'Climate & energy'},
    {id: 'health', name: 'Health & health crises'}, {id: 'institutions', name: 'Institutions & democracy'},
    {id: 'defense', name: 'International affairs & defense'}, {id: 'digital', name: 'Digital, AI & information'}
  ];
  const METRICS = {
    arousal: {name: 'Arousal', description: 'Arousal describes activation or intensity. It does not identify anger on its own.'},
    valence: {name: 'Valence', description: 'Valence describes positive versus negative wording. It does not establish empathy or policy support.'},
    negative: {name: 'Negative × high arousal', description: 'Negative, high-arousal wording is an exploratory proxy. It is not a validated anger probability.'}
  };
  const PROFILES = [
    {name: 'Measured & composed', color: '#3c65c7', description: 'A concept profile with moderate valence and lower activation. Only measured text belongs here; unavailable NRC scores must never be assigned to a neutral group.', valence: .53, arousal: .33, x: 205, y: 235},
    {name: 'Positive & activated', color: '#3a8c74', description: 'A concept profile combining more positive wording with greater activation. It could reflect enthusiasm, celebration or advocacy; interpretation needs speech examples.', valence: .73, arousal: .72, x: 440, y: 125},
    {name: 'Negative & activated', color: '#d6402a', description: 'A concept profile combining more negative wording with greater activation. Anger is one possible interpretation, which would require independent validation.', valence: .28, arousal: .76, x: 205, y: 110},
    {name: 'Negative & subdued', color: '#8a63a8', description: 'A concept profile with more negative wording and lower activation. It illustrates why negative language and high emotional intensity should be studied separately.', valence: .30, arousal: .29, x: 435, y: 275}
  ];
  const $ = id => document.getElementById(id);
  const state = {metric: 'arousal', start: 2008, end: 2019, sources: new Set(SOURCES.map(s => s.id)),
    topic: null, inspectTopic: 'immigration', inspectSource: 'assemblee', excludeProcedural: false,
    excludeShort: false, robustSource: 'assemblee', profile: 0};
  let data = window.BC_DATA;
  let toastTimer;
  const demo = () => data.status === 'demo';
  const sourceOf = id => SOURCES.find(s => s.id === id);
  const topicOf = id => TOPICS.find(t => t.id === id);
  const number = value => value == null ? '—' : value.toFixed(3);
  const count = value => new Intl.NumberFormat('en-GB').format(value);
  function notify(message) {
    $('toast').textContent = message;
    $('toast').hidden = false;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => { $('toast').hidden = true; }, 4500);
  }
  function matches(row, opts = {}) {
    const topic = Object.hasOwn(opts, 'topic') ? opts.topic : state.topic;
    return row.year >= state.start && row.year <= state.end && (!opts.source || row.source === opts.source)
      && (!opts.year || row.year === opts.year) && (!topic || row.topic === topic)
      && !(opts.baseline ? false : state.excludeProcedural && row.procedural)
      && !(opts.baseline ? false : state.excludeShort && row.length === 'short');
  }
  function aggregate(opts = {}) {
    let n = 0, measured = 0, sum = 0;
    for (const row of data.rows) {
      if (!matches(row, opts)) continue;
      n += row.n;
      if (row.measured > 0 && row[state.metric] !== null) {
        measured += row.measured;
        sum += row[state.metric] * row.measured;
      }
    }
    return {n, measured, value: measured ? sum / measured : null};
  }
  function series() {
    return SOURCES.filter(s => state.sources.has(s.id)).map(source => ({...source,
      points: Array.from({length: state.end - state.start + 1}, (_, i) => ({year: state.start + i,
        ...aggregate({source: source.id, year: state.start + i})}))}));
  }
  function renderHemicycle() {
    let markup = '<circle cx="280" cy="289" r="39" fill="#ffffff08"/><path d="M246 289a34 34 0 0 1 68 0" fill="none" stroke="#ffffff38" stroke-width="1"/>';
    for (let ring = 0; ring < 6; ring++) {
      const n = 12 + ring * 5, radius = 70 + ring * 30;
      for (let j = 0; j < n; j++) {
        const theta = Math.PI + j / (n - 1) * Math.PI;
        const x = 280 + Math.cos(theta) * radius, y = 290 + Math.sin(theta) * radius;
        const s = SOURCES[Math.min(4, Math.floor(j / n * 5))];
        markup += `<rect x="${x-4}" y="${y-5}" width="8" height="11" rx="2" fill="${s.color}" opacity="${.65 + ring * .06}" transform="rotate(${theta * 180 / Math.PI + 90},${x},${y})"/>`;
      }
    }
    markup += '<path d="M105 321h350" stroke="#ffffff24"/><text x="280" y="345" text-anchor="middle" font-family="Segoe UI,Arial,sans-serif" font-size="13" letter-spacing="2" fill="#bdc8da">FIVE SPEECH CORPORA</text>';
    $('hemicycle').innerHTML = markup;
  }
  function renderFilters() {
    for (const select of [$('year-start'), $('year-end')]) {
      select.innerHTML = Array.from({length: 12}, (_, i) => `<option value="${2008 + i}">${2008 + i}</option>`).join('');
    }
    $('year-start').value = state.start;
    $('year-end').value = state.end;
    $('source-filters').innerHTML = SOURCES.map(s => `<button class="source-chip" data-source="${s.id}" aria-pressed="true"><i class="country-dot" style="background:${s.color}" aria-hidden="true"></i>${s.short}</button>`).join('');
    $('robust-source').innerHTML = SOURCES.map(s => `<option value="${s.id}">${s.name}</option>`).join('');
  }
  function renderChart() {
    const groups = series();
    const values = groups.flatMap(s => s.points.map(p => p.value)).filter(v => v !== null);
    const svg = $('trajectory-chart');
    const W = 1000, H = 340, m = {left: 67, right: 30, top: 28, bottom: 47};
    const plotW = W - m.left - m.right, plotH = H - m.top - m.bottom;
    const rawMin = values.length ? Math.min(...values) : 0, rawMax = values.length ? Math.max(...values) : 1;
    const pad = Math.max((rawMax - rawMin) * .25, state.metric === 'negative' ? .005 : .01);
    let lo = Math.max(0, Math.floor((rawMin-pad)*100)/100), hi = Math.min(1, Math.ceil((rawMax+pad)*100)/100);
    if (lo === hi) {lo = Math.max(0,lo-.01);hi = Math.min(1,hi+.01);}
    const x = year => m.left + (state.start === state.end ? plotW / 2 : (year-state.start)/(state.end-state.start)*plotW);
    const y = value => m.top + plotH - (value-lo)/(hi-lo)*plotH;
    let markup = `<title id="trajectory-svg-title">${METRICS[state.metric].name}: parliamentary trajectories, ${state.start} to ${state.end}</title><desc id="trajectory-svg-desc">${demo() ? 'Illustrative data, not research findings.' : 'Imported aggregates, not independently verified.'} Common axis across corpora; scale shown on the left. The data table contains every plotted value.</desc>`;
    for (let i = 0; i <= 4; i++) {
      const value = lo + (hi-lo)*i/4, yy = y(value);
      markup += `<line x1="${m.left}" x2="${W-m.right}" y1="${yy}" y2="${yy}" stroke="#e4e8ee"${i ? ' stroke-dasharray="3 5"' : ''}/><text x="${m.left-14}" y="${yy+4}" text-anchor="end">${value.toFixed(3)}</text>`;
    }
    for (let year = state.start; year <= state.end; year++) markup += `<text x="${x(year)}" y="${H-15}" text-anchor="middle">${year}</text>`;
    markup += `<text x="${m.left}" y="15" class="axis-label">${METRICS[state.metric].name} · observed-score mean (0–1)</text>`;
    if (!values.length) markup += `<text x="${W/2}" y="${H/2}" text-anchor="middle" class="empty-chart">${groups.length ? 'No measured data for this selection.' : 'Select at least one corpus to compare.'}</text>`;
    for (const s of groups) {
      let path = '', drawing = false;
      for (const p of s.points) {
        if (p.value === null) {drawing = false;continue;}
        path += `${drawing ? 'L' : 'M'}${x(p.year).toFixed(2)},${y(p.value).toFixed(2)} `;
        drawing = true;
      }
      markup += `<path d="${path}" fill="none" stroke="${s.color}" stroke-width="2.8" stroke-linecap="round" stroke-linejoin="round"/>`;
      for (const p of s.points.filter(p => p.value !== null)) {
        markup += `<circle cx="${x(p.year)}" cy="${y(p.value)}" r="3.5" fill="white" stroke="${s.color}" stroke-width="2" tabindex="0" data-source="${s.id}" data-year="${p.year}" data-value="${p.value}" data-n="${p.n}" data-measured="${p.measured}" aria-label="${s.name}, ${p.year}, ${METRICS[state.metric].name} ${number(p.value)}, ${p.measured} measured of ${p.n} speeches${demo() ? ', illustrative' : ', imported'}"><title>${s.short} · ${p.year}: ${number(p.value)}</title></circle>`;
      }
    }
    svg.innerHTML = markup;
    $('trajectory-subtitle').textContent = `Annual means · ${state.start}–${state.end} · ${state.topic ? topicOf(state.topic).name : 'all topics'}${state.excludeProcedural ? ' · no chair/formula turns' : ''}${state.excludeShort ? ' · 11+ words' : ''}`;
    $('chart-explanation').textContent = METRICS[state.metric].description;
    $('topic-context').hidden = !state.topic;
    if (state.topic) $('topic-context-text').textContent = 'Topic selection: ' + topicOf(state.topic).name;
    for (const button of document.querySelectorAll('[data-metric]')) button.setAttribute('aria-pressed', String(button.dataset.metric === state.metric));
    const head = ['Year',...groups.map(s => s.short)];
    $('trajectory-table').querySelector('thead').innerHTML = '<tr>' + head.map(h => `<th scope="col">${h}</th>`).join('') + '</tr>';
    $('trajectory-table').querySelector('tbody').innerHTML = Array.from({length:state.end-state.start+1},(_,i) => `<tr><th scope="row">${state.start+i}</th>${groups.map(s => `<td>${number(s.points[i].value)}</td>`).join('')}</tr>`).join('');
    $('trajectory-table').querySelector('caption').textContent = `${demo() ? 'Illustrative' : 'Imported'} ${METRICS[state.metric].name} means for the current selection (0–1 scale)`;
    $('chart-tooltip').hidden = true;
    for (const circle of svg.querySelectorAll('circle')) {
      const show = () => showTooltip(circle);
      circle.addEventListener('pointerenter',show);circle.addEventListener('focus',show);
      circle.addEventListener('pointerleave',hideTooltip);circle.addEventListener('blur',hideTooltip);
    }
  }
  function hideTooltip() {$('chart-tooltip').hidden = true;}
  function showTooltip(circle) {
    const s = sourceOf(circle.dataset.source), tip = $('chart-tooltip');
    tip.innerHTML = `<strong>${s.name} · ${circle.dataset.year}</strong>${METRICS[state.metric].name}: ${number(+circle.dataset.value)}<br>${count(+circle.dataset.measured)} measured / ${count(+circle.dataset.n)} speeches<br>${demo() ? 'Illustrative data' : 'Imported aggregates'}`;
    tip.hidden = false;
    const rect = circle.getBoundingClientRect(), wrap = circle.closest('.chart-wrap').getBoundingClientRect();
    if (window.matchMedia('(max-width:800px)').matches) {
      tip.style.left = Math.min(Math.max(12,rect.left-90),window.innerWidth-tip.offsetWidth-12)+'px';
      tip.style.top = Math.max(5,rect.top-tip.offsetHeight-12)+'px';
    } else {
      tip.style.left = Math.max(0,Math.min(rect.left-wrap.left-60,wrap.width-tip.offsetWidth))+'px';
      tip.style.top = Math.max(0,rect.top-wrap.top-tip.offsetHeight-12)+'px';
    }
  }
  function renderHeatmap() {
    const cells = TOPICS.map(topic => ({topic, cells:SOURCES.map(s => ({s,...aggregate({source:s.id,topic:topic.id})}))}));
    const values = cells.flatMap(r => r.cells.map(c => c.value)).filter(v => v !== null);
    const min = values.length ? Math.min(...values) : 0, max = values.length ? Math.max(...values) : 1;
    let html = `<table class="heatmap-table"><caption class="sr-only">${demo() ? 'Illustrative' : 'Imported'} ${METRICS[state.metric].name} by topic and corpus</caption><thead><tr><th scope="col">Policy topic</th>${SOURCES.map(s=>`<th scope="col">${s.short}</th>`).join('')}</tr></thead><tbody>`;
    for (const r of cells) {
      html += `<tr><th class="topic-label" scope="row">${r.topic.name}</th>`;
      for (const c of r.cells) {
        const z = c.value === null ? 0 : (c.value-min)/(max-min || 1), shade = Math.round(z*70);
        const bg = c.value === null ? '#f3f5f8' : `rgb(${239-shade*2.5},${243-shade*2.15},${250-shade*1.3})`;
        html += `<td><button class="heat-cell" style="background:${bg};color:${z > .65 ? 'white' : '#17243a'}" data-topic="${r.topic.id}" data-source="${c.s.id}" aria-pressed="${state.inspectTopic === r.topic.id && state.inspectSource === c.s.id}" aria-label="${r.topic.name}, ${c.s.name}, ${METRICS[state.metric].name} ${number(c.value)}">${number(c.value)}</button></td>`;
      }
      html += '</tr>';
    }
    $('heatmap').innerHTML = html + '</tbody></table>';
    $('heatmap-subtitle').textContent = `${METRICS[state.metric].name} · ${state.start}–${state.end} · click a cell`;
    for (const cell of $('heatmap').querySelectorAll('button')) cell.addEventListener('click', () => {
      state.inspectTopic = cell.dataset.topic;state.inspectSource = cell.dataset.source;
      $('heatmap').querySelectorAll('button').forEach(b => b.setAttribute('aria-pressed',String(b === cell)));
      renderTopicDetail();
    });
    renderTopicDetail();
  }
  function renderTopicDetail() {
    const source = sourceOf(state.inspectSource), topic = topicOf(state.inspectTopic);
    const a = aggregate({source:source.id,topic:topic.id});
    $('topic-detail-title').textContent = topic.name;
    $('topic-detail-source').textContent = `${source.name} · ${source.country}`;
    $('topic-detail-value').textContent = number(a.value);
    $('topic-detail-unit').textContent = `${METRICS[state.metric].name} · ${demo() ? 'illustrative' : 'imported'} mean`;
    $('topic-detail-description').textContent = `${count(a.measured)} measured of ${count(a.n)} ${demo() ? 'synthetic' : 'reported'} speeches in ${state.start}–${state.end}. Compare this topic over time using the same selection across corpora.`;
  }
  function renderProfiles() {
    const selected = PROFILES[state.profile];
    $('profile-tabs').innerHTML = PROFILES.map((p,i) => `<button class="profile-tab" data-profile="${i}" aria-pressed="${i === state.profile}"><i class="country-dot" style="background:${p.color}" aria-hidden="true"></i>${p.name}</button>`).join('');
    for (const b of $('profile-tabs').querySelectorAll('button')) b.addEventListener('click', () => {
      const index = +b.dataset.profile;
      state.profile = index;renderProfiles();
      $('profile-tabs').querySelector(`[data-profile="${index}"]`).focus();
    });
    $('profile-name').textContent = selected.name;
    $('profile-description').textContent = selected.description;
    $('profile-features').innerHTML = ['valence','arousal'].map(key=>`<div class="feature-row"><span>${METRICS[key].name}</span><div class="feature-track"><span style="width:${selected[key]*100}%;background:${selected.color}"></span></div><span>${selected[key].toFixed(2)}</span></div>`).join('')+'<p class="small-note">Illustrative feature values, not cluster centroids.</p>';
    let svg = '<path d="M45 350H615M45 350V30" stroke="#cbd4e1" fill="none"/><text x="330" y="382" text-anchor="middle">Illustrative projection · dimension 1</text><text x="18" y="200" transform="rotate(-90 18 200)" text-anchor="middle">Illustrative projection · dimension 2</text>';
    for (let i=0;i<PROFILES.length;i++) {
      const p=PROFILES[i];
      svg += `<ellipse cx="${p.x}" cy="${p.y}" rx="85" ry="65" fill="${p.color}" opacity="${i===state.profile ? '.07' : '.025'}"/>`;
      for(let j=0;j<42;j++) {
        const angle=j*2.399963, radius=Math.sqrt((j+1)/42);
        const x=p.x+Math.cos(angle)*radius*72+(Math.sin(j*1.7+i)*10), y=p.y+Math.sin(angle)*radius*49;
        svg += `<circle class="profile-point" cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="${i===state.profile ? '4.4' : '3.2'}" fill="${p.color}" opacity="${i===state.profile ? '.8' : '.2'}" data-profile="${i}"/>`;
      }
    }
    $('profile-map').innerHTML=svg;
    for(const point of $('profile-map').querySelectorAll('[data-profile]')) point.addEventListener('click',()=>{state.profile=+point.dataset.profile;renderProfiles();});
  }
  function renderRobustness() {
    const baseline=aggregate({source:state.robustSource,baseline:true}), selection=aggregate({source:state.robustSource});
    $('robust-result-title').textContent=sourceOf(state.robustSource).name;
    $('robust-measure').textContent=`${METRICS[state.metric].name} · ${state.start}–${state.end}${state.topic ? ' · '+topicOf(state.topic).name : ' · all topics'}`;
    const max=Math.max(baseline.value||0,selection.value||0,.001)*1.15;
    $('robust-bars').innerHTML=[['All measured speeches',baseline],['Your selection',selection]].map(([label,a])=>`<div class="robust-bar-row"><div><span>${label}</span><strong>${number(a.value)}</strong></div><div class="robust-track"><span class="robust-fill" style="width:${a.value === null ? 0 : a.value/max*100}%"></span></div><small class="small-note">${count(a.measured)} measured / ${count(a.n)} ${demo()?'synthetic':'reported'} speeches</small></div>`).join('');
    if(baseline.value===null||selection.value===null) $('robust-summary').textContent='No measured speeches remain in this selection. Try relaxing a filter.';
    else {
      const difference=selection.value-baseline.value;
      $('robust-summary').innerHTML=`<strong>${difference>=0?'+':''}${difference.toFixed(3)} score units</strong> after selection.${!state.excludeProcedural&&!state.excludeShort?' Toggle a control to explore sensitivity.':''} ${demo()?'This change comes from the illustrative dataset.':'This change describes the imported aggregates.'}`;
    }
  }
  function renderStatus() {
    $('data-status').textContent=demo()?'Interactive charts use illustrative data. Research findings are not yet available.':'Imported aggregates loaded. Provenance is supplied by the uploader and has not been independently verified.';
    document.querySelectorAll('[data-data-label]').forEach(el=>{el.textContent=demo()?'ILLUSTRATIVE DATA':'IMPORTED AGGREGATES';el.classList.toggle('imported',!demo());});
    $('comparison-note').textContent=demo()?'Demo values show how the interface works. They are not estimates from the speech data.':`Imported provenance: ${data.provenance}. The profile map remains a concept demo.`;
    $('download-data').textContent=demo()?'Download demo dataset':'Download imported dataset';
  }
  function renderAll() {renderChart();renderHeatmap();renderRobustness();renderStatus();}
  function download(name,content,type) {
    const url=URL.createObjectURL(new Blob([content],{type}));
    const a=document.createElement('a');a.href=url;a.download=name;document.body.appendChild(a);a.click();a.remove();
    setTimeout(()=>URL.revokeObjectURL(url),2000);
  }
  function exportSelection() {
    const groups=series();
    if(!groups.length){notify('Select at least one corpus before exporting.');return;}
    const escape=v=>'"'+String(v).replaceAll('"','""')+'"';
    const rows=[['dataset_status','source','year','topic','metric','observed_mean','speech_count','measured_count','exclude_procedural','exclude_short']];
    for(const s of groups) for(const p of s.points) rows.push([data.status,s.id,p.year,state.topic||'all',state.metric,p.value===null?'':p.value,p.n,p.measured,state.excludeProcedural,state.excludeShort]);
    download(`beyond-congress-${data.status}-${state.metric}-${state.start}-${state.end}.csv`,'\ufeff'+rows.map(r=>r.map(escape).join(',')).join('\r\n'),'text/csv;charset=utf-8');
    notify(`${demo()?'Illustrative':'Imported'} selection exported.`);
  }
  function validateImport(candidate) {
    if(!candidate||candidate.version!==1||!['demo','research'].includes(candidate.status)) throw new Error('Expected schema version 1 and status demo or research.');
    if(candidate.period?.start!==2008||candidate.period?.end!==2019) throw new Error('The study window must be 2008–2019.');
    if(typeof candidate.provenance!=='string'||!candidate.provenance.trim()||candidate.provenance.length>2000) throw new Error('Provide a non-empty provenance string of at most 2,000 characters.');
    if(!Array.isArray(candidate.rows)||!candidate.rows.length||candidate.rows.length>100000) throw new Error('Provide between 1 and 100,000 aggregate rows.');
    const seen=new Set();
    for(let i=0;i<candidate.rows.length;i++) {
      const r=candidate.rows[i],at=`Row ${i+1}: `;
      if(!r||!sourceOf(r.source)||!topicOf(r.topic)) throw new Error(at+'unknown source or topic.');
      if(!Number.isInteger(r.year)||r.year<2008||r.year>2019) throw new Error(at+'year is outside 2008–2019.');
      if(typeof r.procedural!=='boolean'||!['short','long'].includes(r.length)) throw new Error(at+'provide procedural (boolean) and length (short or long).');
      if(!Number.isSafeInteger(r.n)||!Number.isSafeInteger(r.measured)||r.n<0||r.measured<0||r.measured>r.n) throw new Error(at+'counts must be non-negative integers with measured ≤ n.');
      for(const key of Object.keys(METRICS)) {
        if(r.measured===0){if(r[key]!==null)throw new Error(at+'zero measured speeches requires null scores.');}
        else if(typeof r[key]!=='number'||!Number.isFinite(r[key])||r[key]<0||r[key]>1) throw new Error(at+key+' must be a finite observed mean between 0 and 1.');
      }
      const key=[r.source,r.year,r.topic,r.procedural,r.length].join('|');
      if(seen.has(key))throw new Error(at+'duplicate stratum would double-count speeches.');
      seen.add(key);
    }
    // Round-trip strips prototypes and unneeded runtime object properties.
    return JSON.parse(JSON.stringify(candidate));
  }
  function reset() {
    Object.assign(state,{metric:'arousal',start:2008,end:2019,sources:new Set(SOURCES.map(s=>s.id)),topic:null,excludeProcedural:false,excludeShort:false});
    $('year-start').value=2008;$('year-end').value=2019;
    $('exclude-procedural').checked=false;$('exclude-short').checked=false;
    document.querySelectorAll('.source-chip').forEach(b=>b.setAttribute('aria-pressed','true'));
    renderAll();
  }
  renderHemicycle();renderFilters();renderProfiles();renderAll();
  document.querySelectorAll('[data-metric]').forEach(b=>b.addEventListener('click',()=>{state.metric=b.dataset.metric;renderAll();}));
  $('year-start').addEventListener('change',e=>{state.start=+e.target.value;if(state.start>state.end){state.end=state.start;$('year-end').value=state.end;}renderAll();});
  $('year-end').addEventListener('change',e=>{state.end=+e.target.value;if(state.end<state.start){state.start=state.end;$('year-start').value=state.start;}renderAll();});
  $('source-filters').addEventListener('click',e=>{const b=e.target.closest('[data-source]');if(!b)return;const id=b.dataset.source;state.sources.has(id)?state.sources.delete(id):state.sources.add(id);b.setAttribute('aria-pressed',String(state.sources.has(id)));renderChart();});
  $('reset-filters').addEventListener('click',reset);
  $('clear-topic').addEventListener('click',()=>{state.topic=null;renderAll();});
  $('explore-topic').addEventListener('click',()=>{state.topic=state.inspectTopic;renderAll();$('compare').scrollIntoView({behavior:window.matchMedia('(prefers-reduced-motion:reduce)').matches?'instant':'smooth'});});
  $('exclude-procedural').addEventListener('change',e=>{state.excludeProcedural=e.target.checked;renderAll();});
  $('exclude-short').addEventListener('change',e=>{state.excludeShort=e.target.checked;renderAll();});
  $('robust-source').addEventListener('change',e=>{state.robustSource=e.target.value;renderRobustness();});
  $('download-selection').addEventListener('click',exportSelection);
  $('download-data').addEventListener('click',()=>{download(`beyond-congress-${data.status}-aggregates.json`,JSON.stringify(data,null,2),'application/json');notify('Aggregate dataset exported with provenance.');});
  $('import-data').addEventListener('change',async e=>{
    const file=e.target.files[0];if(!file)return;
    try {
      if(file.size>10*1024*1024)throw new Error('Please use a JSON file smaller than 10 MB.');
      const candidate=validateImport(JSON.parse(await file.text()));
      data=candidate;reset();
      $('import-status').textContent=`Loaded ${file.name}: ${count(data.rows.length)} aggregate strata. ${demo()?'Illustrative dataset.':'User-supplied research provenance; not independently verified.'}`;
      notify('Aggregates loaded successfully. No file was uploaded to a server.');
    }catch(error){$('import-status').textContent='Import rejected: '+error.message;notify('Import rejected. Your previous dataset is unchanged.');}
    e.target.value='';
  });
  const menu=document.querySelector('.menu-toggle');
  menu.addEventListener('click',()=>{const open=menu.getAttribute('aria-expanded')!=='true';menu.setAttribute('aria-expanded',String(open));$('main-nav').classList.toggle('open',open);});
  $('main-nav').querySelectorAll('a').forEach(a=>a.addEventListener('click',()=>{menu.setAttribute('aria-expanded','false');$('main-nav').classList.remove('open');}));
  document.addEventListener('keydown',e=>{if(e.key==='Escape'){hideTooltip();menu.setAttribute('aria-expanded','false');$('main-nav').classList.remove('open');}});
  window.addEventListener('scroll',hideTooltip,{passive:true});
  if('IntersectionObserver' in window){const observer=new IntersectionObserver(entries=>{for(const entry of entries)if(entry.isIntersecting){$('main-nav').querySelectorAll('a').forEach(a=>a.classList.toggle('active',a.hash==='#'+entry.target.id));}},{rootMargin:'-15% 0px -60% 0px'});document.querySelectorAll('main>section[id]').forEach(section=>observer.observe(section));}
})();
