// SPDX-License-Identifier: MIT. Node unit tests; no browser or competition data.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');
const directory = path.join(__dirname, '../dist');
const generator = fs.readFileSync(path.join(directory, 'data.js'), 'utf8');
const app = fs.readFileSync(path.join(directory, 'app.js'), 'utf8');

function fixture() {
  const sandbox = {window: {}};
  vm.runInNewContext(generator, sandbox);
  return sandbox.window.BC_DEMO_DATA;
}

test('the bundled fixture contains only bounded, deterministic demo strata', () => {
  const data = fixture();
  assert.equal(data.status, 'demo');
  assert.equal(data.synthetic, true);
  assert.equal(data.rows.length, 2400);
  assert.equal(data.period.start, 2008);
  assert.equal(data.period.end, 2019);
  for (const r of data.rows) {
    assert(r.year >= 2008 && r.year <= 2019);
    assert(Number.isSafeInteger(r.n) && Number.isSafeInteger(r.measured));
    assert(r.measured >= 0 && r.measured <= r.n);
    for (const key of ['valence', 'arousal', 'negative']) assert(Number.isFinite(r[key]) && r[key] >= 0 && r[key] <= 1);
  }
  assert.equal(JSON.stringify(data), JSON.stringify(fixture()));
});

test('the demo binding and its nested data are immutable', () => {
  const sandbox = {window: {}};
  vm.runInNewContext(generator, sandbox);
  const data = sandbox.window.BC_DEMO_DATA;
  assert(Object.isFrozen(data));
  assert(Object.isFrozen(data.period));
  assert(Object.isFrozen(data.rows));
  assert(data.rows.every(Object.isFrozen));
  assert.equal(Object.getOwnPropertyDescriptor(sandbox.window, 'BC_DEMO_DATA').writable, false);
  assert.equal(sandbox.window.BC_DATA, undefined);
});

test('the application disables interactive controls for missing or substituted data', () => {
  const good = fixture();
  const cases = [undefined,
    Object.freeze({...good, status: 'research'}),
    {...good},
    Object.freeze({...good, synthetic: false}),
    Object.freeze({...good, rows: Object.freeze([])}),
    Object.freeze({...good, period: Object.freeze({start: 2020, end: 2024})})];
  for (const candidate of cases) {
    const status = {textContent: ''};
    const controls = [{disabled: false}, {disabled: false}];
    const document = {
      getElementById(id) { assert.equal(id, 'data-status'); return status; },
      querySelectorAll(selector) { assert.equal(selector, 'main button, main select'); return controls; }
    };
    vm.runInNewContext(app, {window: {BC_DEMO_DATA: candidate}, document});
    assert.match(status.textContent, /demo unavailable/);
    assert(controls.every(c => c.disabled));
  }
});
