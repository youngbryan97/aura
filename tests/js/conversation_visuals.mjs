import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import vm from 'node:vm';

const root = process.argv[2];
const context = { window: {}, document: {} };
vm.runInNewContext(readFileSync(`${root}/interface/static/conversation_visuals.js`, 'utf8'), context);
const { numberOf, flowOf } = context.window.AuraConversationVisuals;
assert.equal(numberOf('1,024 ms').value, 1024);
assert.equal(numberOf('−2.5%').value, -2.5);
for (const missing of ['N/A', '—', '~12', '3–5', '54/60', '', 'NaN', 'Infinity', '1,23', '9,007,199,254,740,993']) {
    assert.equal(numberOf(missing), null, missing);
}
const flow = flowOf('flowchart LR\nA[Observe] --> B[Act] --> C[Check]');
assert.equal(flow.nodes.size, 3);
assert.equal(flow.edges.length, 2);
assert.equal(flow.levels.get('C'), 2);
assert.equal(flowOf('graph TD\nA{Ready?} -->|yes| B[Continue]').edges[0].label, 'yes');
assert.equal(flowOf('graph TD\nA --> B\nB --> A'), null);
assert.equal(flowOf('graph TD\nA --> B\nclick A "javascript:alert(1)"'), null);
assert.equal(flowOf('graph TD\nA --> B\nstyle A fill:red'), null);
assert.equal(flowOf('graph TD\nA --> B\nsubgraph example'), null);
assert.equal(flowOf('graph TD\nA --> B\nthis is not a graph statement'), null);
console.log('visual data and diagram contracts passed');

// Repeated browser events have no conversation UI to create or announce.
let removed = 0;
let cancelled = 0;
let stale = { expiry: 42, remove() { removed++; stale = null; } };
context.document.getElementById = () => stale;
context.clearTimeout = id => { assert.equal(id, 42); cancelled++; };
for (let i = 0; i < 30; i++) {
    for (const action of ['navigating', 'reading', 'clicking', 'typing', 'scrolling', 'closed']) {
        context.window.AuraConversationVisuals.activity({ action, stage: 'started', visible: false });
    }
}
assert.equal(removed, 1);
assert.equal(cancelled, 1);
console.log('browser events stay out of the conversation');

const { readPlot, plotTicks } = context.window.AuraConversationVisuals;
assert.deepEqual(Array.from(plotTicks(0, 2)), [0, 1, 2]);
assert.deepEqual(Array.from(plotTicks(-1, 1)), [-1, 0, 1]);
assert.deepEqual(Array.from(plotTicks(4, 4)), [4]);
assert.deepEqual(Array.from(plotTicks(0.25, 1.25)), [0.25, 0.5, 0.75, 1, 1.25]);
const geometry = {
    title: 'Reflecting a three-dimensional path',
    caption: 'Coordinates come from the supplied example.',
    basis: 'illustrative',
    axes: ['Distance', 'Height', 'Depth'],
    interactive: true,
    series: [{ label: 'Before', mode: 'points', points: [[1, 2, 3], [2, 3, 4]] }],
};
assert.equal(readPlot(JSON.stringify(geometry)).series[0].points[1][2], 4);
for (const malformed of [
    { ...geometry, onrender: 'alert(1)' },
    { ...geometry, basis: 'verified benchmark' },
    { ...geometry, axes: ['X'] },
    { ...geometry, series: [{ label: 'Bad', mode: 'line', points: [[1, 2]] }] },
    { ...geometry, series: [{ label: 'Bad', mode: 'line', points: [[9007199254740992, 2, 3]] }] },
]) assert.equal(readPlot(JSON.stringify(malformed)), null);


const triangle = { label: 'Samples', mode: 'surface', points: [[0, 0, 0], [0, 1, 1], [1, 1, 2]], faces: [[0, 1, 2]] };
assert.equal(readPlot(JSON.stringify({ ...geometry, series: [triangle] })).series[0].faces.length, 1);
for (const faces of [[[0, 0, 2]], [[0, 1, 3]], [[0, 1, 1.5]], []]) {
    assert.equal(readPlot(JSON.stringify({ ...geometry, series: [{ ...triangle, faces }] })), null);
}
assert.equal(readPlot(JSON.stringify({ ...geometry, axes: ['X', 'Y'], series: [triangle] })), null);

const equalScale = {
    title: 'Circular objects',
    caption: 'Both objects are drawn using the same physical scale.',
    basis: 'computed',
    axes: ['X', 'Y'],
    scale: 'equal',
    interactive: false,
    series: [{ label: 'First', mode: 'circle', points: [[0, 0]], radius: 4 },
             { label: 'Second', mode: 'circle', points: [[40, 0]], radius: 2 }],
};
assert.equal(readPlot(JSON.stringify(equalScale)).series[0].radius, 4);
assert.equal(readPlot(JSON.stringify({ ...equalScale, scale: 'axis' })), null);
assert.equal(readPlot(JSON.stringify({ ...equalScale, axes: ['X', 'Y', 'Z'] })), null);
assert.equal(readPlot(JSON.stringify({ ...equalScale, series: [{ ...equalScale.series[0], radius: -1 }] })), null);
