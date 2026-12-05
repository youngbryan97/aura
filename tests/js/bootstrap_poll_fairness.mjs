import { readFileSync } from 'node:fs';
import assert from 'node:assert/strict';

const source = readFileSync(process.argv[2], 'utf8');
const historyStart = source.indexOf('function applyConversationHistory(');
const historyEnd = source.indexOf('function hydrateRecentConversation(', historyStart);
const start = source.indexOf('function scheduleBootstrapPoll(');
const end = source.indexOf('// ── Tab switching', start);
assert(start >= 0 && end > start);
let now = 0;
let delay = 30000;
let nextId = 1;
let refreshes = 0;
const timers = new Map();
const state = {};
const document = { hidden: false };
const label = { hidden: true, textContent: '' };
let painted = [];
const { schedule, applyHistory } = new Function('state', 'performance', 'optionalSurfacePollDelay',
    'BOOTSTRAP_POLL_MS', 'setTimeout', 'clearTimeout', 'document', 'hydrateBootstrap',
    '$', 'hydrateRecentConversation',
    source.slice(historyStart, historyEnd) + source.slice(start, end)
        + '\nreturn { schedule: scheduleBootstrapPoll, applyHistory: applyConversationHistory };'
)(state, { now: () => now }, () => delay, 30000,
    (callback, ms) => {
        const id = nextId++;
        timers.set(id, { callback, due: now + ms });
        return id;
    }, id => timers.delete(id), document, async () => { refreshes++; },
    () => label, recent => { painted = recent; });

schedule();
const original = state.bootstrapTimer;
for (now = 1000; now < 30000; now += 1000) {
    delay = now % 2000 === 0 ? 30000 : 90000;
    schedule();
    assert.equal(state.bootstrapTimer, original);
    assert.equal(timers.size, 1);
}
assert.equal(timers.get(original).due, 30000);
const first = timers.get(original);
timers.delete(original);
await first.callback();
assert.equal(refreshes, 1);
assert.equal(timers.size, 1);

// Explicit immediate refresh can accelerate, but never duplicate the timer.
schedule(0);
assert.equal(timers.size, 1);
assert.equal(timers.get(state.bootstrapTimer).due, now);
const immediate = timers.get(state.bootstrapTimer);
timers.delete(state.bootstrapTimer);
await immediate.callback();
assert.equal(refreshes, 2);
assert.equal(timers.size, 1);

applyHistory({ recent: ['live'], history_status: 'loading' });
assert.deepEqual(painted, ['live']);
assert.equal(label.hidden, false);
assert.match(label.textContent, /Loading/);
assert.equal(timers.get(state.bootstrapTimer).due, now + 1000);
applyHistory({ recent: ['saved', 'live'], history_status: 'ready' });
assert.deepEqual(painted, ['saved', 'live']);
assert.equal(label.hidden, true);
assert.equal(state.bootstrapHistoryRetryMs, 0);
console.log('bootstrap poll fairness checks passed');
