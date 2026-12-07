import { readFileSync } from 'node:fs';
import assert from 'node:assert/strict';

const source = readFileSync(process.argv[2], 'utf8');
const start = source.indexOf('function discardChatDraft(');
const end = source.indexOf('\nfunction handleWsEvent(', start);
assert(start >= 0 && end > start);
const messages = { children: [] };
function appendMsg(role, text, html, metadata, successor = null) {
    const node = {
        text,
        dataset: { deliveryTurnId: metadata.deliveryTurnId, historyRole: role,
            historyTurnId: metadata.historyTurnId || undefined, chatRequestKey: metadata.chatRequestKey },
        get nextSibling() { return messages.children[messages.children.indexOf(this) + 1]; },
    };
    node.remove = () => messages.children.splice(messages.children.indexOf(node), 1);
    messages.children.splice(successor ? messages.children.indexOf(successor) : messages.children.length, 0, node);
    return node;
}
const marks = [];
const render = new Function('DOM', 'appendMsg', 'markReplyConfidence',
    'let activeStreamDiv = null; let activeStreamContentRaw = "";\n'
    + source.slice(start, end) + '\nreturn renderChatDeliveryAnswer;')(
    { messages }, appendMsg, (node, confidence) => marks.push({ node, confidence }));
render({ idempotencyKey: 'one' }, { turn_id: 'first', response: 'OK.' });
render({ idempotencyKey: 'two' }, { turn_id: 'second', response: 'OK.' });
assert.equal(messages.children.length, 2, 'identical answers belong to different turns');
render({ idempotencyKey: 'two' }, { turn_id: 'second', response: 'OK.', response_confidence: 'high' });
assert.equal(messages.children.length, 2, 'same delivery replay does not duplicate');
assert.equal(marks.at(-1).confidence, 'high');
const draft = appendMsg('aura', 'unfinished draft', false, {});
const item = { idempotencyKey: 'three', streamDiv: draft };
render(item, { turn_id: 'third', response: 'Revised complete answer.' });
assert.equal(messages.children.length, 3);
assert.equal(messages.children.at(-1).text, 'Revised complete answer.');
assert.equal(item.streamDiv, null);
assert.equal(messages.children.at(-1).dataset.historyTurnId, undefined,
    'a delivery turn is not a durable history exchange id');
messages.children.length = 0;
const exchange = 'a'.repeat(32);
const next = 'b'.repeat(32);
const first = appendMsg('user', 'Same question', false, { chatRequestKey: 'first-send' });
const later = appendMsg('user', 'Same question', false, { chatRequestKey: 'next-send' });
render({ idempotencyKey: 'first-send' },
    { turn_id: 'delivery-1', history_exchange_id: exchange, response: 'First answer' });
render({ idempotencyKey: 'next-send' },
    { turn_id: 'delivery-2', history_exchange_id: next, response: '', notice: 'Stopped this turn.' });
assert.equal(first.dataset.historyTurnId, exchange);
assert.equal(later.dataset.historyTurnId, next);
assert.deepEqual(messages.children.map(node => [node.dataset.historyRole, node.dataset.historyTurnId]),
    [['user', exchange], ['aura', exchange], ['user', next], ['system', next + ':notice']]);

// A lost acknowledgement can restore the transcript before the queue resumes.
appendMsg('user', 'Same question', false, { chatRequestKey: 'retry' });
render({ idempotencyKey: 'retry' },
    { turn_id: 'delivery-2', history_exchange_id: next, response: '', notice: 'Stopped this turn.' });
assert.equal(messages.children.length, 4);
console.log('chat delivery answer identity: PASS');
