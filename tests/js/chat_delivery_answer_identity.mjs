import { readFileSync } from 'node:fs';
import assert from 'node:assert/strict';

const source = readFileSync(process.argv[2], 'utf8');
const start = source.indexOf('function discardChatDraft(');
const end = source.indexOf('\nfunction handleWsEvent(', start);
const previewStart = source.indexOf('function replyAsItForms(');
const previewEnd = source.indexOf('async function appendMsg(', previewStart);
assert(start >= 0 && end > start);
assert(previewStart >= 0 && previewEnd > previewStart);
const messages = { children: [] };
messages.insertBefore = (node, successor) => {
    messages.children.splice(successor ? messages.children.indexOf(successor) : messages.children.length, 0, node);
    node.remove = () => messages.children.splice(messages.children.indexOf(node), 1);
};
function appendMsg(role, text, html, metadata, successor = null) {
    const node = {
        text,
        dataset: { deliveryTurnId: metadata.deliveryTurnId, historyRole: role,
            historyTurnId: metadata.historyTurnId || undefined, chatRequestKey: metadata.chatRequestKey },
        get nextSibling() { return messages.children[messages.children.indexOf(this) + 1]; },
    };
    messages.insertBefore(node, successor);
    return node;
}
const marks = [];
const state = {};
const document = {
    createElement: () => {
        const parts = new Map();
        return { dataset: {}, setAttribute() {}, querySelector(selector) {
            if (!parts.has(selector)) parts.set(selector, {});
            return parts.get(selector);
        } };
    },
};
const { render, preview } = new Function(
    'DOM', 'appendMsg', 'markReplyConfidence', 'state', 'document', '$', 'updateTypingLabel', 'renderMessageMarkdown',
    'let activeStreamDiv = null; let activeStreamContentRaw = "";\n'
    + source.slice(start, end) + source.slice(previewStart, previewEnd)
    + '\nreturn { render: renderChatDeliveryAnswer, preview: replyAsItForms };')(
    { messages }, appendMsg, (node, confidence) => marks.push({ node, confidence }),
    state, document, () => null, () => {}, text => text);
await render({ idempotencyKey: 'one' }, { turn_id: 'first', response: 'OK.' });
await render({ idempotencyKey: 'two' }, { turn_id: 'second', response: 'OK.' });
assert.equal(messages.children.length, 2, 'identical answers belong to different turns');
await render({ idempotencyKey: 'two' }, { turn_id: 'second', response: 'OK.', response_confidence: 'high' });
assert.equal(messages.children.length, 2, 'same delivery replay does not duplicate');
assert.equal(marks.at(-1).confidence, 'high');
const draft = appendMsg('aura', 'unfinished draft', false, {});
const item = { idempotencyKey: 'three', streamDiv: draft };
await render(item, { turn_id: 'third', response: 'Revised complete answer.' });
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
await render({ idempotencyKey: 'first-send' },
    { turn_id: 'delivery-1', history_exchange_id: exchange, response: 'First answer' });
await render({ idempotencyKey: 'next-send' },
    { turn_id: 'delivery-2', history_exchange_id: next, response: '', notice: 'Stopped this turn.' });
assert.equal(first.dataset.historyTurnId, exchange);
assert.equal(later.dataset.historyTurnId, next);
assert.deepEqual(messages.children.map(node => [node.dataset.historyRole, node.dataset.historyTurnId]),
    [['user', exchange], ['aura', exchange], ['user', next], ['system', next + ':notice']]);

// A lost acknowledgement can restore the transcript before the queue resumes.
appendMsg('user', 'Same question', false, { chatRequestKey: 'retry' });
await render({ idempotencyKey: 'retry' },
    { turn_id: 'delivery-2', history_exchange_id: next, response: '', notice: 'Stopped this turn.' });
assert.equal(messages.children.length, 4);

messages.children.length = 0;
const checked = { idempotencyKey: 'active' };
state.activeChatRequest = checked;
appendMsg('user', 'Active question', false, { chatRequestKey: 'active' });
preview({ key: 'other', text: 'Different turn.' });
assert.equal(messages.children.length, 1);
preview({ key: 'active', text: 'Draft while checking.' });
const previewNode = messages.children.at(-1);
assert.equal(previewNode.querySelector('.reply-preview-text').innerHTML, 'Draft while checking.');
preview({ key: 'active', done: true });
assert.equal(previewNode.querySelector('.reply-preview-label').textContent, 'Checking draft…');
appendMsg('aura', 'Separate remark.', false, {});
assert(messages.children.includes(previewNode), 'unrelated messages leave the draft in its own turn');
state.activeChatRequest = { idempotencyKey: 'next' };
preview({ key: 'next', text: 'Another draft.' });
preview({ key: 'active', done: true });
await render(checked, { turn_id: 'active-result', response: 'Verified reply.' });
assert(!messages.children.includes(previewNode));
assert(messages.children.some(node => node.dataset.chatPreviewKey === 'next'));
assert.deepEqual(messages.children.slice(0, 3).map(node => node.text),
    ['Active question', 'Verified reply.', 'Separate remark.']);
console.log('chat delivery answer identity: PASS');
