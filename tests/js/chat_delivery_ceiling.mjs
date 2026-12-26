// Exercises resolveChatDelivery's unreachable ceiling without a browser.
//
// The function is defined inside aura.js alongside a large amount of DOM code,
// so rather than import the module we extract the two pieces under test and
// run them against fakes. That keeps the check honest about the ACTUAL source
// text — if the loop is edited back to an unbounded retry, this stops passing.

import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";

const SRC = process.argv[2];
const src = readFileSync(SRC, "utf8");

function extract(startMarker, endMarker, source = src) {
  const a = source.indexOf(startMarker);
  if (a < 0) throw new Error(`missing: ${startMarker}`);
  const b = source.indexOf(endMarker, a);
  if (b < 0) throw new Error(`missing end for: ${startMarker}`);
  return source.slice(a, b + endMarker.length);
}

const constants = extract(
  "const CHAT_DELIVERY_POLL_BASE_MS",
  "const CHAT_DELIVERY_UNREACHABLE_MS = 180000;"
);
const resolver = extract("async function resolveChatDelivery(", "\n}\n");
const request = extract("async function runChatRequest(", "\n};\n");
const drain = extract("function drainQueuedChatMessages()", "\n}\n");
const discardStream = extract("function discardChatStream(", "\n}\n");

const harness = `
${constants}
function chatDeliveryDecision(source, httpStatus, payload) {
  if (source === 'status' && httpStatus === 404) return { action: 'retry_post', envelope: {} };
  return { action: 'terminal', envelope: { ok: true, turnId: 't1', deliveryState: 'completed' } };
}
${resolver}
export { resolveChatDelivery, CHAT_DELIVERY_UNREACHABLE_MS };
`;

const mod = await import(
  "data:text/javascript;base64," + Buffer.from(harness).toString("base64")
);

let failures = 0;
function check(label, condition) {
  console.log(`${condition ? "OK  " : "FAIL"} ${label}`);
  if (!condition) failures += 1;
}

// 1. A runtime that never answers ends the turn honestly instead of spinning.
{
  let now = 0;
  const realNow = Date.now;
  Date.now = () => now;
  const item = {};
  const outcome = await mod.resolveChatDelivery(item, "hello", {
    post: async () => { throw new Error("ECONNREFUSED"); },
    status: async () => { throw new Error("ECONNREFUSED"); },
    wait: async (ms) => { now += ms; },
    shouldDefer: () => false,
    onPending: () => {},
  });
  Date.now = realNow;
  check("unreachable runtime terminates the turn", outcome.unreachable === true);
  check("it is reported as not ok", outcome.ok === false);
  check("the runtime says what happened", outcome.data.said_by === 'runtime' && /original turn/.test(outcome.data.notice));
  check("the turn stays resumable", item.resumePending === true && item.deliveryState === 'pending');
}

// A missing receipt for a previously acknowledged turn cannot authorize a new POST.
{
  const item = { turnId: 'admitted' };
  let posted = false;
  const outcome = await mod.resolveChatDelivery(item, 'send it', {
    resumeFirst: true,
    status: async () => ({ httpStatus: 404, payload: {} }),
    post: async () => {
      posted = true;
      return { httpStatus: 200, payload: {} };
    },
    wait: async () => {},
    shouldDefer: () => false,
  });
  check('a missing acknowledged receipt leaves an ambiguous result', !outcome.ok && item.deliveryState === 'ambiguous');
  check('a missing acknowledged receipt causes no POST', !posted);
}

// 2. A slow-but-alive runtime is NEVER cut off, however long it takes.
{
  let now = 0;
  const realNow = Date.now;
  Date.now = () => now;
  let calls = 0;
  // Fails, recovers, fails again — repeatedly, across far more than the
  // ceiling in total elapsed time. Contact resets the clock each time.
  const outcome = await mod.resolveChatDelivery({}, "hello", {
    post: async () => { throw new Error("blip"); },
    status: async () => {
      calls += 1;
      if (calls % 2 === 1) throw new Error("blip");
      return { httpStatus: 200, payload: {}, response: null };
    },
    wait: async (ms) => { now += Math.max(ms, 60000); },
    shouldDefer: () => false,
    onPending: () => {},
  });
  Date.now = realNow;
  check("intermittent contact never triggers the ceiling", outcome.unreachable !== true);
  check("the turn completes normally", outcome.ok === true);
}

// 3. Progress is visible while the original POST is still open. The
// terminal response remains owned by the POST; the observer is telemetry.
{
  let releasePost;
  const progress = [];
  const outcomePromise = mod.resolveChatDelivery({}, "hello", {
    post: () => new Promise(resolve => {
      releasePost = () => resolve({ httpStatus: 200, payload: { response: "done" }, response: null });
    }),
    status: async () => ({
      httpStatus: 202,
      payload: {
        terminal: false,
        delivery_status: "pending",
        progress: { sequence: 1, message: "Prefilling the request." },
      },
      response: null,
    }),
    wait: async () => { await new Promise(resolve => setTimeout(resolve, 0)); },
    shouldDefer: () => false,
    onProgress: packet => progress.push(packet),
  });
  await new Promise(resolve => setTimeout(resolve, 15));
  check("open POST exposes durable progress", progress.length > 0);
  releasePost();
  const outcome = await outcomePromise;
  check("progress observation does not replace terminal delivery", outcome.ok === true);
}

// The actual request controller keeps the missing turn in front of later
// requests and uses its idempotency key after a ready observation.
{
  const moduleSource = `
    const calls = [];
    const state = { conversationReady: true, chatSendQueue: [] };
    const chatHandoffScope = () => 'owner';
    const normalizeChatQueueItem = value => value;
    const $ = () => null;
    const appendMsg = () => {};
    const discardChatDraft = () => {};
    let activeStreamContentRaw = 'provisional';
    const preview = { removed: false, remove() { this.removed = true; } };
    let activeStreamDiv = preview;
    ${discardStream}
    const persistChatHandoff = () => {};
    const updateChatStopControl = () => {};
    const publishSurfaceWorkload = () => {};
    const setLatencyStatus = () => {};
    const retryDeferredShellTransition = () => {};
    const resolveChatDelivery = async (item, message, { resumeFirst }) => {
      calls.push({ item, resumeFirst });
      if (calls.length > 1) return { deferred: true };
      item.deliveryState = 'pending';
      item.resumePending = true;
      return { unreachable: true, data: { notice: 'Connection lost' } };
    };
    ${drain}
    ${request}
    export { state, calls, drainQueuedChatMessages, runChatRequest, preview, activeStreamDiv, activeStreamContentRaw };
  `;
  const controller = await import("data:text/javascript;base64," + Buffer.from(moduleSource).toString("base64"));
  const original = { message: 'original', idempotencyKey: 'first-id', handoffScope: 'owner', rendered: true,
    streamDiv: controller.preview };
  controller.state.chatSendQueue.push({ message: 'later', idempotencyKey: 'second-id', rendered: true });
  await controller.runChatRequest(original, { messageAlreadyRendered: true });
  check('the unreachable runtime clears only the provisional stream', original.streamDiv === null &&
    controller.preview.removed && controller.activeStreamDiv === null && controller.activeStreamContentRaw === '');
  controller.drainQueuedChatMessages();
  check('the unresolved turn holds its place while the runtime is unavailable',
    controller.calls.length === 1 && controller.state.chatSendQueue[0] === original);
  controller.state.conversationReady = true;
  controller.drainQueuedChatMessages();
  check('recovery resumes the original turn before later requests',
    controller.calls.length === 2 && controller.calls[1].resumeFirst &&
    controller.calls[1].item.idempotencyKey === 'first-id');
}

{
  const companion = readFileSync(join(dirname(SRC), "companion_chat.js"), "utf8");
  const awaitDelivery = extract("  async function awaitDelivery(", "\n  }\n", companion);
  const sendDurably = extract("  async function sendDurably(", "\n  }\n", companion);
  const admission = ["replyEnvelope", "rememberAdmission", "uncertainDelivery"]
    .map(name => extract(`  function ${name}(`, "\n  }\n", companion)).join("\n");
  const moduleSource = `
    let statuses, calls;
    const deliveryStatus = async (key) => {
      calls.push(["GET", key]);
      const [status, payload] = statuses.shift() ?? [404, {}];
      return { response: { status, ok: status < 300 }, payload };
    };
    const updateProgress = () => {};
    const storePending = () => {};
    const observeDeliveryProgress = async () => {};
    const postChat = async (item) => {
      calls.push(["POST", item.key]);
      return { terminal: true, payload: { response: "sent" } };
    };
    const window = { setTimeout(callback) { callback(); } };
    const DELIVERY_POLL_MS = 1000;
    ${admission}
    ${awaitDelivery}
    ${sendDurably}
    export async function deliver(item, updates, resume) {
      statuses = updates;
      calls = [];
      const outcome = await sendDurably(item, { resume });
      return { outcome, calls };
    }
  `;
  const companionController = await import("data:text/javascript;base64," + Buffer.from(moduleSource).toString("base64"));
  const key = "companion-id";
  const turnId = "9".repeat(32);
  const terminal = { turn_id: turnId, terminal: true, result: { response: "original" } };
  const lost = await companionController.deliver({ key, turnId }, [], true);
  check("companion startup refuses to repeat an acknowledged turn", lost.outcome.delivery_state === "ambiguous" &&
    lost.outcome.said_by === "runtime" && lost.calls.length === 1 && lost.calls[0][0] === "GET");
  const found = await companionController.deliver({ key }, [[202, {turn_id: turnId}], [200, terminal]], true);
  check("companion startup reads an admitted turn when its first acknowledgement was lost",
    found.outcome === terminal && found.calls.length === 2 && found.calls.every(([verb]) => verb === "GET"));
  const shifted = await companionController.deliver({ key, turnId },
    [[200, { ...terminal, turn_id: "1".repeat(32) }]], true);
  check("companion startup withholds a result from a different turn",
    shifted.outcome.delivery_state === "ambiguous" && shifted.outcome.result === undefined &&
    shifted.calls.every(([verb]) => verb === "GET"));
  const missing = await companionController.deliver({key}, [], true);
  check("companion startup retries an unacknowledged request with its original key after missing reads",
    missing.outcome.response === "sent" && missing.calls.map(([verb]) => verb).join(",") === "GET,GET,GET,POST" &&
    missing.calls.every(([, used]) => used === key));
  const fresh = await companionController.deliver({key}, [], false);
  check("the companion still sends a new message immediately", fresh.calls.length === 1 && fresh.calls[0][0] === "POST");
}

{
  const companion = readFileSync(join(dirname(SRC), "companion_chat.js"), "utf8");
  const functions = ["replyEnvelope", "replyText", "noticeText", "occurrenceId", "showReply"];
  const source = functions.map(name => extract(`  function ${name}(`, "\n  }\n", companion)).join("\n");
  const restore = extract("  async function restoreConversation(", "\n  }\n", companion);
  const ambient = extract("  async function restoreAmbientRemark(", "\n  }\n", companion);
  const moduleSource = `
    const historyStatus = {};
    const shownRemarks = new Map();
    const exchangeReplies = new Map();
    const messages = [];
    const acknowledgements = [];
    let recent = [];
    let pending, acknowledged;
    const jsonFetch = async (path, options) => {
      if (path === "/api/ambient/state") return { payload: pending };
      acknowledgements.push([path, JSON.parse(options.body).receipt_id]);
      return { response: {ok: true}, payload: {ok: acknowledged} };
    };
    const readCompanionHistory = async () => ({ recent, history_status: "ready" });
    const bubble = (text, kind, images) => {
      const node = { text, kind, images, replaceWith(replacement) {
        messages.splice(messages.indexOf(replacement), 1);
        messages[messages.indexOf(node)] = replacement;
      } };
      messages.push(node);
      return node;
    };
    ${source}
    ${restore}
    ${ambient}
    export async function recover(history, payload) {
      recent = history;
      messages.length = 0;
      exchangeReplies.clear();
      shownRemarks.clear();
      await restoreConversation();
      showReply(payload, "empty");
      return messages.slice();
    }
    export async function recoverRemark(history, state, acceptance = true) {
      recent = history;
      pending = state;
      acknowledged = acceptance;
      acknowledgements.length = messages.length = 0;
      exchangeReplies.clear();
      shownRemarks.clear();
      await restoreConversation();
      await restoreAmbientRemark();
      return { messages: messages.slice(), acknowledgements: acknowledgements.slice() };
    }
  `;
  const { recover, recoverRemark } = await import("data:text/javascript;base64," + Buffer.from(moduleSource).toString("base64"));
  const id = "d".repeat(32);
  const image = "/data/generated_images/gen_companion.png";
  const history = { id, user: "Draw it.", aura: "Here it is.", status: "complete", metadata: { generated_images: [image] } };
  const delivered = { result: { history_exchange_id: id, response: history.aura, data: { generated_images: [image] } } };
  const identical = await recover([history], delivered);
  check("companion recovery renders the completed reply and image once", identical.length === 2 && identical[1].images?.[0] === image);
  const distinct = await recover([history], { result: { ...delivered.result, history_exchange_id: "e".repeat(32) } });
  check("companion recovery preserves equal text from a different exchange", distinct.length === 3);
  const partial = await recover([{ ...history, aura: "Drawing…", status: "working" }], delivered);
  check("companion recovery replaces a partial reply in place", partial.length === 2 && partial[1].text === history.aura);
  const notice = await recover([{ ...history, aura: "", notice: "Open question.", unanswered: true }],
    { result: { history_exchange_id: id, notice: "Open question." } });
  check("companion recovery renders a restored runtime notice once", notice.length === 2 && notice[1].kind === "err");
  const remark = "f".repeat(32), next = "a".repeat(32);
  const remarkHistory = [{ ...history, said_after: ["The page changed."], said_after_ids: [remark] }];
  const visible = { has_utterance: true, utterance: "The page changed.", utterance_id: remark };
  const same = await recoverRemark(remarkHistory, visible);
  check("the companion acknowledges the restored remark once", same.messages.length === 3 &&
    same.acknowledgements.length === 2 && same.acknowledgements.every(([, id]) => id === remark));
  const newRemark = await recoverRemark(remarkHistory, { ...visible, utterance_id: next });
  check("equal wording in a new ambient remark is shown and acknowledged", newRemark.messages.length === 4 &&
    newRemark.acknowledgements.length === 2 && newRemark.acknowledgements.every(([, id]) => id === next));
  const conflict = await recoverRemark(remarkHistory, { ...visible, utterance: "Something else." });
  check("conflicting text for the same ambient remark is withheld", conflict.messages.length === 3 &&
    conflict.acknowledgements.length === 0);
  const refused = await recoverRemark(remarkHistory, { ...visible, utterance_id: next }, false);
  check("a failed display acknowledgement never clears the remark", refused.messages.length === 4 &&
    refused.acknowledgements.length === 1 && refused.acknowledgements[0][0] === "/api/ambient/rendered");
  const legacy = await recoverRemark(remarkHistory, { ...visible, utterance_id: "" });
  check("a remark without identity does not acknowledge or clear any occurrence", legacy.messages.length === 4 &&
    legacy.acknowledgements.length === 0);
}

await import('./tool_progress_ownership.mjs');
console.log(failures === 0 ? "\nall checks passed" : `\n${failures} FAILED`);
process.exit(failures === 0 ? 0 : 1);
