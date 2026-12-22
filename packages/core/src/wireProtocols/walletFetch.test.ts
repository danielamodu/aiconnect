// AiConnect.fetch at its edge: a request the SDK stops before the visitor approves the site, and a body or a field
// of the wrong shape, each answered in the protocol's own error before any connection.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import OpenAI from 'openai';
import type { ConnectedState } from '../connectionState.ts';
import type { ChatRequest, ProviderSession } from '../types.ts';
import { createWalletFetch } from './walletFetch.ts';

const CHAT_URL = 'https://api.openai.com/v1/chat/completions';

// A wallet that records the chats it is asked, and a site that connects once `approve` is called, as when the
// visitor approves the site in the wallet.
function approvingWallet() {
  const chats: ChatRequest[] = [];
  const session: ProviderSession = {
    providerId: 'aiwallet',
    model: '',
    chat: async (request) => {
      chats.push(request);
      request.onStart?.({ providerName: 'Claude', model: 'claude-haiku-5-5' });
      request.onText?.('Hello');
      return { message: { role: 'assistant', content: 'Hello' }, finishReason: 'stop', model: 'claude-haiku-5-5' };
    },
  };
  let approve: () => void = () => undefined;
  const connected = new Promise<ConnectedState>((resolve) => {
    approve = () => resolve({ status: 'connected', providerName: 'Claude', session });
  });
  return { chats, approve, fetch: createWalletFetch(() => connected) };
}

const settle = () => new Promise((resolve) => setTimeout(resolve, 0));

for (const stream of [false, true]) {
  test(`a request stopped while the site connects asks the wallet nothing${stream ? ', streamed' : ''}`, async () => {
    const wallet = approvingWallet();
    const controller = new AbortController();
    const asked = wallet.fetch(CHAT_URL, {
      method: 'POST',
      signal: controller.signal,
      body: JSON.stringify({ model: 'x', stream, messages: [{ role: 'user', content: 'Hi' }] }),
    });
    await settle();
    controller.abort();
    wallet.approve();
    await assert.rejects(asked, (error) => (error as Error).name === 'AbortError');
    await settle();
    assert.equal(wallet.chats.length, 0);
  });
}

test('the SDK\'s stop before the visitor approves the site leaves no answer running in the wallet', async () => {
  const wallet = approvingWallet();
  const client = new OpenAI({ apiKey: 'aiwallet', fetch: wallet.fetch, maxRetries: 0 });
  const controller = new AbortController();
  const asked = client.chat.completions.create(
    { model: 'x', messages: [{ role: 'user', content: 'Hi' }] }, { signal: controller.signal },
  );
  await settle();
  controller.abort();
  wallet.approve();
  await assert.rejects(asked, OpenAI.APIUserAbortError);
  await settle();
  assert.equal(wallet.chats.length, 0);
});

test('a request stopped while the visitor has not approved the site rejects at once', async () => {
  const wallet = approvingWallet();
  const controller = new AbortController();
  const asked = wallet.fetch(CHAT_URL, {
    method: 'POST',
    signal: controller.signal,
    body: JSON.stringify({ model: 'x', messages: [{ role: 'user', content: 'Hi' }] }),
  });
  await settle();
  controller.abort();
  // The visitor never approves: the request settles on the abort alone.
  await assert.rejects(asked, (error) => (error as Error).name === 'AbortError');
  assert.equal(wallet.chats.length, 0);
});

const PROTOCOL_ENDPOINTS = [
  { name: 'chat completions', url: CHAT_URL, errorType: 'invalid_request_error' },
  { name: 'responses', url: 'https://api.openai.com/v1/responses', errorType: 'invalid_request_error' },
  { name: 'anthropic messages', url: 'https://api.anthropic.com/v1/messages', errorType: 'invalid_request_error' },
  {
    name: 'gemini',
    url: 'https://generativelanguage.googleapis.com/v1beta/models/g:generateContent',
    errorType: 'INVALID_ARGUMENT',
  },
] as const;

test('non-object JSON bodies answer 400 in each protocol error shape without connecting', async () => {
  let connected = 0;
  const walletFetch = createWalletFetch(async () => {
    connected += 1;
    throw new Error('should not connect');
  });
  for (const endpoint of PROTOCOL_ENDPOINTS) {
    for (const body of [null, [], 'hello', 42, true]) {
      const response = await walletFetch(endpoint.url, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify(body),
      });
      assert.equal(response.status, 400, `${endpoint.name} with ${JSON.stringify(body)}`);
      const payload = await response.json() as { error: { type?: string; status?: string; message: string } };
      assert.equal(payload.error.type ?? payload.error.status, endpoint.errorType);
      assert.match(payload.error.message, /JSON object/);
    }
  }
  assert.equal(connected, 0);
});

// Each field a reader reads as a list of objects answers a 400 that names it when it holds anything else, where the
// reader threw a TypeError, a 500 the SDKs try again, or read a text as its characters.
test('a field of the wrong shape answers 400 naming the field, in each protocol, without connecting', async () => {
  let connected = 0;
  const walletFetch = createWalletFetch(async () => {
    connected += 1;
    throw new Error('should not connect');
  });
  const [chat, responses, messages, gemini] = PROTOCOL_ENDPOINTS;
  const call = { role: 'assistant', tool_calls: [{ id: 'a' }] };
  const cases: [typeof PROTOCOL_ENDPOINTS[number], Record<string, unknown>, string][] = [
    [chat, { messages: 'hi' }, 'messages'],
    [chat, { messages: [null] }, 'messages'],
    [chat, { messages: [{ role: 'user', content: 5 }] }, 'content'],
    [chat, { messages: [call] }, 'tool_calls.function'],
    [chat, { messages: [{ role: 'assistant', tool_calls: 'a' }] }, 'tool_calls'],
    [chat, { tools: [null] }, 'tools'],
    [responses, { input: 5 }, 'input'],
    [responses, { input: [{ role: 'user', content: [7] }] }, 'content'],
    [responses, { input: [{ type: 'function_call_output', call_id: 'c', output: 5 }] }, 'output'],
    [responses, { tools: [null] }, 'tools'],
    [messages, { messages: 'hi' }, 'messages'],
    [messages, { messages: [{ role: 'user', content: 5 }] }, 'content'],
    [messages, { tools: [null] }, 'tools'],
    [messages, { system: [7] }, 'system'],
    [gemini, { contents: [null] }, 'contents'],
    [gemini, { contents: [{ role: 'user', parts: 'hi' }] }, 'parts'],
    [gemini, { tools: [null] }, 'tools'],
    [gemini, { tools: [{ functionDeclarations: 'search' }] }, 'functionDeclarations'],
  ];
  for (const [endpoint, body, field] of cases) {
    const response = await walletFetch(endpoint.url, {
      method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body),
    });
    assert.equal(response.status, 400, `${endpoint.name} with ${JSON.stringify(body)}`);
    const payload = await response.json() as { error: { type?: string; status?: string; message: string } };
    assert.equal(payload.error.type ?? payload.error.status, endpoint.errorType);
    const expected = field === 'tool_calls.function' ? 'an object' : 'a list of objects';
    assert.equal(payload.error.message, `The field ${field} of the request is not ${expected}`);
  }
  assert.equal(connected, 0);
});

test('the OpenAI SDK fails on attempt 1 with BadRequestError instead of retrying a malformed request', async () => {
  let attempts = 0;
  const walletFetch = createWalletFetch(async () => {
    throw new Error('should not connect');
  });
  const client = new OpenAI({
    apiKey: 'aiwallet',
    fetch: (input, init) => {
      attempts += 1;
      return walletFetch(input, init);
    },
  });
  await assert.rejects(
    client.chat.completions.create({ model: 'x', messages: 'hi' as unknown as OpenAI.ChatCompletionMessageParam[] }),
    OpenAI.BadRequestError,
  );
  assert.equal(attempts, 1);
});

test('a request aborted while reading a streamed body rejects at once and cancels it', async () => {
  let connects = 0;
  let cancelled = false;
  let cancelReason: unknown;
  let controller!: ReadableStreamDefaultController<Uint8Array>;
  const walletFetch = createWalletFetch(async () => {
    connects += 1;
    throw new Error('should not connect');
  });
  const abort = new AbortController();
  const reason = new Error('stopped while reading body');
  const body = new ReadableStream<Uint8Array>({
    start(streamController) {
      controller = streamController;
    },
    cancel(why) {
      cancelled = true;
      cancelReason = why;
    },
  });
  const asked = walletFetch(CHAT_URL, { method: 'POST', body, signal: abort.signal });
  await settle();
  abort.abort(reason);
  const outcome = await Promise.race([
    asked.then(
      () => 'resolved',
      (error: unknown) => (error === reason ? 'aborted' : `unexpected: ${String(error)}`),
    ),
    new Promise<string>((resolve) => setTimeout(() => resolve('pending'), 100)),
  ]);
  if (!cancelled) {
    controller.enqueue(new TextEncoder().encode('{"model":"x","messages":[{"role":"user","content":"Hi"}]}'));
    controller.close();
  }
  await asked.catch(() => {});
  assert.equal(outcome, 'aborted');
  assert.equal(cancelled, true);
  assert.equal(cancelReason, reason);
  assert.equal(connects, 0);
});

test('a Request aborted mid-stream cancels the body with the signal reason without connecting', async () => {
  let connects = 0;
  let cancelled = false;
  let cancelReason: unknown;
  let controller!: ReadableStreamDefaultController<Uint8Array>;
  const walletFetch = createWalletFetch(async () => {
    connects += 1;
    throw new Error('should not connect');
  });
  const abort = new AbortController();
  const reason = new Error('stopped mid-stream');
  const body = new ReadableStream<Uint8Array>({
    start(streamController) {
      controller = streamController;
      controller.enqueue(new TextEncoder().encode('{"model":"x","messages":'));
    },
    cancel(why) {
      cancelled = true;
      cancelReason = why;
    },
  });
  const request = new Request(CHAT_URL, {
    method: 'POST', body, signal: abort.signal, duplex: 'half',
  } as RequestInit);
  const asked = walletFetch(request);
  await settle();
  abort.abort(reason);
  const outcome = await Promise.race([
    asked.then(
      () => 'resolved',
      (error: unknown) => (error === reason ? 'aborted' : `unexpected: ${String(error)}`),
    ),
    new Promise<string>((resolve) => setTimeout(() => resolve('pending'), 100)),
  ]);
  if (!cancelled) {
    controller.close();
  }
  await asked.catch(() => {});
  assert.equal(outcome, 'aborted');
  assert.equal(cancelled, true);
  assert.equal(cancelReason, reason);
  assert.equal(connects, 0);
});

test('an already-aborted request with a streamed body cancels the body without connecting', async () => {
  let connects = 0;
  let cancelled = false;
  let cancelReason: unknown;
  const walletFetch = createWalletFetch(async () => {
    connects += 1;
    throw new Error('should not connect');
  });
  const abort = new AbortController();
  const reason = new Error('already stopped');
  abort.abort(reason);
  const body = new ReadableStream<Uint8Array>({
    cancel(why) {
      cancelled = true;
      cancelReason = why;
    },
  });
  await assert.rejects(
    walletFetch(CHAT_URL, { method: 'POST', body, signal: abort.signal }),
    (error) => error === reason,
  );
  assert.equal(cancelled, true);
  assert.equal(cancelReason, reason);
  assert.equal(connects, 0);
});

test('a streamed body split across chunks, including a multi-byte UTF-8 character, connects normally', async () => {
  const wallet = approvingWallet();
  const full = new TextEncoder().encode('{"model":"x","messages":[{"role":"user","content":"Hi 👋"}]}');
  const split = full.length - 4;
  const body = new ReadableStream<Uint8Array>({
    start(controller) {
      controller.enqueue(full.subarray(0, split));
      controller.enqueue(full.subarray(split));
      controller.close();
    },
  });
  const asked = wallet.fetch(CHAT_URL, { method: 'POST', body });
  await settle();
  wallet.approve();
  const response = await asked;
  assert.equal(response.status, 200);
  assert.equal(wallet.chats.length, 1);
  assert.equal(wallet.chats[0].messages[0].content, 'Hi 👋');
});

test('a streamed body that errors without an abort returns 400 without connecting', async () => {
  let connects = 0;
  const walletFetch = createWalletFetch(async () => {
    connects += 1;
    throw new Error('should not connect');
  });
  const body = new ReadableStream<Uint8Array>({
    start(controller) {
      controller.error(new Error('stream broke'));
    },
  });
  const response = await walletFetch(CHAT_URL, { method: 'POST', body });
  assert.equal(response.status, 400);
  const payload = await response.json() as { error: { message: string } };
  assert.equal(payload.error.message, 'The request body is not JSON');
  assert.equal(connects, 0);
});

test('a browser without Request.body reads JSON via request.text() and returns 400 for an empty body', async (t) => {
  const descriptor = Object.getOwnPropertyDescriptor(Request.prototype, 'body');
  Object.defineProperty(Request.prototype, 'body', { configurable: true, get: () => undefined });
  t.after(() => {
    if (descriptor) {
      Object.defineProperty(Request.prototype, 'body', descriptor);
    }
  });
  const wallet = approvingWallet();
  const asked = wallet.fetch(CHAT_URL, {
    method: 'POST',
    body: JSON.stringify({ model: 'x', messages: [{ role: 'user', content: 'Hi' }] }),
  });
  await settle();
  wallet.approve();
  const response = await asked;
  assert.equal(response.status, 200);
  assert.equal(wallet.chats.length, 1);
  assert.equal(wallet.chats[0].messages[0].content, 'Hi');

  const empty = await wallet.fetch(CHAT_URL, { method: 'POST' });
  assert.equal(empty.status, 400);
  const payload = await empty.json() as { error: { message: string } };
  assert.equal(payload.error.message, 'The request body is not JSON');
  assert.equal(wallet.chats.length, 1);
});
