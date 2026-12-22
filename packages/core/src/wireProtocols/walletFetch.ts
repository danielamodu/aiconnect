// A `fetch` for the AI SDKs. It recognises the protocol an SDK speaks from the path of its request,
// reads the request into the wallet's chat format, asks the wallet, and answers in the same
// protocol, streamed or whole. Nothing reaches the network: the host the SDK targets does not
// matter, and its API key is never read. An answer that fails before any text comes back as an
// HTTP error with the wallet's status, so each SDK raises its own typed error. Each fetch keeps the
// Responses items it answered, which a later request may name (openAiResponses.ts). A request whose tool results hold
// images goes on only to a connection that carries them to a model that reads them; any other gets a 400 with the
// code `tool_images_unsupported`, since the app sent those images for the model to see.

import { takesToolImages } from '../connectionState.ts';
import type { ConnectedState } from '../connectionState.ts';
import type { ChatMessage, ProviderSession } from '../types.ts';
import { failureCodeOf } from '../failures.ts';
import { hasImages } from '../toolResults.ts';
import { untilStopped } from '../untilStopped.ts';
import { WalletRequestError } from '../walletProvider.ts';
import { anthropicMessages } from './anthropicMessages.ts';
import { eventStream } from './eventStream.ts';
import { geminiContents } from './geminiContents.ts';
import { openAiChat } from './openAiChat.ts';
import { createOpenAiResponses } from './openAiResponses.ts';
import { askWallet } from './walletAnswer.ts';
import type { WalletAnswer } from './walletAnswer.ts';
import type { AnswerContext, WireProtocol, WireRequest } from './wireProtocol.ts';

export type WalletFetch = (input: RequestInfo | URL, init?: RequestInit) => Promise<Response>;

interface Route {
  path: RegExp;
  protocol: WireProtocol;
}

// The protocols of one fetch.
function routes(): Route[] {
  return [
    { path: /\/chat\/completions$/, protocol: openAiChat },
    { path: /\/responses$/, protocol: createOpenAiResponses() },
    { path: /\/messages$/, protocol: anthropicMessages },
    { path: /:(stream)?generateContent$/i, protocol: geminiContents },
  ];
}

const JSON_HEADERS = { 'content-type': 'application/json' };

function protocolFor(protocols: Route[], request: Request, url: URL): WireProtocol | undefined {
  return request.method === 'POST' ? protocols.find((route) => route.path.test(url.pathname))?.protocol : undefined;
}

function jsonResponse(status: number, body: unknown): Response {
  return new Response(JSON.stringify(body), { status, headers: JSON_HEADERS });
}

// An endpoint the wallet does not answer, in the error shape the OpenAI, Anthropic and Google
// SDKs all read.
function notAnswered(request: Request, url: URL): Response {
  const message = `AI Wallet answers chat requests only, not ${request.method} ${url.pathname}`;
  return jsonResponse(404, { type: 'error', error: { type: 'not_found_error', message, code: 404 } });
}

// The wallet's errors carry their status and their code; anything else is a failure of the page itself.
function walletError(error: unknown): WalletRequestError {
  const { message, status } = error as { message?: string; status?: unknown };
  const code = failureCodeOf(error) ?? undefined;
  return new WalletRequestError(message ?? String(error), typeof status === 'number' ? status : 500, undefined, code);
}

const holdsToolImages = (messages: ChatMessage[]) => messages.some((message) => (
  message.role === 'tool' && hasImages(message.content)
));

// Refuses images inside tool results that the connection cannot carry to the model: a wallet older than them, an
// account whose page does not send them, or a model that reads no images or does not say.
function checkToolImages(wire: WireRequest, state: ConnectedState): void {
  if (!holdsToolImages(wire.request.messages) || takesToolImages(state)) {
    return;
  }
  const why = state.toolImages
    ? `the model ${state.model || 'that answers'} reads no images, or does not say it does`
    : 'this connection carries text only in a tool result';
  throw new WalletRequestError(
    `${state.providerName} cannot take the images inside these tool results: ${why}`, 400, undefined,
    'tool_images_unsupported',
  );
}

// The SDK's body may be a stream, which a request built from it must read in half duplex.
function asRequest(input: RequestInfo | URL, init?: RequestInit): Request {
  const streamed = init?.body instanceof ReadableStream;
  return new Request(input, streamed ? { ...init, duplex: 'half' } as RequestInit : init);
}

// Reads a request body as UTF-8 text, cancelling the stream and rejecting at once when the signal aborts.
async function readBodyText(body: ReadableStream<Uint8Array>, signal: AbortSignal): Promise<string> {
  const reader = body.getReader();
  const cancel = () => {
    void reader.cancel(signal.reason).catch(() => {});
  };
  signal.addEventListener('abort', cancel, { once: true });
  const chunks: Uint8Array[] = [];
  let length = 0;
  try {
    for (;;) {
      const { done, value } = await untilStopped(reader.read(), signal);
      if (done) {
        break;
      }
      chunks.push(value);
      length += value.byteLength;
    }
  } finally {
    signal.removeEventListener('abort', cancel);
    reader.releaseLock();
  }
  const bytes = new Uint8Array(length);
  let offset = 0;
  for (const chunk of chunks) {
    bytes.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return new TextDecoder().decode(bytes);
}

// Every protocol's body is a JSON object. Any other JSON value, such as null, a list or a text, is refused here,
// where a reader would throw a TypeError on it or send the wallet an empty request.
async function jsonBody(request: Request): Promise<Record<string, unknown>> {
  let parsed: unknown;
  try {
    const raw = request.body
      ? await readBodyText(request.body, request.signal)
      : await untilStopped(request.text(), request.signal);
    request.signal.throwIfAborted();
    parsed = JSON.parse(raw);
  } catch {
    if (request.signal.aborted) {
      throw request.signal.reason;
    }
    throw new WalletRequestError('The request body is not JSON', 400);
  }
  if (typeof parsed !== 'object' || parsed === null || Array.isArray(parsed)) {
    throw new WalletRequestError('The request body must be a JSON object', 400);
  }
  return parsed as Record<string, unknown>;
}

function streamResponse(protocol: WireProtocol, answer: WalletAnswer, context: AnswerContext, stop: () => void) {
  const body = eventStream(async (writer) => {
    try {
      await protocol.stream(answer, writer, context);
    } catch (error) {
      if (!protocol.streamError || (error as Error)?.name === 'AbortError') {
        throw error;
      }
      const { data, event } = protocol.streamError(walletError(error), context);
      writer.send(data, event);
    }
  }, stop);
  return new Response(body, { status: 200, headers: { 'content-type': 'text/event-stream' } });
}

async function answer(protocol: WireProtocol, wire: WireRequest, session: ProviderSession, signal: AbortSignal) {
  // A signal aborted before this listener is added never tells it, so a request stopped just as the site
  // connected asks the wallet nothing.
  signal.throwIfAborted();
  // Stopped by the SDK's signal, or by the SDK cancelling the stream it reads.
  const controller = new AbortController();
  signal.addEventListener('abort', () => controller.abort(signal.reason), { once: true });
  const stop = () => controller.abort(new DOMException('The SDK stopped reading the answer', 'AbortError'));
  const context = { id: crypto.randomUUID(), created: Math.floor(Date.now() / 1000), wire };
  const walletAnswer = askWallet(session, { ...wire.request, signal: controller.signal });
  if (!wire.stream) {
    return jsonResponse(200, protocol.body(await walletAnswer.result, context));
  }
  // The stream opens once the wallet names who answers; a failure before that is an HTTP error.
  await walletAnswer.started;
  return streamResponse(protocol, walletAnswer, context, stop);
}

export function createWalletFetch(connected: () => Promise<ConnectedState>): WalletFetch {
  const protocols = routes();
  return async (input, init) => {
    const request = asRequest(input, init);
    if (request.signal.aborted) {
      void request.body?.cancel(request.signal.reason).catch(() => {});
      throw request.signal.reason;
    }
    const url = new URL(request.url);
    const protocol = protocolFor(protocols, request, url);
    if (!protocol) {
      return notAnswered(request, url);
    }
    try {
      const wire = protocol.read(await jsonBody(request), url);
      request.signal.throwIfAborted();
      // The site connects once the visitor approves it in the wallet, which may never happen: a request the SDK
      // stops meanwhile rejects at once with the signal's reason.
      const state = await untilStopped(connected(), request.signal);
      checkToolImages(wire, state);
      return await answer(protocol, wire, state.session, request.signal);
    } catch (error) {
      if (request.signal.aborted) {
        throw request.signal.reason;
      }
      const failure = walletError(error);
      return jsonResponse(failure.status, protocol.error(failure));
    }
  };
}
