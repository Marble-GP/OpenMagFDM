'use strict';
// The language model for the AI SDK: any server with the OpenAI-compatible chat API, llama-server on this computer or
// another service (external.js).
// The base URL is always given; the SDK's own gateway is never used.
const crypto = require('node:crypto');
const { Readable } = require('node:stream');
const http = require('node:http');
const https = require('node:https');
const { createOpenAICompatible } = require('@ai-sdk/openai-compatible');
const { extractReasoningMiddleware, wrapLanguageModel } = require('ai');
const { thinkingOptions } = require('./provider');

// fetch without its limit of five minutes for the first byte: reading a long text on a CPU can take longer.
const streamed = (url, { method, headers, body, signal }) => new Promise((resolve, reject) => {
    const target = new URL(url), sent = (target.protocol === 'https:' ? https : http).request(target, { method, headers: Object.fromEntries(new Headers(headers)), signal }, reply => {
        const fields = Object.entries(reply.headers).flatMap(([key, value]) => [value].flat().map(entry => [key, entry]));
        // Response refuses a body with these, and numbers that are no status: thrown here, nobody would catch it.
        const empty = [204, 205, 304].includes(reply.statusCode);
        try { resolve(new Response(empty ? null : Readable.toWeb(reply), { status: reply.statusCode, headers: fields })); }
        catch (e) { reject(e); }
        if (empty) reply.resume();
    });
    sent.on('error', reject);
    sent.end(body);
});
// Some services number the calls of every answer anew (call_0). The agent tells the calls of a turn apart by their ids: one
// that the conversation has already gets another, of nine letters and digits, which every service takes back.
const ownIds = {
    wrapStream: async ({ doStream, params }) => {
        const taken = new Set(params.prompt.flatMap(({ content }) => Array.isArray(content) ? content.map(part => part.toolCallId) : [])), given = new Map();
        const idOf = id => {
            if (!taken.has(id)) return id;
            if (!given.has(id)) given.set(id, crypto.randomBytes(5).toString('hex').slice(0, 9));
            return given.get(id);
        };
        const { stream, ...rest } = await doStream();
        return { ...rest, stream: stream.pipeThrough(new TransformStream({ transform(part, controller) {
            controller.enqueue(part.type === 'tool-call' ? { ...part, toolCallId: idOf(part.toolCallId) } : /^tool-input-/.test(part.type) ? { ...part, id: idOf(part.id) } : part);
        } })) };
    }
};
// thinking: false, true (without a limit) or the most tokens to think; only llama-server knows it. A model of another
// service (external) thinks as it likes, and some write their thoughts into the text.
function languageModel({ baseURL, apiKey, model = 'default', thinking = false, external = false, fetch = streamed }) {
    if (!/^https?:\/\//.test(baseURL ?? '')) throw Object.assign(Error('The address of the model server is missing'), { code: 'HELPER_MODEL' });
    const made = createOpenAICompatible({
        name: 'helper', baseURL, apiKey, fetch, includeUsage: true,
        ...(external ? {} : { transformRequestBody: body => ({ ...body, ...thinkingOptions(thinking) }) })
    })(model);
    return external ? wrapLanguageModel({ model: made, middleware: [extractReasoningMiddleware({ tagName: 'think' }), ownIds] }) : made;
}
module.exports = { languageModel, streamed };
