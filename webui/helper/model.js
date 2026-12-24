'use strict';
// The language model for the AI SDK: any server with the OpenAI-compatible chat API, llama-server on this computer or
// another service (external.js).
// The base URL is always given; the SDK's own gateway is never used.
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
// thinking: false, true (without a limit) or the most tokens to think; only llama-server knows it. A model of another
// service (external) thinks as it likes, and some write their thoughts into the text.
function languageModel({ baseURL, apiKey, model = 'default', thinking = false, external = false, fetch = streamed }) {
    if (!/^https?:\/\//.test(baseURL ?? '')) throw Object.assign(Error('The address of the model server is missing'), { code: 'HELPER_MODEL' });
    const made = createOpenAICompatible({
        name: 'helper', baseURL, apiKey, fetch, includeUsage: true,
        ...(external ? {} : { transformRequestBody: body => ({ ...body, ...thinkingOptions(thinking) }) })
    })(model);
    return external ? wrapLanguageModel({ model: made, middleware: extractReasoningMiddleware({ tagName: 'think' }) }) : made;
}
module.exports = { languageModel, streamed };
