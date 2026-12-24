'use strict';
// The language model for the AI SDK: any server with the OpenAI-compatible chat API, here llama-server on this computer.
// The base URL is always given; the SDK's own gateway is never used.
const { Readable } = require('node:stream');
const http = require('node:http');
const https = require('node:https');
const { createOpenAICompatible } = require('@ai-sdk/openai-compatible');
const { thinkingOptions } = require('./provider');

// fetch without its limit of five minutes for the first byte: reading a long text on a CPU can take longer.
const streamed = (url, { method, headers, body, signal }) => new Promise((resolve, reject) => {
    const target = new URL(url), sent = (target.protocol === 'https:' ? https : http).request(target, { method, headers: Object.fromEntries(new Headers(headers)), signal }, reply => {
        const fields = Object.entries(reply.headers).flatMap(([key, value]) => [value].flat().map(entry => [key, entry]));
        resolve(new Response(Readable.toWeb(reply), { status: reply.statusCode, headers: fields }));
    });
    sent.on('error', reject);
    sent.end(body);
});
// thinking: false, true (without a limit) or the most tokens to think.
function languageModel({ baseURL, apiKey, model = 'default', thinking = false, fetch = streamed }) {
    if (!/^https?:\/\//.test(baseURL ?? '')) throw Object.assign(Error('The address of the model server is missing'), { code: 'HELPER_MODEL' });
    return createOpenAICompatible({
        name: 'helper', baseURL, apiKey, fetch, includeUsage: true,
        transformRequestBody: body => ({ ...body, ...thinkingOptions(thinking) })
    })(model);
}
module.exports = { languageModel };
