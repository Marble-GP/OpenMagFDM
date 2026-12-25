'use strict';
// The helper's only way to a language model: the OpenAI-compatible chat API. llama-server speaks it, and so do other
// servers; nothing outside this file knows which model answers.
const http = require('node:http');
const https = require('node:https');
const error = (code, message) => Object.assign(Error(message), { code });

// As much of fetch as is needed here, but without its limit of five minutes for the first byte: an answer comes only when
// it is complete, and that can take longer on a CPU. The signal ends the wait.
const request = (url, { method, headers, body, signal }) => new Promise((resolve, reject) => {
    const sent = (url.startsWith('https:') ? https : http).request(url, { method, headers, signal }, async reply => {
        try {
            const chunks = [];
            for await (const chunk of reply) chunks.push(chunk);
            const text = Buffer.concat(chunks).toString('utf8'), status = reply.statusCode;
            resolve({ status, ok: status >= 200 && status < 300, text: async () => text });
        } catch (e) { reject(e); }
    });
    sent.on('error', reject);
    sent.end(body);
});

// What llama-server needs for thinking: false, true (without a limit) or the most tokens to think. Where the limit cuts a
// thought off, the model reads THOUGHT_ENOUGH as its own last words and answers. Without thinking the limit is 0: the template's
// switch alone does not keep Gemma 4 from thinking when a tool or a form of the answer is prescribed.
const THOUGHT_ENOUGH = '\n\nThat is enough thinking. I answer now with what the given text says.\n';
const thinkingOptions = thinking => ({
    chat_template_kwargs: { enable_thinking: !!thinking },
    ...(!thinking ? { thinking_budget_tokens: 0 } : Number.isInteger(thinking) ? { thinking_budget_tokens: thinking, reasoning_budget_message: THOUGHT_ENOUGH } : {})
});

// The tools of webui/automation/tools.js as function definitions.
function functionsOf(definitions, z, names) {
    return definitions.filter(([name]) => !names || names.includes(name)).map(([name, , description, shape]) => {
        const { $schema, ...parameters } = z.toJSONSchema(z.object(shape).strict(), { io: 'input' });
        return { type: 'function', function: { name, description, parameters } };
    });
}
// A model writes the arguments as text: {name, arguments} or {name, arguments: null, invalid: the text}.
function toolCall({ id, function: { name, arguments: text } = {} }) {
    let value = null;
    if (text && typeof text === 'object') value = text;
    else try { value = JSON.parse(text || '{}'); } catch { /* told below */ }
    const valid = value && typeof value === 'object' && !Array.isArray(value);
    return { id, name: String(name ?? ''), arguments: valid ? value : null, ...(valid ? {} : { invalid: String(text) }) };
}
class ChatProvider {
    constructor({ baseURL, apiKey, model = 'default', fetch = request }) {
        Object.assign(this, { baseURL: baseURL.replace(/\/+$/, ''), apiKey, model, fetch });
    }
    async post(endpoint, body, signal) {
        const response = await this.fetch(this.baseURL + endpoint, {
            method: 'POST', signal, body: JSON.stringify(body),
            headers: { 'Content-Type': 'application/json', ...(this.apiKey ? { Authorization: `Bearer ${this.apiKey}` } : {}) }
        });
        const text = await response.text();
        let data;
        try { data = JSON.parse(text); } catch { throw error('HELPER_MODEL', `The model server answered ${response.status} without JSON`); }
        if (!response.ok || data.error) {
            const { message = `status ${response.status}`, type } = data.error ?? {};
            throw error(type === 'exceed_context_size_error' ? 'HELPER_CONTEXT' : 'HELPER_MODEL', `The model server refused the request: ${message}`);
        }
        return data;
    }
    // {content, reasoning, toolCalls, finish, usage: {prompt, cached, completion}, timings}
    async chat({ messages, tools, toolChoice, schema, temperature = 0, seed = 1, maxTokens = 1024, thinking = false, signal }) {
        const data = await this.post('/chat/completions', {
            model: this.model, messages, temperature, seed, max_tokens: maxTokens,
            ...(tools?.length ? { tools, tool_choice: toolChoice ?? 'auto' } : {}),
            ...(schema ? { response_format: { type: 'json_schema', json_schema: { name: 'answer', strict: true, schema } } } : {}),
            ...thinkingOptions(thinking)
        }, signal);
        const choice = data.choices?.[0], message = choice?.message;
        if (!message) throw error('HELPER_MODEL', 'The model server sent no answer');
        return {
            content: message.content ?? '', reasoning: message.reasoning_content ?? '', toolCalls: (message.tool_calls ?? []).map(toolCall), finish: choice.finish_reason,
            usage: { prompt: data.usage?.prompt_tokens ?? 0, cached: data.usage?.prompt_tokens_details?.cached_tokens ?? 0, completion: data.usage?.completion_tokens ?? 0 },
            timings: data.timings ?? null
        };
    }
    async embed(input, signal) {
        const data = await this.post('/embeddings', { model: this.model, input }, signal);
        return data.data.sort((a, b) => a.index - b.index).map(item => item.embedding);
    }
}
module.exports = { ChatProvider, functionsOf, toolCall, request, thinkingOptions, THOUGHT_ENOUGH };
