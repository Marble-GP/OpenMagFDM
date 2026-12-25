'use strict';
// A language model service for tests: the OpenAI-compatible API on this computer, with what the real ones refuse.
const http = require('node:http');
const { once } = require('node:events');
const KEY = 'sk-test-0123456789abcdef';
// A service on this computer. answer(body, request): {status, json}, {status, page}, {json}, or {parts, calls, usage} for a stream;
// refuses: the names of what it does not accept. sort(message), about(message): how the assistant's questions about a message
// are answered: its task, and 'file' when it is about the open file.
const REFUSED = {
    max_tokens: [body => 'max_tokens' in body, "Unsupported parameter: 'max_tokens' is not supported with this model. Use 'max_completion_tokens' instead."],
    long: [body => Math.max(body.max_tokens ?? 0, body.max_completion_tokens ?? 0) > 3000, 'max_tokens must be at most 3000'],
    temperature: [body => 'temperature' in body, "Unsupported value: 'temperature' does not support 0 with this model."],
    stream_options: [body => 'stream_options' in body, 'Unknown field: stream_options'],
    tool_choice: [body => body.tool_choice === 'required', 'tool_choice "required" is not supported'],
    other: [() => true, 'The request is wrong']
};
async function standIn({ refuses = [], answer = () => ({ parts: ['In metres.'] }), names = ['small-1', 'large-1'], key = KEY, sort = () => 'question', about = () => 'manuals' } = {}) {
    const requests = [], server = http.createServer(async (request, response) => {
        let text = '';
        for await (const chunk of request) text += chunk;
        const body = text ? JSON.parse(text) : null, given = request.headers.authorization;
        requests.push({ url: request.url, body, given, method: request.method });
        const json = (status, value) => { response.writeHead(status, { 'content-type': 'application/json' }); response.end(JSON.stringify(value)); };
        if (key && given !== `Bearer ${key}`) return json(401, { error: { message: `Incorrect API key provided: ${given}` } });
        if (request.url === '/v1/models') return names ? json(200, { object: 'list', data: names.map(id => ({ id })) }) : json(404, { error: 'not found' });
        if (request.url !== '/v1/chat/completions') return json(404, { error: { message: 'no such address' } });
        const refused = refuses.find(name => REFUSED[name][0](body));
        if (refused) return json(400, { error: { message: REFUSED[refused][1] } });
        const message = content => ({ id: 'a', object: 'chat.completion', created: 1, model: body.model, choices: [{ index: 0, message: { role: 'assistant', content }, finish_reason: 'stop' }], usage: { prompt_tokens: 40, completion_tokens: 2, total_tokens: 42 } });
        const last = () => body.messages.at(-1).content.split('Last message:\n').at(-1);
        if (/^Sort the last message/.test(body.messages[0].content)) return json(200, message(sort(last())));
        // The assistant's question whether a message is about the open file.
        if (!body.stream && !body.tools && /^A user of OpenMagFDM/.test(body.messages[0].content)) return json(200, message(about(last())));
        const { status = 200, json: value, page, parts = [], calls, usage, hang } = answer(body, message);
        if (page) { response.writeHead(status, { 'content-type': 'text/html' }); return response.end(page); }
        if (value) return json(status, value);
        response.writeHead(200, { 'content-type': 'text/event-stream' });
        const send = (delta, finish = null, more) => response.write(`data: ${JSON.stringify({ id: 'x', object: 'chat.completion.chunk', created: 1, model: body.model, choices: [{ index: 0, delta, finish_reason: finish }], ...more })}\n\n`);
        for (const part of parts) send({ content: part });
        calls?.forEach(({ name, input, id }, index) => send({ tool_calls: [{ index, id: id ?? `call_${requests.length}_${index}`, type: 'function', function: { name, arguments: JSON.stringify(input) } }] }));
        if (hang) return;
        send({}, calls ? 'tool_calls' : 'stop', usage && body.stream_options ? { usage } : {});
        response.end('data: [DONE]\n\n');
    }).listen(0, '127.0.0.1');
    await once(server, 'listening');
    const host = `127.0.0.1:${server.address().port}`;
    const close = () => { server.closeAllConnections(); server.close(); };
    return { host, close, url: `http://${host}/v1`, requests, chats: () => requests.filter(({ body }) => body?.stream) };
}
module.exports = { KEY, standIn };
