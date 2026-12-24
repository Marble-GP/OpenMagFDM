// Requests to the assistant.
import { AppState } from '../core/state.js';

const failure = (data, status) => Object.assign(new Error(data.error || `HTTP ${status}`), { code: data.code });
export async function ask(path, method = 'GET', body) {
    const response = await fetch(`/api/helper/${path}`, { method, ...(body === undefined ? {} : { headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }) });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw failure(data, response.status);
    return data;
}
// The objects in the `data:` lines of a stream, from pieces cut anywhere.
export function reader(onEvent) {
    let rest = '';
    return piece => {
        const blocks = (rest + piece).split('\n\n');
        rest = blocks.pop();
        for (const block of blocks) if (block.startsWith('data: ')) onEvent(JSON.parse(block.slice(6)));
    };
}
// One turn: onEvent gets its events. The signal ends the work on the server too.
export async function turn(path, body, onEvent, signal) {
    const response = await fetch(`/api/helper/${path}`, { method: 'POST', signal, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ userId: AppState.userId, ...body }) });
    if (!response.ok) throw failure(await response.json().catch(() => ({})), response.status);
    const stream = response.body.getReader(), decoder = new TextDecoder(), feed = reader(onEvent);
    for (;;) {
        const { done, value } = await stream.read();
        if (done) return;
        feed(decoder.decode(value, { stream: true }));
    }
}
