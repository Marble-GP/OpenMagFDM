// The answers of the assistant as page elements. All of it is text of a language model: it never becomes markup.
export const UNKNOWN = 'NOT_DOCUMENTED';

export function element(tag, { className, text, ...rest } = {}, ...children) {
    const made = document.createElement(tag);
    if (className) made.className = className;
    if (text !== undefined) made.textContent = text;
    Object.assign(made, rest);
    made.append(...children);
    return made;
}
// The computer of the server, as its user would say it.
export const computer = () => /^(localhost|127\.|\[::1\])/.test(location.hostname) ? 'this computer' : 'the computer of this server';
// Blocks of code, `code` and **bold**; everything else stays as it is written.
export function parts(text) {
    const found = [];
    for (const [k, piece] of text.split(/```/).entries()) {
        if (k % 2) { found.push({ kind: 'block', text: piece.replace(/^[\w-]*[ \t]*\r?\n/, '').replace(/\s+$/, '') }); continue; }
        // The line breaks around a block belong to the block.
        const plain = piece.replace(k ? /^\s*\n/ : /^\s+/, '');
        for (const [i, inner] of plain.split(/(`[^`\n]+`|\*\*[^*\n]+\*\*)/).entries())
            if (inner) found.push(i % 2 ? inner[0] === '`' ? { kind: 'code', text: inner.slice(1, -1) } : { kind: 'bold', text: inner.slice(2, -2) } : { kind: 'text', text: inner });
    }
    return found;
}
const TAGS = { block: 'pre', code: 'code', bold: 'strong' };
export function showAnswer(target, text) {
    // The word by which the model says that the manuals do not tell; while it is still being written, too.
    const words = text.replaceAll(UNKNOWN, '').trim();
    target.replaceChildren(...(UNKNOWN.startsWith(words) ? [] : parts(words)).map(part => part.kind === 'text' ? document.createTextNode(part.text) : element(TAGS[part.kind], { text: part.text })));
}

const TITLES = {
    yaml_write: 'Save a configuration', model_write: 'Save a 3D model file', files_rename: 'Rename', files_delete: 'Delete for ever',
    analysis_start: 'Start an analysis', analysis_cancel: 'Stop an analysis', analysis_resume: 'Resume waiting analyses',
};
// What a request would do, from what the server will carry out: {title, facts: [[name, value]], content}
export function described({ tool, input }) {
    const { id, targetId, config, image, library, meshOnly, jobId, content, expectedRevision, revision, idempotencyKey, ...others } = input;
    const facts = [
        [targetId ? 'From' : 'File', id], ['To', targetId], ['Configuration', config?.id], ['Image', image?.id], ['Material library', library?.id],
        ['Extent', meshOnly ? 'the mesh only, without solving' : undefined], ['Job', jobId],
        ['Effect', expectedRevision === undefined ? undefined : expectedRevision === null ? 'a new file' : 'replaces the existing file'],
        ...Object.entries(others).map(([key, value]) => [key, typeof value === 'string' ? value : JSON.stringify(value)]),
    ].filter(([, value]) => value !== undefined);
    return { title: TITLES[tool] ?? tool, facts, content };
}

// The changed lines of a draft, as in a comparison of two files; the signs are text, so that colour is not all there is.
export function showChanges(target, lines) {
    target.replaceChildren(...lines.map(({ sign, text }) => element('span', { className: { '+': 'added', '-': 'removed', '…': 'gap' }[sign] ?? '', text: `${sign} ${text}` })));
    const count = sign => lines.filter(line => line.sign === sign).length;
    return `${count('+')} added, ${count('-')} removed`;
}

const STOPPED = {
    user: 'Stopped.', time: 'Stopped: the answer took too long.', steps: 'Stopped: the assistant did not come to an end. Ask for a smaller step.',
    repetition: 'Stopped: the assistant repeated itself. Try other words.', length: 'The answer was cut off at its greatest length.',
};
export const stoppedText = reason => STOPPED[reason] ?? 'Stopped.';
const TASKS = { question: 'Looking for the answer', configuration: 'Working on the configuration', operation: 'Working in the workspace' };
// What the assistant is doing, for the line below an unfinished answer; null: as before.
export function activity(event) {
    switch (event.type) {
        case 'starting': return 'Loading the model';
        case 'sorting': return 'Reading the message';
        case 'task': return TASKS[event.task];
        case 'searching': return 'Searching the manuals';
        case 'thinking': return 'Thinking';
        case 'text': return 'Writing';
        case 'tool': return `Working: ${event.name}`;
        default: return null;
    }
}
