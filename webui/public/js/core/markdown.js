// The manuals as page elements: headings, paragraphs, lists, tables, code and links. Nothing in the text becomes markup.
const node = (tag, ...children) => { const element = document.createElement(tag); element.append(...children); return element; };
export const anchor = text => text.toLowerCase().replace(/[^\p{L}\p{N}\s_-]/gu, '').trim().replace(/\s/g, '-');

// link(target): the address of a link, or null for one that leads nowhere here
export function inline(text, link) {
    return text.split(/(`[^`]+`|\*\*.+?\*\*|\*[^*\s][^*]*\*|\[[^\]]+\]\([^)\s]+\))/).filter(Boolean).map(piece => {
        if (/^`[^`]+`$/.test(piece)) return node('code', piece.slice(1, -1));
        if (/^\*\*.+\*\*$/.test(piece)) return node('strong', ...inline(piece.slice(2, -2), link));
        if (/^\*[^*\s][^*]*\*$/.test(piece)) return node('em', piece.slice(1, -1));
        const named = /^\[([^\]]+)\]\(([^)\s]+)\)$/.exec(piece);
        if (!named) return document.createTextNode(piece);
        const address = link(named[2]), words = inline(named[1], link);
        if (!address) return node('span', ...words);
        const made = node('a', ...words);
        made.href = address;
        if (/^https?:/.test(address)) { made.target = '_blank'; made.rel = 'noopener'; }
        return made;
    });
}
const ITEM = /^(\s*)(?:[-*+]|\d+[.)])\s+(.*)$/, ORDERED = /^\s*\d+[.)]\s/;
const cells = line => line.trim().replace(/^\||\|$/g, '').split(/(?<!\\)\|/).map(cell => cell.trim().replaceAll('\\|', '|'));

export function render(text, link) {
    const lines = text.replace(/\r\n/g, '\n').split('\n'), made = [];
    let k = 0;
    const list = indent => {
        const root = node(ORDERED.test(lines[k]) ? 'ol' : 'ul');
        while (k < lines.length) {
            const item = ITEM.exec(lines[k]);
            if (!item || item[1].length < indent) break;
            if (item[1].length > indent) { (root.lastChild ?? root).append(list(item[1].length)); continue; }
            const words = [item[2]];
            // the lines of an item go on until a blank one, a new item or a block of code
            for (k++; k < lines.length && lines[k].trim() && !ITEM.test(lines[k]) && !lines[k].trim().startsWith('```') && /^\s/.test(lines[k]); k++) words.push(lines[k].trim());
            root.append(node('li', ...inline(words.join(' '), link)));
            if (lines[k]?.trim().startsWith('```') && /^\s/.test(lines[k])) root.lastChild.append(code());
        }
        return root;
    };
    const code = () => {
        const indent = /^\s*/.exec(lines[k])[0].length, inner = [];
        for (k++; k < lines.length && !lines[k].trim().startsWith('```'); k++) inner.push(lines[k].slice(Math.min(indent, /^\s*/.exec(lines[k])[0].length)));
        k++;
        const block = node('pre', inner.join('\n'));
        block.tabIndex = 0;
        return block;
    };
    while (k < lines.length) {
        const line = lines[k], heading = /^(#{1,6})\s+(.+)$/.exec(line);
        if (!line.trim()) k++;
        else if (heading) {
            // the page has a heading above the manual
            const title = node(`h${Math.min(6, heading[1].length + 1)}`, ...inline(heading[2], link));
            title.id = `manual-${anchor(heading[2])}`;
            made.push(title); k++;
        } else if (line.trim().startsWith('```')) made.push(code());
        else if (line.startsWith('|') && /^\|[\s:|-]+\|?\s*$/.test(lines[k + 1] ?? '')) {
            const table = node('table', node('thead', node('tr', ...cells(line).map(cell => node('th', ...inline(cell, link)))))), body = node('tbody');
            for (k += 2; k < lines.length && lines[k].startsWith('|'); k++) body.append(node('tr', ...cells(lines[k]).map(cell => node('td', ...inline(cell, link)))));
            table.append(body);
            const wrap = node('div', table);
            wrap.className = 'manual-table';
            made.push(wrap);
        } else if (ITEM.test(line)) made.push(list(ITEM.exec(line)[1].length));
        else if (/^\s*(?:-{3,}|\*{3,})\s*$/.test(line)) { made.push(node('hr')); k++; }
        else if (line.startsWith('>')) {
            const words = [];
            for (; k < lines.length && lines[k].startsWith('>'); k++) words.push(lines[k].replace(/^>\s?/, ''));
            made.push(node('blockquote', ...inline(words.join(' '), link)));
        } else {
            const words = [];
            for (; k < lines.length && lines[k].trim() && !/^#{1,6}\s/.test(lines[k]) && !lines[k].trim().startsWith('```') && !ITEM.test(lines[k]) && !lines[k].startsWith('|'); k++) words.push(lines[k].trim());
            if (words.length) made.push(node('p', ...inline(words.join(' '), link)));
            else { made.push(node('p', ...inline(line, link))); k++; } // a line that only looks like something else
        }
    }
    return made;
}
