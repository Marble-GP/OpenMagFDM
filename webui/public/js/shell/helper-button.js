// The place of the assistant: a strip along the right edge of the window, and the panel that slides out of it. In a wide
// window the panel stands beside the page and is open until the user closes it, which the browser remembers; in a narrow one
// it lies over the page and opens only on a click. The assistant itself (helper/panel.js) is loaded when it is first shown.
const LEAST = 360, STANDARD = 440, MOST = 760;
const DURATION = 220;
const recall = key => { try { return localStorage.getItem(`omfdm.assistant.${key}`); } catch { return null; } };
const remember = (key, value) => { try { localStorage.setItem(`omfdm.assistant.${key}`, value); } catch {} };

export const HelperButton = (() => {
    let strip = null, note = null, panel = null, edge = null, wide = null, open = false, sliding = null, width = STANDARD;

    // ---- width ----
    const most = () => Math.max(LEAST, Math.min(MOST, Math.floor(window.innerWidth / 2)));
    function resize(wanted) {
        width = Math.round(Math.min(most(), Math.max(LEAST, wanted || STANDARD)));
        document.documentElement.style.setProperty('--helper-width', `${width}px`);
        for (const [name, value] of [['valuemin', LEAST], ['valuemax', most()], ['valuenow', width]]) edge?.setAttribute(`aria-${name}`, value);
    }
    // The editor and the plots take their width from the page, and ask for it when the window changes.
    const settle = () => window.dispatchEvent(new Event('resize'));
    function makeEdge() {
        edge = document.createElement('div');
        edge.className = 'helper-edge';
        edge.tabIndex = 0;
        for (const [name, value] of [['role', 'separator'], ['aria-orientation', 'vertical'], ['aria-label', 'Width of the assistant']]) edge.setAttribute(name, value);
        const done = () => { remember('width', width); settle(); };
        edge.addEventListener('pointerdown', event => {
            if (event.button) return;
            event.preventDefault();
            edge.setPointerCapture(event.pointerId);
            const drag = ({ clientX }) => resize(window.innerWidth - clientX), end = () => {
                edge.removeEventListener('pointermove', drag);
                edge.removeEventListener('lostpointercapture', end);
                done();
            };
            edge.addEventListener('pointermove', drag);
            edge.addEventListener('lostpointercapture', end);
        });
        edge.addEventListener('dblclick', () => { resize(STANDARD); done(); });
        edge.addEventListener('keydown', event => {
            const step = { ArrowLeft: 20, ArrowRight: -20 }[event.key];
            if (!step) return;
            event.preventDefault();
            resize(width + step);
            done();
        });
        resize(width);
        return edge;
    }

    // ---- opening and closing ----
    function layout() { document.body.classList.toggle('helper-open', open); settle(); }
    // true when the movement came to its end, false when another one took its place
    async function slide(...frames) {
        sliding?.cancel();
        if (window.matchMedia('(prefers-reduced-motion:reduce)').matches) return true;
        const movement = sliding = panel.root.animate(frames.map(transform => ({ transform })), { duration: DURATION, easing: 'cubic-bezier(.3,0,.2,1)' });
        return movement.finished.then(() => true, () => false);
    }
    function state(value) {
        open = value;
        strip.setAttribute('aria-expanded', String(open));
        strip.inert = open; // it lies under the panel
    }
    // byUser: a click; otherwise the page opens it by itself, without taking the focus.
    async function show(byUser) {
        if (open || strip.disabled) return;
        strip.disabled = true;
        try {
            if (!panel) {
                ({ HelperPanel: panel } = await import('../helper/panel.js'));
                panel.root.prepend(makeEdge());
                panel.connect({ close: () => close(true), tell, docked: () => wide.matches });
                document.body.append(panel.root);
            }
            await panel.opened();
        } catch (error) {
            console.error('The assistant failed to load:', error);
            document.body.classList.remove('helper-open');
            if (byUser) alert(`The assistant is not available: ${error.message}`);
            return;
        } finally { strip.disabled = false; }
        if (byUser && wide.matches) remember('shown', 'yes');
        // The page makes room once, before the movement: its editor and plots would be drawn again for every step.
        state(true);
        panel.root.hidden = false;
        layout();
        if (byUser) { panel.focus(); await slide('translateX(100%)', 'none'); }
    }
    async function close(byUser) {
        if (!open) return;
        if (byUser && wide.matches) remember('shown', 'no');
        const focused = panel.root.contains(document.activeElement);
        state(false);
        panel.closed();
        if (focused) strip.focus({ preventScroll: true });
        if (byUser && !await slide('none', 'translateX(100%)')) return;
        if (open) return;
        panel.root.hidden = true;
        layout();
    }
    // What happens in the closed panel: '', or a few words. urgent: the user has to do something.
    function tell(text, urgent = false) {
        note.textContent = text;
        note.hidden = !text;
        strip.classList.toggle('urgent', urgent);
    }

    // Who can neither use it nor turn it on does not see it.
    async function mount() {
        wide = window.matchMedia('(min-width:1351px)');
        const wanted = () => wide.matches && recall('shown') !== 'no';
        resize(Number(recall('width')));
        // The room is kept from the start for who had it the last time: the page does not jump when the answer is there.
        const before = recall('there') === 'yes', room = there => { document.body.classList.toggle('helper-there', there); document.body.classList.toggle('helper-open', there && wanted()); };
        if (before) room(true);
        const status = await fetch('/api/helper/status').then(response => response.ok ? response.json() : null).catch(() => null);
        const there = Boolean(status && (status.enabled || status.editable));
        remember('there', there ? 'yes' : 'no');
        if (there !== before) room(there);
        if (!there) return;
        strip = document.createElement('button');
        Object.assign(strip, { type: 'button', id: 'helperButton', className: 'helper-strip', title: 'Open the assistant' });
        const label = document.createElement('span');
        label.className = 'helper-strip-label';
        label.textContent = 'Assistant';
        note = document.createElement('span');
        note.className = 'helper-strip-note';
        strip.append(label, note);
        tell('');
        state(false);
        strip.addEventListener('click', () => void show(true));
        document.body.append(strip);
        wide.addEventListener('change', () => { if (!wide.matches) void close(false); else if (wanted()) void show(false); });
        window.addEventListener('resize', () => { if (width > most()) resize(width); });
        if (wanted()) await show(false);
    }
    return { mount };
})();
