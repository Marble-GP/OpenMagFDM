// Menus of a page: <details class="menu"><summary>More</summary><div class="menu-panel">…</div></details>.
// A menu closes after a choice, with Escape and with a click elsewhere. data-keep: a control that leaves it open.
// It opens upwards where the window ends below it, and moves sideways to stay inside.

export function mountMenus() {
    const open = () => document.querySelectorAll('details.menu[open]');
    document.addEventListener('click', event => {
        for (const menu of open()) {
            const inside = menu.contains(event.target);
            const chosen = inside && event.target.closest('.menu-panel button, .menu-panel a') && !event.target.closest('[data-keep]');
            if (!inside || chosen) menu.open = false;
        }
    });
    // the event of an opened <details> does not bubble
    document.addEventListener('toggle', event => {
        const menu = event.target;
        if (!menu.matches?.('details.menu')) return;
        const panel = menu.querySelector('.menu-panel');
        menu.classList.remove('menu-up');
        panel.style.translate = '';
        if (!menu.open) return;
        const { top, bottom } = menu.getBoundingClientRect(), { height, left, right } = panel.getBoundingClientRect();
        menu.classList.toggle('menu-up', bottom + height + 12 > innerHeight && top > height + 12);
        const end = document.querySelector('.container').getBoundingClientRect().right - 8;
        panel.style.translate = `${left < 8 ? 8 - left : Math.min(0, Math.max(end - right, 8 - left))}px`;
    }, true);
    document.addEventListener('keydown', event => {
        if (event.key !== 'Escape') return;
        for (const menu of open()) {
            const focused = menu.contains(document.activeElement);
            menu.open = false;
            if (focused) menu.querySelector('summary').focus();
        }
    });
}
