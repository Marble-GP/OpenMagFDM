// Drop-down list used by the configuration and result pickers.

/**
 * Initialize custom select event handlers
 * @param {string} kind - Prefix of the element ids ('config' or 'result')
 * @param {HTMLSelectElement} nativeSelect - Hidden select that holds the value
 * @param {{sync: Function, choose: Function}} actions - sync: show the value of the select;
 *     choose: the user picked an entry
 */
export function initCustomSelect(kind, nativeSelect, { sync, choose: onChoose }) {
    const container = document.getElementById(`${kind}SelectContainer`);
    const trigger = document.getElementById(`${kind}SelectTrigger`);
    const options = document.getElementById(`${kind}SelectOptions`);
    const entries = () => Array.from(options.querySelectorAll('.custom-select-option'));
    const selected = () => entries().find(entry => entry.getAttribute('data-value') === nativeSelect.value) || entries()[0];
    const focusOption = option => {
        option?.focus({preventScroll:true});
        option?.scrollIntoView({block:'nearest'});
    };
    // Fixed positioning avoids clipping by the scrolling workspace panel.
    // Prefer opening upward when there is insufficient space below the trigger.
    const positionOptions = () => {
        const rect = trigger.getBoundingClientRect();
        const {clientWidth: width, clientHeight: height} = document.documentElement;
        const gap = 4, margin = 8;
        const below = Math.max(0, height - rect.bottom - gap - margin);
        const above = Math.max(0, rect.top - gap - margin);
        const upward = below < Math.min(300, options.scrollHeight) && above > below;
        options.style.left = `${Math.max(margin, Math.min(rect.left, width - rect.width - margin))}px`;
        options.style.width = `${Math.max(0, Math.min(rect.width, width - 2 * margin))}px`;
        options.style.maxHeight = `${Math.min(300, upward ? above : below)}px`;
        options.style.top = upward ? 'auto' : `${rect.bottom + gap}px`;
        options.style.bottom = upward ? `${height - rect.top + gap}px` : 'auto';
    };
    const setOpen = open => {
        if (open) sync();
        container.classList.toggle('open', open);
        trigger.setAttribute('aria-expanded', String(open));
        if (open) { positionOptions(); selected()?.scrollIntoView({block:'nearest'}); }
    };
    const choose = async option => {
        nativeSelect.value = option.getAttribute('data-value');
        sync();
        setOpen(false);
        trigger.focus({preventScroll:true});
        // Loading a configuration may be cancelled by the unsaved-editor guard or fail.
        try { await onChoose(); } finally { sync(); }
    };

    // Toggle dropdown on trigger click
    trigger.addEventListener('click', () => {
        const open = !container.classList.contains('open');
        setOpen(open);
        if (open) focusOption(selected());
    });
    trigger.addEventListener('keydown', e => {
        if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
            e.preventDefault();
            setOpen(true);
            focusOption(selected());
        }
    });
    options.addEventListener('keydown', e => {
        const items = entries();
        const index = items.indexOf(e.target.closest('.custom-select-option'));
        if (index < 0) return;
        if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); void choose(items[index]); }
        else if (['ArrowDown', 'ArrowUp', 'Home', 'End'].includes(e.key)) {
            e.preventDefault();
            const next = e.key === 'Home' ? 0 : e.key === 'End' ? items.length - 1
                : (index + (e.key === 'ArrowDown' ? 1 : -1) + items.length) % items.length;
            focusOption(items[next]);
        }
    });
    nativeSelect.addEventListener('change', sync);

    // Handle option selection
    options.addEventListener('click', (e) => {
        const option = e.target.closest('.custom-select-option');
        if (option) void choose(option);
    });

    // Close dropdown when clicking outside
    document.addEventListener('click', (e) => {
        if (!container.contains(e.target)) {
            setOpen(false);
        }
    });

    // Close on Escape key
    document.addEventListener('keydown', (e) => {
        if (e.key === 'Escape' && container.classList.contains('open')) {
            setOpen(false);
            trigger.focus();
        }
    });
    container.addEventListener('focusout', e => {
        if (!container.contains(e.relatedTarget)) setOpen(false);
    });
    // Scrolling the list itself stays local; moving its parent closes it so
    // the floating menu cannot become detached from its trigger.
    document.addEventListener('scroll', e => {
        if (!options.contains(e.target)) setOpen(false);
    }, true);
    window.addEventListener('resize', () => setOpen(false));
}
