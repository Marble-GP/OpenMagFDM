// The button of the assistant in the header. The assistant itself is loaded when it is opened for the first time.
export const HelperButton = (() => {
    let panel = null;
    async function toggle(button) {
        button.disabled = true;
        try {
            panel ??= (await import('../helper/panel.js')).HelperPanel;
            await panel.toggle(button);
        } catch (error) {
            console.error('The assistant failed to load:', error);
            alert(`The assistant is not available: ${error.message}`);
        } finally { button.disabled = false; }
    }
    // Who can neither use it nor turn it on does not see it.
    async function mount() {
        const status = await fetch('/api/helper/status').then(response => response.ok ? response.json() : null).catch(() => null);
        if (!status || (!status.enabled && !status.editable)) return;
        const button = document.getElementById('helperButton');
        button.hidden = false;
        button.addEventListener('click', () => void toggle(button));
    }
    return { mount };
})();
