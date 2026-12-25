// Small helpers for messages and text.

export function fmtBytes(n) {
    if (n < 1024) return n + ' B';
    if (n < 1048576) return (n / 1024).toFixed(1) + ' KB';
    if (n < 1073741824) return (n / 1048576).toFixed(1) + ' MB';
    return (n / 1073741824).toFixed(2) + ' GB';
}

const hiding = new WeakMap(); // the timer of the message that an element shows

/** type: success or info, which go away by themselves, or warning or error, which stay until the next message */
export function showStatus(elementId, message, type) {
    const element = document.getElementById(elementId);
    clearTimeout(hiding.get(element));
    element.className = `status-message status-${type}`;
    element.textContent = message;
    element.style.display = 'block';
    if (type === 'success' || type === 'info') hiding.set(element, setTimeout(() => { element.style.display = 'none'; }, 5000));
}

/** Take away a warning or an error that is settled; a success or info message goes by itself. */
export function clearProblem(elementId) {
    const element = document.getElementById(elementId);
    if (element && /\bstatus-(warning|error)\b/.test(element.className)) element.style.display = 'none';
}

export function escapeHtml(value) {
    return String(value == null ? '' : value)
        .replace(/&/g, '&amp;').replace(/</g, '&lt;')
        .replace(/>/g, '&gt;').replace(/"/g, '&quot;')
        .replace(/'/g, '&#39;');
}
