// YAML editor with completion, diagnostics and material colour swatches.
import { addContextSnippets } from './completers.js';
import { AppState } from '../core/state.js';

export async function initializeConfigEditor() {
    // Load YAML schema
    try {
        const response = await fetch('/yaml-schema.json');
        AppState.yamlSchema = await response.json();
    } catch (error) {
        console.error('Failed to load YAML schema:', error);
    }

    // Initialize Ace Editor
    const editor = ace.edit('yamlEditor');
    editor.setTheme('ace/theme/monokai');
    editor.session.setMode('ace/mode/yaml');
    editor.setOptions({
        enableBasicAutocompletion: true,  // Enable autocompletion (we'll use only custom completer)
        enableLiveAutocompletion: true,
        enableSnippets: false,  // Disable snippets to avoid unwanted completions
        showPrintMargin: false,
        fontSize: '14px',
        tabSize: 2,
        useSoftTabs: true
    });

    // Shared, path-aware analysis config assistance (also tested outside Ace).
    const yamlCompleter = {
        getCompletions: function(editor, session, pos, prefix, callback) {
            if (!AppState.yamlSchema) { callback(null, []); return; }
            const result = OpenMagYaml.complete(editor.getValue(), pos, AppState.yamlSchema, jsyaml);
            const context = result.context;
            // Preserve existing block snippets; never insert a block into a scalar value.
            if (context && !context.valueMode) {
                const path = context.path.filter(p => typeof p !== 'number');
                addContextSnippets(result.items, path.at(-1), path.at(-2), false, null);
            }
            callback(null, result.items);
        }
    };

    // Remove all default completers and use only our custom completer
    ace.require('ace/ext/language_tools');
    editor.completers = [yamlCompleter];  // Only use our custom completer

    // Enable YAML validation on change
    editor.session.on('change', function() {
        validateYAML(editor);
    });

    AppState.aceEditor = editor;

    // Initial validation
    validateYAML(editor);

    // Ace measures its container only when it is told to: the window, the assistant and the list of problems change it.
    new ResizeObserver(() => editor.resize()).observe(editor.container);

    // Phase D.5: inline colour swatches next to material-name lines.
    initMaterialSwatches(editor);
}

// Phase D.5: inline material-colour swatches in the Ace editor.
// Strategy: maintain a single position-absolute overlay <div> stacked
// over the editor container. On every YAML change (debounced 200 ms)
// we re-parse the doc, walk doc.materials, and for each entry with an
// rgb: [r,g,b] property we look up the row where its name is defined
// and append a 12 x 12 swatch to the overlay positioned via
// renderer.textToScreenCoordinates(). The overlay is re-positioned
// (cheap path) on every renderer afterRender so the swatches track the
// editor when scrolling / folding / resizing without a YAML re-parse.

function initMaterialSwatches(editor) {
    if (editor._swatchInit) return;
    editor._swatchInit = true;
    editor._swatchEntries = [];   // [{ name, row, color }, ...]
    let parseTimer = null;
    const reparse = () => {
        clearTimeout(parseTimer);
        parseTimer = setTimeout(() => {
            editor._swatchEntries = computeMaterialSwatchEntries(editor);
            positionMaterialSwatches(editor);
        }, 200);
    };
    editor.session.on('change', reparse);
    editor.renderer.on('afterRender', () => positionMaterialSwatches(editor));
    window.addEventListener('resize', () => positionMaterialSwatches(editor));
    editor._swatchEntries = computeMaterialSwatchEntries(editor);
    positionMaterialSwatches(editor);
}

function computeMaterialSwatchEntries(editor) {
    let doc;
    try { doc = jsyaml.load(editor.getValue()) || {}; }
    catch (_) { return []; }
    if (!doc || typeof doc !== 'object') return [];
    const materials = (doc.materials && typeof doc.materials === 'object') ? doc.materials : {};
    const names = Object.keys(materials);
    if (names.length === 0) return [];
    const lines = editor.session.getDocument().getAllLines();
    // The materials: block starts at some row; the keys are nested one
    // indent level under it. We scan for the keys with a regex so the
    // search is robust to varying indentation widths.
    const entries = [];
    for (const name of names) {
        const m = materials[name];
        if (!m || typeof m !== 'object' || !Array.isArray(m.rgb) || m.rgb.length < 3) continue;
        const r = Math.max(0, Math.min(255, Math.round(Number(m.rgb[0]) || 0)));
        const g = Math.max(0, Math.min(255, Math.round(Number(m.rgb[1]) || 0)));
        const b = Math.max(0, Math.min(255, Math.round(Number(m.rgb[2]) || 0)));
        const namePattern = name.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
        const re = new RegExp(`^\\s+${namePattern}\\s*:\\s*$`);
        const row = lines.findIndex(ln => re.test(ln));
        if (row < 0) continue;
        entries.push({ name, row, color: `rgb(${r}, ${g}, ${b})`, lineLen: lines[row].length });
    }
    return entries;
}

function positionMaterialSwatches(editor) {
    const entries = editor._swatchEntries || [];
    const container = editor.container;
    let overlay = container.querySelector('.mat-swatch-overlay');
    if (!overlay) {
        overlay = document.createElement('div');
        overlay.className = 'mat-swatch-overlay';
        overlay.style.cssText = 'position:absolute; inset:0; pointer-events:none; z-index:5; overflow:hidden;';
        container.appendChild(overlay);
    }
    overlay.innerHTML = '';
    if (entries.length === 0) return;
    const containerRect = container.getBoundingClientRect();
    const visibleTop    = editor.renderer.getFirstVisibleRow();
    const visibleBottom = editor.renderer.getLastVisibleRow();
    for (const e of entries) {
        // Skip rows outside the visible viewport for cheaper layout.
        if (e.row < visibleTop - 1 || e.row > visibleBottom + 1) continue;
        const screen = editor.renderer.textToScreenCoordinates(e.row, e.lineLen);
        const left = screen.pageX - containerRect.left - window.scrollX + 6;
        const top  = screen.pageY - containerRect.top  - window.scrollY + 2;
        const swatch = document.createElement('div');
        swatch.style.cssText =
            'position:absolute; width:12px; height:12px; border:1px solid rgba(0,0,0,0.45); ' +
            'border-radius:2px; box-shadow:0 0 0 1px rgba(255,255,255,0.25);';
        swatch.style.background = e.color;
        swatch.style.left = `${left}px`;
        swatch.style.top  = `${top}px`;
        swatch.title = `${e.name} — ${e.color}`;
        overlay.appendChild(swatch);
    }
}

// Get full context path (all parent keywords) by analyzing indentation
export function getContextPath(editor, session, pos) {
    const currentLine = pos.row;
    const currentIndent = getIndentLevel(session.getLine(currentLine));
    const path = [];

    // Build path by finding all parent keywords
    let searchIndent = currentIndent;
    for (let i = currentLine - 1; i >= 0; i--) {
        const line = session.getLine(i);
        const indent = getIndentLevel(line);

        // Found a line with less indentation
        if (indent < searchIndent) {
            const match = line.match(/^\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*:/);
            if (match) {
                path.unshift(match[1]); // Add to beginning of path
                searchIndent = indent;

                // Stop when we reach the top level
                if (indent === 0) break;
            }
        }
    }

    return path;
}

function getIndentLevel(line) {
    const match = line.match(/^(\s*)/);
    return match ? match[1].length : 0;
}

// YAML validation function with linting
function validateYAML(editor) {
    editor.session.setAnnotations(OpenMagYaml.analyze(
        editor.getValue(), AppState.yamlSchema || {keywords: {}}, jsyaml));
}

