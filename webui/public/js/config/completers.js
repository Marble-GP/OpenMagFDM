// Completion for the material library editor.
import { getContextPath } from './editor.js';
import { AppState } from '../core/state.js';

// Add context-aware snippets
// isValuePosition: true if cursor is after "key: " (in value position)
// lineKey: the key name on the current line when isValuePosition is true
export function addContextSnippets(completions, parentContext, grandparentContext, isValuePosition = false, lineKey = null) {
    if (!AppState.yamlSchema || !AppState.yamlSchema.snippets) return;

    const snippets = AppState.yamlSchema.snippets;

    // Add boundary condition snippets (for inner, outer, left, right, top, bottom, theta_min, theta_max)
    const boundaryContexts = ['inner', 'outer', 'left', 'right', 'top', 'bottom', 'theta_min', 'theta_max'];
    if (boundaryContexts.includes(parentContext)) {
        // Each boundary snippet has a "full" form (key position) and a "value-only" form (value position after "type:")
        const boundarySnippets = [
            { key: 'boundary_dirichlet',   caption: '[Snippet] Dirichlet',    valueOnly: 'dirichlet',
              doc: '<b>Snippet: Dirichlet Boundary</b><br>type: dirichlet + value: 0.0' },
            { key: 'boundary_neumann',     caption: '[Snippet] Neumann',      valueOnly: 'neumann',
              doc: '<b>Snippet: Neumann Boundary</b><br>type: neumann + value: 0.0' },
            { key: 'boundary_periodic',    caption: '[Snippet] Periodic',     valueOnly: 'periodic',
              doc: '<b>Snippet: Periodic Boundary</b><br>type: periodic + value: 0.0' },
            { key: 'boundary_antiperiodic',caption: '[Snippet] Anti-Periodic',valueOnly: 'periodic',
              doc: '<b>Snippet: Anti-Periodic Boundary</b><br>type: periodic + value: -1.0' },
            { key: 'boundary_robin',       caption: '[Snippet] Robin',        valueOnly: 'robin',
              doc: '<b>Snippet: Robin Boundary</b><br>type: robin + alpha/beta/gamma' },
        ];
        for (const bs of boundarySnippets) {
            if (!snippets[bs.key]) continue;
            if (isValuePosition && lineKey === 'type') {
                // User is typing the BC type value — suggest just the value word
                completions.push({
                    caption: bs.caption,
                    value: bs.valueOnly,
                    meta: 'value',
                    score: 1100,
                    docHTML: bs.doc
                });
            } else if (!isValuePosition) {
                // User is at a key position — insert the full "type: ...\nvalue: ..." snippet
                completions.push({
                    caption: bs.caption,
                    value: snippets[bs.key].snippet,
                    meta: 'snippet',
                    score: 1100,
                    docHTML: bs.doc
                });
            }
        }
    }

    // Add material template snippet (when inside a specific material under materials)
    if (grandparentContext === 'materials' && parentContext) {
        if (snippets.material_template) {
            completions.push({
                caption: '[Snippet] Material Template',
                value: snippets.material_template.snippet,
                meta: 'snippet',
                score: 1100,
                docHTML: '<b>Snippet: Material Definition</b><br>Creates full material definition with rgb, mu_r, jz, calc_force'
            });
        }
    }

    // Add transient template snippet (when parent is transient)
    if (parentContext === 'transient') {
        if (snippets.transient_template) {
            completions.push({
                caption: '[Snippet] Transient Template',
                value: snippets.transient_template.snippet,
                meta: 'snippet',
                score: 1100,
                docHTML: '<b>Snippet: Transient Analysis</b><br>Creates full transient configuration'
            });
        }
    }

    // The period of the iron loss (the block at the top of the file; that of a material holds coefficients)
    if (parentContext === 'iron_loss' && !grandparentContext && snippets.iron_loss_template) {
        completions.push({
            caption: '[Snippet] Iron Loss Template',
            value: snippets.iron_loss_template.snippet,
            meta: 'snippet',
            score: 1100,
            docHTML: '<b>Snippet: Iron Loss</b><br>The period of the field and its steps. The materials need iron_loss with c1, c2 and k too.'
        });
    }

    // Add domain decomposition template snippet (when parent is domain_decomposition)
    if (parentContext === 'domain_decomposition') {
        if (snippets.domain_decomposition_template) {
            completions.push({
                caption: '[Snippet] Domain Decomposition Template',
                value: snippets.domain_decomposition_template.snippet,
                meta: 'snippet',
                score: 1100,
                docHTML: '<b>Snippet: Domain Decomposition</b><br>Variable-resolution optimized Schwarz (polar, opt-in accuracy mode): keep the air gap fine, coarsen smooth radial bands'
            });
        }
    }
}

// ---- Library editor completer ----
// Creates a completer scoped to material library YAML files (material_presets structure).
export function createLibraryCompleter() {
    return {
        getCompletions: function(editor, session, pos, prefix, callback) {
            if (!AppState.yamlSchema) { callback(null, []); return; }
            const completions = [];
            const keywords = AppState.yamlSchema.keywords;

            // Value-position detection (same logic as main editor)
            const lineBeforeCursor = session.getLine(pos.row).substring(0, pos.column);
            const valuePositionMatch = lineBeforeCursor.match(/^\s*([\w-]+):\s+\S*$/);
            const isValuePosition = !!valuePositionMatch;
            const lineKey = valuePositionMatch ? valuePositionMatch[1] : null;

            const contextPath = getContextPath(editor, session, pos);
            const parentContext  = contextPath[contextPath.length - 1] || null;
            const grandparentContext = contextPath[contextPath.length - 2] || null;

            // Library YAML context rules:
            //   top level                     → suggest material_presets
            //   parent = material_presets      → user names presets freely (no key suggestions)
            //   grandparent = material_presets → inside a preset → suggest preset properties
            //   parent = magnetization         → inside magnetization block → suggest children
            let availableKeywords = [];
            if (!parentContext) {
                availableKeywords = ['material_presets'];
            } else if (grandparentContext === 'material_presets') {
                const presetsInfo = keywords['material_presets'];
                availableKeywords = presetsInfo && presetsInfo.childrenProperties
                    ? presetsInfo.childrenProperties
                    : ['mu_r', 'B-H', 'bh_type'];
            } else if (parentContext === 'magnetization') {
                const magInfo = keywords['magnetization'];
                availableKeywords = magInfo && magInfo.children ? magInfo.children : [];
            } else if (parentContext === 'iron_loss') {
                availableKeywords = OpenMagYaml.children(contextPath, AppState.yamlSchema, false) || [];
            }
            // parentContext === 'material_presets': user defines preset names → no key suggestions

            for (const kw of availableKeywords) {
                const info = parentContext === 'iron_loss' || kw === 'iron_loss' ? OpenMagYaml.info([...contextPath, kw], AppState.yamlSchema) : keywords[kw];
                if (!info) continue;

                if (!isValuePosition) {
                    completions.push({
                        caption: kw,
                        value: kw + ': ',
                        meta: info.type || 'keyword',
                        score: 1000,
                        docHTML: `<b>${kw}</b><br>${info.description || ''}<br><code>${info.example || ''}</code>`
                    });
                }

                if (info.values) {
                    info.values.forEach(val => {
                        if (isValuePosition && lineKey === kw) {
                            completions.push({ caption: val, value: val, meta: 'value', score: 900,
                                docHTML: `<b>${kw}: ${val}</b>` });
                        } else if (!isValuePosition) {
                            completions.push({ caption: `${kw}: ${val}`, value: `${kw}: ${val}`,
                                meta: 'value', score: 900 });
                        }
                    });
                }
            }

            addLibrarySnippets(completions, parentContext, grandparentContext, isValuePosition);
            callback(null, completions);
        }
    };
}

// Snippets for the library editor (material preset templates, magnetization patterns)
function addLibrarySnippets(completions, parentContext, grandparentContext, isValuePosition) {
    if (!AppState.yamlSchema || !AppState.yamlSchema.snippets || isValuePosition) return;
    const snippets = AppState.yamlSchema.snippets;

    if (!parentContext) {
        // Top level: offer a full library file template
        if (snippets.lib_file_template) {
            completions.push({
                caption: '[Template] Material Library',
                value: snippets.lib_file_template.snippet,
                meta: 'snippet',
                score: 1100,
                docHTML: '<b>Material Library Template</b><br>Creates a starter library with soft and magnet presets'
            });
        }
    } else if (grandparentContext === 'material_presets') {
        // Inside a specific preset: show preset-type snippets
        const presetSnippets = [
            { key: 'lib_preset_mur_const',      doc: 'Constant relative permeability' },
            { key: 'lib_preset_mur_formula',     doc: 'Variable μr as a formula of H (tinyexpr)' },
            { key: 'lib_preset_soft_table',      doc: 'Nonlinear B-H curve (measured data table)' },
            { key: 'lib_preset_soft_formula',    doc: 'Nonlinear B-H curve (continuous formula)' },
            { key: 'lib_preset_magnet_parallel', doc: 'Permanent magnet with parallel magnetization + Br' },
            { key: 'lib_preset_magnet_demag',    doc: 'Permanent magnet via B-H demagnetization curve' },
        ];
        for (const ps of presetSnippets) {
            if (!snippets[ps.key]) continue;
            completions.push({
                caption: `[Preset] ${snippets[ps.key].name}`,
                value: snippets[ps.key].snippet,
                meta: 'snippet',
                score: 1100,
                docHTML: `<b>${snippets[ps.key].name}</b><br>${ps.doc}`
            });
        }
    } else if (parentContext === 'magnetization') {
        // Inside magnetization block
        const magSnippets = [
            'magnetization_parallel', 'magnetization_radial', 'magnetization_tangential',
            'magnetization_halbach', 'magnetization_polar_anisotropy', 'magnetization_custom'
        ];
        for (const key of magSnippets) {
            if (!snippets[key]) continue;
            completions.push({
                caption: `[Snippet] ${snippets[key].name}`,
                value: snippets[key].snippet,
                meta: 'snippet',
                score: 1100,
                docHTML: `<b>${snippets[key].name}</b>`
            });
        }
    }
}
