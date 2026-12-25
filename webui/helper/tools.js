'use strict';
// The tools as the helper's model sees them: fewer than those for MCP clients, and without what a small model gets wrong.
// Revisions and idempotency keys are filled in here, and a configuration is changed by values at paths, not rewritten.
const crypto = require('node:crypto');
const path = require('node:path');
const z = require('zod');
const jsYaml = require('js-yaml');
const core = require('../public/workspace-core');
const assist = require('../public/yaml-intellisense');
const schema = require('../public/yaml-schema.json');
const { definitions, template } = require('../automation/tools');
const { machineTemplate, cadTemplate } = require('../automation/reference');
const { applyEdits, changes } = require('./edits');
const error = (code, message) => Object.assign(Error(message), { code });

const CONFIG = z.string().regex(/^configs\/[^/]+\.ya?ml$/).describe('configs/NAME.yaml');
const LIBRARY = z.string().regex(/^libraries\/[^/]+\.ya?ml$/).optional().describe('libraries/NAME.yaml, only when the configuration uses presets of a material library');
const STARTERS = ['cartesian', 'polar', 'fem', 'fem_polar', 'fem3d', 'fem3d_cad'];
const starter = kind => kind === 'fem3d' ? machineTemplate().content : kind === 'fem3d_cad' ? cadTemplate().content : template(kind);
// What the solvers define themselves in expressions; $rotor_angle only the 3D one.
const RUNTIME = ['step', 'H', 'A', 'N', 'dx', 'dy', 'dr', 'dtheta', 'pi', 'e', 'mu0'];
// Blocks that only a 3D configuration has: a part of one may come without dimension: 3.
const ONLY_3D = ['section', 'gap_band', 'section_mesh', 'stack', 'mesh_3d', 'solver_3d', 'torque'];
// Blocks that only a 2D configuration has: with one of them it is a 2D one that has a 3D block by mistake.
const ONLY_2D = ['coordinate_system', 'mesh', 'polar_domain', 'boundary_conditions', 'polar_boundary_conditions', 'nonlinear_solver'];
// Every path of the 2D keys, with NAME for what the user names: to tell where a misplaced key belongs.
const PATHS = (function paths(path = [], depth = 0) {
    if (depth > 5) return [];
    return (assist.children(path, schema, false) ?? ['NAME']).flatMap(key => { const at = [...path, ...(['flux_linkage', 'slides'].includes(path.at(-1)) ? [0] : []), key]; return [at, ...paths(at, depth + 1)]; });
})();
function placeOf(key) {
    const places = PATHS.filter(path => path.at(-1) === key || String(path.at(-1)).endsWith(`_${key}`)).map(path => path.join('.'));
    return places.length && places.length <= 4 ? places.join(' or ') : null;
}
const isMap = value => value !== null && typeof value === 'object' && !Array.isArray(value);
// Unlike the editor, which only warns, a key that does not exist is a problem here: it is what a model invents.
function problemsOf(content) {
    const { diagnostics, summary } = core.inspect(content, schema, jsYaml), problems = [];
    const document = summary ? jsYaml.load(content) : {}, three = summary?.engine === 'fem3d', part3d = !three && ONLY_3D.some(key => Object.hasOwn(document, key)) && !ONLY_2D.some(key => Object.hasOwn(document, key));
    // The 2D rules say nothing about a part of a 3D configuration.
    for (const { type, text } of part3d ? [] : diagnostics) {
        const [, path, rest] = /^(\S+): Unknown or misplaced key; (.*)$/s.exec(text) ?? [];
        if (path) { const place = placeOf(path.split('.').at(-1)); problems.push(ONLY_3D.includes(path) ? `${path}: only for 3D models; remove it with the value null` : place ? `${path}: there is no such key. Did you mean ${place}? Remove ${path} with the value null` : `${path}: there is no such key; ${rest}`); }
        else if (type === 'error') problems.push(text);
    }
    const known = new Set([...Object.keys(isMap(document.variables) ? document.variables : {}), ...RUNTIME, ...(three || part3d ? ['rotor_angle'] : [])]);
    const used = new Set([...JSON.stringify({ ...document, material_presets: null }).matchAll(/\$([A-Za-z_]\w*)/g)].map(match => match[1]));
    for (const name of used) if (!known.has(name)) problems.push(name === 'rotor_angle' ? '$rotor_angle exists only in 3D; in 2D use $step, the number of the step from 0' : `$${name} is used but not defined: set variables.${name}`);
    if (!three && !part3d) for (const block of ['nonlinear_solver', 'transient']) {
        if (isMap(document[block]) && !Object.hasOwn(document[block], 'enabled')) problems.push(`${block}.enabled is not set, so ${block} has no effect: set it to true, or to false when that is wanted`);
    }
    return { three, part3d, problems };
}
// "\"$J*2\"" is an expression in one pair of quotes too many.
// Values that no checker refuses, but that nearly always come from a wrong unit or a circle calculated by heart.
function doubtsOf(edits) {
    const doubts = [], look = (path, value) => {
        if (isMap(value)) { for (const [key, entry] of Object.entries(value)) look(`${path}.${key}`, entry); return; }
        const key = path.split('.').at(-1), number = typeof value === 'number' ? value : typeof value === 'string' && value.trim() && Number.isFinite(Number(value)) ? Number(value) : null;
        if (key === 'theta_range' && number > 0) {
            const degrees = number * 180 / Math.PI, near = x => Math.abs(x - Math.round(x)) < .01;
            if (!near(degrees) && !near(360 / degrees)) doubts.push(`${path}: ${value} rad is ${degrees.toFixed(2)} degrees. Is that what the user wants? Write an expression: "2*pi" for the full circle, "2*pi/8" for one of 8 poles, "30*pi/180" for 30 degrees`);
        }
        if (key === 'jz' && number && Math.abs(number) < 1) doubts.push(`${path}: jz is in A/m^2, so ${value} is next to nothing. 1 A/mm^2 is 1.0e6 A/m^2`);
        if (/\.magnetization\.angle$/.test(path) && typeof value === 'string' && /\bpi\b/.test(value)) doubts.push(`${path}: this angle is in degrees, not in radians`);
    };
    for (const { path, value } of edits) look(path, value);
    return doubts;
}
const unquoted = value => typeof value === 'string' ? value.replace(/^\s*(["'])([^"']*)\1\s*$/, '$2') : value;
// The file as it is now, or null.
async function current(call, id) {
    try { return await call('files_stat', { id }); } catch (e) { if (['NOT_FOUND', 'ENOENT'].includes(e.code)) return null; throw e; }
}
// An analysis takes the saved file: what the user sees in the editor, or approves in a draft, may be something else.
function sameAsSeen({ conversation: { editor, draft, origin } }, id) {
    if (!editor || id !== `configs/${editor.name}`) return;
    // The proposal may be of an earlier message: it waits until the user applies or refuses it.
    if (origin && draft !== origin.yaml) throw error('NOT_SAVED', `The change of ${id} is only proposed. The user has to apply and save it, or refuse it, first; then they can ask for this again`);
    if (!editor.saved) throw error('NOT_SAVED', `${id} has changes in the editor that are not saved. The user has to save it first; then they can ask for this again`);
}
// Without its image a 2D analysis would fail only after the approval.
async function imageNeeded(call, id) {
    let document;
    // The greatest size that an analysis takes; what is larger, or no YAML, it refuses by itself.
    try { document = jsYaml.load((await call('files_read', { id, offset: 0, length: 512 * 1024, text: true })).content); } catch { return; }
    if (isMap(document) && document.dimension !== 3) throw error('INVALID_INPUT', `${id} is a 2D configuration and needs image. files_list with the category images shows what there is; when there are several, ask the user which one`);
}
// The whole text: a part of it may be a configuration too, without what comes behind.
async function wholeText(call, id) {
    const { content, nextOffset } = await call('files_read', { id, offset: 0, length: 100 * 1024, text: true });
    if (nextOffset) throw error('LIMIT_EXCEEDED', `${id} is larger than 100 KiB, the most that can be changed here`);
    return content;
}
const versioned = async (call, id) => { const file = await current(call, id); if (!file) throw error('NOT_FOUND', `There is no ${id}; files_list shows what there is`); return { id, revision: file.revision }; };

// shape: the fields of the input, or a function of {conversation, turn} that gives them.
// own: a tool of the helper itself, which changes the draft. needsDraft: it works with the draft as it is then. prepare: the input of the underlying tool (as) from the model's; what it returns is what
// the user approves. fit: makes a long result shorter. permission: as in policy.js; a function when it depends on the prepared input.
const plain = (name, extra = {}) => { const [, permission, description, shape] = definitions.find(([tool]) => tool === name); return { name, as: name, permission, description, shape, ...extra }; };
const MANUAL = 6000;
const { model: EXAMPLE } = machineTemplate();
const TOOLS = [
    // All jobs would push the solvers, which come last, out of what the model gets to read; analysis_list has them.
    plain('workspace_status', { fit: ({ jobs, ...rest }) => ({ ...rest, jobsTotal: jobs.length, jobs: jobs.slice(0, 5) }) }), plain('files_list'),
    { name: 'files_read', as: 'files_read', permission: 'read', description: 'Read a text file of the workspace: a configuration, a description, a log.', shape: { id: z.string().min(1).max(1024), offset: z.number().int().min(0).default(0) }, prepare: ({ id, offset }) => ({ id, offset, length: 6000, text: true }) },
    // The server sends longer parts than the model gets to read; the rest must stay reachable.
    plain('config_reference', { fit: (data, { offset = 0 }) => data.content?.length > MANUAL ? { ...data, content: data.content.slice(0, MANUAL), nextOffset: offset + MANUAL } : data }), plain('image_info'),
    {
        name: 'yaml_draft', permission: 'read', own: true,
        description: 'Write or change a configuration as a draft, without saving it. edits set values at paths from the top of the file, for example {"path": "materials.iron", "value": {"rgb": [128, 128, 128], "mu_r": 2000}} or {"path": "transient.slides.0.angle_deg", "value": 2}; the value null removes what is there, and a mapping keeps the keys that it does not name. A value may be an expression: write "pi/3" for 60 degrees in radians, do not calculate it. Give all edits in one call. The answer has the problems: correct them with another call, which changes the same draft.',
        // A choice that the conversation has already made is not offered: a small model starts from nothing although the user
        // gave a configuration. The YAML of a message or of the editor is changed, or the draft of it that still waits; any
        // other draft may be, or the work begins anew.
        shape: ({ conversation, turn }) => ({
            ...(turn.given ? {} : {
                start: z.enum([...(conversation.draft === undefined ? [] : ['draft']), 'empty', 'file', ...STARTERS.filter(name => turn.three || !name.startsWith('fem3d'))]).describe(`${conversation.draft === undefined ? '' : 'draft: the draft so far; '}empty: only when the user wants to see a part of a configuration, not a whole one; file: a saved one, named in file; or a complete small example to change: ` +
                    `cartesian, polar (2D, finite differences), fem, fem_polar (2D, finite elements)${turn.three ? ', fem3d (3D machine from a section), fem3d_cad (3D from a CAD file)' : ''}`),
                file: z.string().max(200).optional().describe('configs/NAME.yaml, only with start: file')
            }),
            edits: z.array(z.object({ path: z.string().min(1).max(500), value: z.any() }).strict()).min(1).max(100)
        }),
        async run({ start = 'draft', file, edits }, { call, conversation, turn, check3d }) {
            const missing = edits.find(edit => edit.value === undefined);
            if (missing) throw error('INVALID_INPUT', `${missing.path} has no value`);
            // What was begun in this turn goes on, whatever start says.
            const from = turn.given || turn.drafted ? 'draft' : start;
            if (from === 'file' && !CONFIG.safeParse(file).success) throw error('INVALID_INPUT', 'file names the configuration to start from, configs/NAME.yaml');
            const before = from === 'draft' ? conversation.draft : from === 'empty' ? '' : STARTERS.includes(from) ? starter(from) : await wholeText(call, file);
            const values = edits.map(({ path, value }) => ({ path, value: unquoted(value) })), absent = [];
            const content = applyEdits(before, { edits: values.filter(({ value }) => value !== null), drop: values.filter(({ value }) => value === null).map(({ path }) => path), absent });
            const { three, part3d, problems } = problemsOf(content);
            conversation.draft = content;
            conversation.saved = false;
            conversation.shown = true;
            if (from !== 'draft') conversation.origin = null;
            turn.drafted = true;
            const solver = three && !problems.length && check3d ? await check3d(content, conversation.user) : [];
            const missing3d = [];
            for (const { id } of three ? core.inspect(content, schema, jsYaml).summary.modelFiles : []) if (!await current(call, id).catch(() => true)) missing3d.push(`${id} is not in the workspace${id === EXAMPLE.id ? '; example_section_save stores it' : ': the user has to add it'}`);
            // The model knows what it wrote; it gets the text only when it has not seen the rest.
            return { problems: [...problems, ...solver, ...doubtsOf(values)], ...(absent.length ? { notThere: `Nothing was removed at ${absent.join(', ')}: there is no such key` } : {}), ...(part3d ? { note: `${ONLY_3D.filter(key => new RegExp(`^${key}:`, 'm').test(content)).join(', ')}: only for 3D models. For a 2D model remove them and set coordinate_system, mesh and materials` } : {}), ...(missing3d.length ? { files: missing3d } : {}), ...(from === 'draft' || from === 'empty' ? {} : { yaml: content }), shown: conversation.origin ? 'The user sees the change and decides about it. Do not write it again.' : 'The user sees the whole draft, with a button that saves it. Do not write it again.' };
        }
    },
    {
        name: 'yaml_save', as: 'yaml_write', permission: input => input.expectedRevision === null ? 'edit' : 'replace', offered: 'edit', needsDraft: true,
        description: 'Save the draft as configs/NAME.yaml. The user is asked first.', shape: { id: CONFIG },
        async prepare({ id }, { call, conversation, turn, emit }) {
            if (!conversation.draft) throw error('INVALID_INPUT', 'There is no draft to save; write it with yaml_draft');
            // The file in the editor is saved there, together with what the user has written since.
            if (conversation.origin && id === `configs/${conversation.origin.name}`) {
                emit(proposal(conversation, true));
                turn.handed = true;
                return { answer: 'Not saved yet: the user sees the change and decides.' };
            }
            return { id, content: conversation.draft, expectedRevision: (await current(call, id))?.revision ?? null };
        }
    },
    {
        name: 'example_section_save', as: 'model_write', permission: input => input.expectedRevision === null ? 'edit' : 'replace', offered: 'edit',
        description: `Store ${EXAMPLE.id}, the cross-section that the starter fem3d names. Needed once before such a configuration is checked or run. The user is asked first.`, shape: {},
        async prepare(_, { call }) {
            if (await current(call, EXAMPLE.id)) throw error('EXISTS', `${EXAMPLE.id} is already there; nothing is to be done`);
            return { ...EXAMPLE, expectedRevision: null };
        }
    },
    plain('model_inspect', { permission: 'check' }),
    {
        name: 'analysis_check', as: 'analysis_check', permission: 'check', description: 'Let the 3D solver check a saved 3D configuration (dimension: 3) and its model files, without a run.',
        shape: { config: CONFIG, library: LIBRARY }, prepare: async ({ config, library }, { call, ...context }) => (sameAsSeen(context, config), { config: await versioned(call, config), ...(library ? { library: await versioned(call, library) } : {}) })
    },
    {
        name: 'analysis_start', as: 'analysis_start', permission: 'run',
        description: 'Start an analysis of a saved configuration. A 2D analysis needs image; a 3D one (dimension: 3) takes none. mesh_only: true builds and checks the 3D mesh without solving. The user is asked first.',
        shape: { config: CONFIG, image: z.string().regex(/^images\/.+$/).optional().describe('images/NAME.png, for 2D'), library: LIBRARY, mesh_only: z.boolean().optional() },
        prepare: async ({ config, image, library, mesh_only: meshOnly }, { call, ...context }) => (sameAsSeen(context, config), { config: await versioned(call, config), ...(image ? {} : await imageNeeded(call, config)), ...(image ? { image: await versioned(call, image) } : {}), ...(library ? { library: await versioned(call, library) } : {}), ...(meshOnly ? { meshOnly: true } : {}), idempotencyKey: crypto.randomUUID() })
    },
    plain('analysis_list'), plain('analysis_get'), plain('analysis_cancel'), plain('analysis_resume'),
    plain('result_summary'), plain('results_table'), plain('result_field3d_slice'), plain('result_field3d_sample'),
    { name: 'files_rename', as: 'files_rename', permission: 'edit', description: 'Rename a file or a result within its folder. The user is asked first.', shape: { id: z.string().min(1).max(1024), targetId: z.string().min(1).max(1024) }, prepare: async ({ id, targetId }, { call }) => {
        // Without its extension a file is in no list any more; a result is a folder and has none.
        if (!/^results\/[^/]+$/.test(id) && path.posix.extname(id).toLowerCase() !== path.posix.extname(targetId).toLowerCase()) throw error('INVALID_INPUT', `Keep the extension ${path.posix.extname(id)} in targetId`);
        return { ...await versioned(call, id), targetId };
    } },
    { name: 'files_delete', as: 'files_delete', permission: 'delete', description: 'Delete one file or result for ever. The user is asked first. Give the exact name; never guess it.', shape: { id: z.string().min(1).max(1024) }, prepare: ({ id }, { call }) => versioned(call, id) }
];
// What a request is about decides which tools the model gets: with all of them at hand, a small model writes a configuration
// as text instead of calling yaml_draft. A question gets none.
const TASKS = Object.freeze({
    question: [],
    configuration: ['yaml_draft', 'yaml_save', 'example_section_save', 'files_list', 'files_read', 'image_info', 'model_inspect', 'analysis_check', 'analysis_start'],
    operation: TOOLS.map(({ name }) => name)
});
// What the policy lets the model see.
const offered = (policy, task = 'operation') => TOOLS.filter(tool => TASKS[task].includes(tool.name) && policy.mode(tool.offered ?? tool.permission) !== 'off');
// A block of a message that can be changed as a configuration. Without the word yaml it may be a log or a command.
function isConfiguration(content, named) {
    let value;
    try { value = jsYaml.load(content); } catch { return false; }
    return isMap(value) && (named || Object.keys(value).every(key => /^[a-z]\w*$/.test(key)));
}
// The YAML in a message, the longest block: changes start from it.
const yamlIn = text => [...text.matchAll(/```(ya?ml)?[ \t]*\r?\n([\s\S]*?)```/gi)].filter(([, named, content]) => isConfiguration(content, named)).map(match => match[2]).sort((a, b) => b.length - a.length)[0];
// The event with a draft. name: the file in the editor that it changes, with the changed lines; null: a configuration of its
// own. save: the user asked for it to be saved, too.
const proposal = ({ draft, origin }, save = false) => ({ type: 'draft', yaml: draft, name: origin?.name ?? null, ...(origin ? { changes: changes(origin.yaml, draft) } : {}), save });
module.exports = { TOOLS, TASKS, offered, problemsOf, proposal, yamlIn };
