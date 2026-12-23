// Classic scripts (vendored libraries and the helpers shared with Node and the workers).
// A page loads the ones it needs; each file is loaded once.
const libraries = {
    ace: ['/vendor/ace/ace.js', '/vendor/ace/ext-language_tools.js'],
    jsyaml: ['/vendor/js-yaml.min.js'],
    plotly: ['/vendor/plotly.js'],
    gridstack: ['/vendor/gridstack-all.js'],
    geotiff: ['/lib/geotiff.js'],
    // workspace-core.js picks up the editor checks when it is evaluated.
    workspaceCore: ['/yaml-intellisense.js', '/workspace-core.js'],
    colorThemes: ['/color-themes.js'],
    fluxFilter: ['/flux-filter.js'],
};
const scripts = new Map();

function loadScript(src) {
    if (!scripts.has(src)) scripts.set(src, new Promise((resolve, reject) => {
        const script = document.createElement('script');
        script.src = src;
        script.onload = () => resolve();
        script.onerror = () => {
            // A later visit may try again.
            scripts.delete(src);
            script.remove();
            reject(new Error(`could not load ${src}`));
        };
        document.head.append(script);
    }));
    return scripts.get(src);
}

export async function loadLibraries(...names) {
    await Promise.all(names.map(async name => {
        // Files of one library build on each other.
        for (const src of libraries[name]) await loadScript(src);
    }));
}
