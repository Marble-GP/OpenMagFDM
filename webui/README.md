# OpenMagFDM WebUI v2.0.0

The browser editor, image preprocessor, analysis manager and result viewer for
the OpenMagFDM 2D and 3D solvers. The packaged executable embeds Node.js 24.22.1.
For a source checkout, use the version in [`.node-version`](../.node-version).

## Start

```bash
cd webui
npm ci
npm start
```

Open `http://localhost:3000`. With a terminal attached, the server opens the
resident `OpenMagFDM>` console. Enter `help`, `menu`, `configure` or `status`.
Use `--no-console` for service operation. The standalone package starts with
`webui-server.exe` on Windows or `./webui-server` on Linux/macOS.
Install the C++ solver and its native dependencies separately when using the
WebUI-only archive.

## Manuals

- [CLI commands and startup arguments](../docs/CLI.md)
- [REST API: authentication, revisions, jobs, results, images and backups](../docs/REST_API.md)
- [Server operation, sharing, storage and upgrades](../docs/OPERATIONS.md)
- [MCP HTTP/stdio setup](../docs/MCP_INTEGRATION.md)
- [YAML configuration](../docs/CONFIGURATION.md)
- [Documentation index](../docs/README.md)
- [Historical investigations and acceptance records](../docs/archive/README.md)

Account, owner, file-limit and parallel-analysis changes entered in the resident
console apply while the server runs. Storage and network changes use `stop`, settings, `start`.
Browser reloads and MCP disconnects do not cancel durable analysis jobs.
Existing one-shot administration commands remain available.

## Structure of the browser code

The UI is one HTML document (`public/index.html`) with one URL per page. The
server returns it for every path in `automation/pages.js`; `public/js/router.js`
shows the page of the current URL. The scripts are ES modules without a build
step:

| Path in `public/js/` | Contents |
|---|---|
| `main.js`, `router.js` | start, navigation, loading of pages |
| `core/` | shared state, session, small helpers, on-demand libraries |
| `shell/` | parts seen on every page: header context, state of the jobs, result list, MCP activity |
| `pages/` | one entry per page: `handlers`, `init()` (first visit), `enter()` (every visit) |
| `fem3d/` | what the 3D parts of several pages share |
| `config/`, `run/`, `jobs/`, `results/`, `plots/`, `files/` | the features of the pages |
| `helper/` | the panel of the assistant, loaded when it is first shown |
| `view3d/` | the page 3D View: `page.js` (controls), `loading.js` (the notice while it reads), `viewer.js`, `renderer.js` (WebGL 2), `camera.js`; `worker.js` with `mesh.js` and `stl.js` does the geometry in a module worker |

- A page is imported on its first visit. Code of another page is reached with
  `await switchTab(...)` or `ensurePage(...)` and a dynamic `import()`, not with a
  static import.
- A function called by an inline event handler must be listed in `handlers` of its
  page (or in `main.js` when several pages use it).
- Vendored libraries and the classic scripts shared with Node or the workers are
  loaded through `loadLibraries()` in `core/libraries.js`.

`tests/ui_modules.test.js` checks these rules. Unit tests run single functions with
stubs through `tests/helpers/ui-source.cjs`. With Chrome and Edge installed,
`tests/browser_release_smoke.cjs` drives the real pages and
`tests/browser_3d_smoke.cjs` 3D analyses and their view with the real `MagFEM3D`.
`tests/browser_helper_smoke.cjs` talks to the assistant with a stand-in for the
language model service.

The colours and sizes of all pages are variables in `public/theme.css`, those of the
YAML editors in `public/editor.css`.

## Assistant

The server's part is in `helper/`: `service.js` (starts and stops the models),
`agent.js` with `tools.js` (the conversation), `policy.js` (approvals),
`retrieval.js` with `faq.yaml` (search in the manuals), `external.js` (a service) and
`catalog.json` (models, pinned by revision and SHA-256). `../tools/helper/README.md`
tells how to measure a language model with it.

## Development checks

```bash
npm test
npm audit --audit-level=moderate
node tests/image_api_smoke.cjs
node tests/server_console_smoke.cjs
node tests/server_console_pty.cjs
node tools/build-mcp-package.cjs
```

The CI additionally tests packaged HTTP, MCP stdio, image handling and actual
terminal input on Windows, Linux and macOS. The PTY harness uses the development
dependency `node-pty`; on Linux it requires a native build toolchain.
Runtime prompt widgets use Inquirer; command editing uses Node's `readline`.

Keep `public/yaml-schema.json`, templates, sample YAML and the configuration
manual synchronized. Preserve workspace ownership, revision preconditions,
frozen job inputs and active-result protection when changing an API.
User data under `configs/`, `uploads/`, `user-libs/` and results directories must
not be committed or unintentionally packaged.
