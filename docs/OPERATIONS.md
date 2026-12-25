# Server operations

The release baseline is v1.8.0.
See [CLI](CLI.md), [REST API](REST_API.md) and [MCP](MCP_INTEGRATION.md).

## Installation and startup

Use the Windows installer or install the solver and WebUI archives together.
The packaged WebUI embeds Node; source installations use Node.js 24.22.1.
WebUI-only archives do not include the C++ solver. Retain its runtime libraries.
The Windows solver needs AVX2. The Linux solver targets x86_64, the macOS solver
arm64. The current macOS WebUI is Intel x64 and needs Rosetta 2 on Apple Silicon.

A terminal startup opens `OpenMagFDM>`. Try `help`, `menu` or `configure`.
Default address: `http://localhost:3000`. Use `--no-console` for a service.
Solver lookup prioritizes `SOLVER_PATH`, the saved Help & Integrations setting,
then standard layouts. Restart after changing a saved path. Check `/api/health`
and `/api/solver/info` for diagnostics.

## Local mode and shared HTTPS

Local mode is loopback-only HTTP without WebUI login. MCP administration uses
separate browser pairing. Shared mode targets LAN/VPN use, requires HTTPS and
requires login even from localhost. Create accounts and assign existing workspaces:

```text
users create admin --admin
users create alice
workspaces list
workspaces assign user_example alice
stop
network shared --cert "C:\certs\server.pem" --key "C:\certs\server-key.pem" --host 0.0.0.0
start
```

Ordinary sessions expire after eight idle hours or 24 hours total. Explicitly
choosing Remember this device allows up to 30 days. Signing out, password changes
and account disabling invalidate sessions. Regular users access assigned
workspaces; administrators access all. Unassigned workspaces are not exposed
to regular users. Disabling retains data and running analyses while blocking
new operations and queued starts. Supply TLS certificates and client trust.

MCP remains local. Its shared HTTPS management UI has limitations: create
profiles and save client settings while operating locally before switching to
shared mode. Ownership and enabled-account checks still apply.

## Data and metadata

| Content | Location |
|---|---|
| Configuration YAML | `<workspaceRoot>/configs/<workspace>/` |
| Input images | `<workspaceRoot>/uploads/<workspace>/` |
| Material libraries | `<workspaceRoot>/user-libs/<workspace>/` |
| Results | `<workspaceRoot>/outputs/<workspace>/`, unless separately overridden |
| Accounts, ownership, sessions, settings, job ledger and MCP profiles | OS-private directory keyed by application installation path |

The workspace root defaults to the application directory. v1.7.3 can
configure or migrate all workspace categories.
`storage show` reports resolved paths. Private server state is stored under
`%LOCALAPPDATA%/OpenMagFDM/automation/<installation-path-hash>/` on Windows, or
`~/.local/share/OpenMagFDM/automation/<installation-path-hash>/` on Linux/macOS.
Changing the application path changes that lookup. Changing workspace storage
does not change account or MCP identity. Data ZIPs exclude credentials/sessions.

The server **does store JSON locally**. Its `jobs.json` is a durable job ledger,
not a filesystem index or browser cache. Queue recovery, idempotency and
recorded completion/convergence use that ledger. Workspace/result lists scan
actual directories. External moves/deletions can leave finished records pointing
to absent results; history does not prove a result still exists. The current
ledger retains up to 10,000 records and refuses new submissions when full.

New runs freeze the accepted image, effective YAML, material/reference files,
hashes and solver version. Failed input saving prevents launch. Original edits
do not change queued inputs. Optional step-level `InputImg` differs from the
initial image. `conditions.json` holds analysis/rendering conditions;
`run-inputs.json` records provenance once per result, not once per field file.
Legacy results remain readable; missing inputs are reported.

## Jobs and shutdown

Reload, tab close, logout and MCP disconnect do not cancel jobs. Reconnect to
restore controls. Default concurrency is two overall and one per workspace; see
[Parallel analyses](#parallel-analyses).
Retry submissions with the same idempotency key. On server restart, running
jobs become `interrupted`, queued jobs become `held`. Use `jobs resume <workspace>`;
interrupted calculations do not continue automatically. Normal stop/exit
refuses active work; `--force` terminates it. EOF, OS shutdown, supervisor loss
and a closed terminal or SSH session stop the server and solvers. Current source normally shows unfinished jobs;
`jobs list --all` includes history.

## Deletion failures

Operation status `complete` means targets were attempted, not all deleted.
Inspect each result's `success`, `code` and `error`. Current source keeps
failure details after list refresh and retains failed selections. `EACCES`
indicates permissions; `EPERM` can mean permissions or a file held open;
`EBUSY` means in use. `BUSY` protects active/queued results; `REVISION_CONFLICT`
means a target changed after inspection. Check permissions, close external
viewers and refresh metadata before retrying. Query the operation ID after a
timeout. Large-result metadata/deletion is now independent of the 10,000-entry
transfer budget; backup limits remain in effect.

Deletion progress is kept in server memory. Current source writes the private
operation journal only at acceptance and completion. After a server restart,
an unfinished operation is marked interrupted: some targets may already be
removed, so refresh actual files before retrying. It does not replay deletion.

## Upgrades and relocation

1. Inspect jobs; finish or cancel active work.
2. Export required data and separately back up OS-private administration state.
3. Use `exit`, then replace binaries, public assets and manuals.
4. Preserve input/result directories and private state.
5. Start; check `status`, `storage show`, `limits show`, old results and login/MCP.
6. Resume only the intended held jobs.

The v1.7.1 to v1.7.2 upgrade needs no 2D YAML/result conversion. Use the resident
console for live administration. To change settings without moving data, use
`stop`, `storage set-workspace-root <absolute-path>`, then `start`.
For verified copying use `storage migrate-workspaces <absolute-empty-path>`.
It includes separately stored results, then clears that override. Originals
remain. v1.7.2 provides
`set-results-root` and `migrate-results` for results only. Migration rejects
overlap/nonempty targets. Verification failure retains settings and source data;
partial destination copies remain for inspection.

## Parallel analyses

How many solver processes run at the same time is a server setting: on the Jobs
page under "Analyses at the same time", or in the console:

```text
solver show
solver set-max-processes 4
solver set-max-per-workspace 2
solver set-threads 6
```

| Setting | Default | Meaning |
|---|---|---|
| `maxProcesses` | 2 | solver processes on this computer (1 to 64) |
| `maxPerWorkspace` | 1; all of `maxProcesses` once that is set in local mode | solver processes of one workspace |
| `threads` | the solver's own (all cores, or the YAML) | OpenMP threads given to each solver process |

A change applies at once: running analyses go on, and the queue uses the new
limit. In shared mode only administrators change it. The values are kept as
`solver` in the private `server-settings.json`. An environment variable of the
next section takes precedence, and `solver show` names it. More processes than
`cores / threads` slow each other down, and each needs its own memory.

Checking a 3D configuration and reading a 3D model do not wait for analyses: they
have two processes of their own beside `maxProcesses`, one per workspace. Further
ones wait for their turn, and go when their page is closed.

## Size of 3D analyses and the 3D View

These limits are set in the console (also under `configure`) or, with the server
stopped, on the command line. They apply at once to what starts afterwards:

```text
solver set-max-memory-gb 32
solver set-max-elements 5000000
view3d show
view3d set-max-elements 20000000
view3d set-cache-mib 4096
view3d clear-cache
```

| Setting | Default | Meaning |
|---|---|---|
| `solver` `maxMemoryGb` | none | upper memory estimate of one 3D analysis [GB] |
| `solver` `maxElements` | none | prisms or tetrahedra of one 3D analysis |
| `view3d` `maxElements` | 8388608 | elements of a mesh, or triangles of a model, that the 3D View shows (1000 to 67108864) |
| `view3d` `cacheMib` | 1024 | room for the surfaces of CAD models [MiB]; 0 keeps none |

A 3D analysis above a `solver` limit stops with `FEM3D_TOO_LARGE` before it
solves, even when its YAML has a higher `solver_3d.memory_limit_gb` or 0. With
*Mesh only* it gives a warning. Element sizes that ask for a mesh far above a
limit stop the analysis before Gmsh meshes the model, also with *Mesh only*; a
mesh near the limit is counted once it is made. Gmsh's own memory is held to
`maxMemoryGb` on Windows and Linux (macOS has no such limit). The limits count per
analysis: the memory in use can reach `maxProcesses` times `maxMemoryGb`, and
that of two queries more (previous section). They do not apply to the 2D solvers,
whose FEM mesh has `max_nodes` in the YAML.

A mesh in the 3D View also needs memory in the browser: with a higher limit a
large one can end there with an error.

Gmsh meshes the surfaces of a CAD model (STEP, IGES, BREP) for the 3D View once.
They are kept as `model-cache` in the private server folder, for the contents of
the file: a changed or replaced file, another solver or another Gmsh is meshed
again. When the room is full, those not used for the longest time go, and any
after 30 days without use. A deleted model may stay there until then;
`view3d clear-cache` removes everything.

## Assistant

The assistant is a conversation with a language model at the right edge of
every page. × closes it, and the Assistant strip along the right edge of the
window opens it again. It answers questions from these manuals, writes and
changes YAML configurations, and works with the files, analyses and results of
the workspace.
Its answers can be wrong; the sections of the manuals that it was given are named
below each answer.

It is off until an administrator (in local mode: anybody at this computer) turns
it on in the WebUI or with `helper enable`. Then the administrator chooses where
the model runs:

- **On the computer of the server** (the default). Questions and files are not
  sent to other services.
- **At a service**, for a computer without a suitable graphics processor. The line
  above the message field always names where messages go.

A change of the place ends the conversations: what was said to one is not told to
the other.

### A model on this computer

The WebUI offers the downloads, which need the Internet once: first llama.cpp,
which finds out what the computer can do, then the model.

| Part | Source | Size |
|---|---|---|
| llama.cpp, which runs the models | github.com/ggml-org | 31 MB |
| EmbeddingGemma 2, for the search in the manuals | huggingface.co/ggml-org | 0.3 GB |
| One of: Gemma 4 E4B (recommended) | huggingface.co/google | 5.2 GB |
| Gemma 4 E2B (quicker but more often wrong) | huggingface.co/google | 3.3 GB |
| Gemma 4 12B, 26B A4B or 31B | huggingface.co/google | 7.0, 14.4 or 17.7 GB |

The list of models tells for each whether it suits the computer and how it did in
a test with OpenMagFDM. "Add another model" takes any model for conversations in
the GGUF format, by the name of its repository at Hugging Face. Add only those of
publishers you trust; nobody has tested them with OpenMagFDM.

Every file is fixed by its version and checked by SHA-256. An interrupted
download continues where it stopped. The files are kept outside the program
folder, in `OpenMagFDM/helper` below the local application data of the server's
account, so a new version of OpenMagFDM finds them again; `helper set-folder`
chooses another place. llama.cpp is downloaded only on Windows x64. On other
systems install `llama-server` and give its path with `helper set-runtime`.

A model needs its size and 1.5 GB of free memory while it is loaded: E4B about
7 GB, E2B about 5 GB. It is loaded with the first message and leaves the memory
after 5 minutes without one (`helper set-idle-minutes`).

The assistant writes one answer at a time for the whole server, wherever its model
runs.

### A model at a service

Any service with the OpenAI-compatible chat API can be used: a provider where you
have an account, or a model server in your own network such as Ollama, LM Studio
or `llama-server`. Under Settings enter

1. the address of the API, which often ends in `/v1`. Outside of the own network
   only `https://` is accepted.
2. the API key, unless the server in your network needs none.
3. the name of the model. "Check connection" lists the names, and with a name it
   sends one short message to find out whether the model answers and can use the
   tools of the assistant. Without them questions work, but changing files and
   running analyses do not.

The service receives the messages, the configuration in the editor when a message
is about it, sections of the manuals, and what the assistant reads for an answer:
lists of files, configurations, jobs, numbers from results, and the name of the
workspace. It does not receive pictures, passwords, or files that the assistant
does not open. What the service does with the data, and what it costs, is between
you and the service. All users of the server work with the account of this key.

The key is kept in `helper-service.json` in the private server folder and is not
shown again, neither in the WebUI nor on the console. It is sent only to the
address that it was entered for: with another address enter it again. "Remove the
service" or `helper remove-service` deletes it.

A limit of 500,000 tokens a day for the whole server protects against surprises;
under Settings or with `helper set-daily-tokens` it is changed, 0 removes it. The
numbers are those of the service, and an estimate where it tells none. Set a
limit at the service too: only that one is binding for your bill.

The search in the manuals stays on the computer of the server. It works without a
download, but then finds only the same words. With the search model (0.3 GB with
llama.cpp, 1 GB of memory) it finds more, above all for questions in Japanese.

### Graphics processor

The assistant uses a graphics processor with Vulkan of NVIDIA, AMD or Intel.
Without one the processor does the work, and an answer takes minutes. An
administrator sees under Settings which devices are ready. For one that is in the
computer but cannot be used, it tells the reason (no driver, a fault, disabled in
Windows, or a driver without Vulkan) and the steps, with a link to the driver page
of its maker. OpenMagFDM never installs a driver itself. After the installation
restart the computer and choose "Check again". On systems other than Windows only
the usable devices are listed.

### What the assistant may do

- It reads the configuration in the editor, with changes that are not saved, when
  a message is about it. The line below the message names the file.
- It never writes into the editor by itself. A change is shown as the lines
  before and after, with Apply, Apply and save, and Refuse; one Undo takes an
  applied change back. A new configuration is shown whole and saved under a name
  of your choice.
- Reading and checking files happens at once. Saving, renaming, starting, stopping
  and resuming wait for Approve on the page, which shows what will be done. A
  request is valid for 10 minutes and carried out once.
- An analysis runs with the saved file. The assistant does not start one while the
  editor has changes of that file that are not saved. A 2D analysis also needs an
  input image of the workspace: name it in the message.
- It cannot delete files or replace existing ones.
- It works only in the user's workspace. Its operations are in the activity list
  as `Helper`.

Conversations are kept in memory only: the last five of a workspace, for two
hours without use, and until the server stops.

## Environment and resources

Set environment variables before startup; the console passes them to its server.

| Variable | Default / meaning |
|---|---|
| `PORT` | 3000; WebUI/REST port |
| `SOLVER_PATH` | Absolute solver override |
| `SOLVER3D_PATH` | Absolute path of the experimental 3D solver `MagFEM3D` (else next to the solver, or in `build` / `build_3d`) |
| `MAX_SOLVER_PROCESSES` | Solver process cap; overrides `maxProcesses` |
| `MAX_CONCURRENT_JOBS` | Job concurrency cap; overrides `maxProcesses` for queued jobs |
| `MAX_CONCURRENT_JOBS_PER_USER` | Per-workspace cap; overrides `maxPerWorkspace` |
| `MAX_SOLVER_START_OPERATIONS` | the solver process cap; preparation cap |
| `MAX_SOLVER_START_OPERATIONS_PER_USER` | 1; per-workspace preparation cap |
| `MAX_JOB_RECORDS` | 200; temporary in-memory backend history cap |
| `MAX_JOB_LOG_LINES` / `MAX_JOB_LOG_CHARS` | 500 / 262144; bounded job logs |
| `JOB_TTL_MS` | 86400000; in-memory finished-history retention |
| `OMP_NUM_THREADS` | Solver OpenMP threads; overrides `threads` |
| `OMFDM_MAX_MEMORY_GB` / `OMFDM_MAX_ELEMENTS` | Limits of a 3D analysis; override `maxMemoryGb` / `maxElements` of `solver` |
| `OMFDM_VIEW3D_MAX_ELEMENTS` / `OMFDM_MODEL_CACHE_MIB` | Limits of the 3D View; override `maxElements` / `cacheMib` of `view3d` |

The durable ledger and temporary backend history are different stores.
`JOB_TTL_MS` does not expire durable jobs. Inputs/configurations are not deleted
solely by age. Quotas use `configure`/`limits`. Measure peak memory before
increasing concurrency. Historical investigations are in [Archive](archive/README.md).
