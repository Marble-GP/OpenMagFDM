# REST API manual

The API shares the WebUI server: `http://localhost:3000` locally, or the configured
HTTPS address in shared mode. Baseline: v2.1.0. See [CLI](CLI.md) and [Operations](OPERATIONS.md).

## 1. Conventions

- Send JSON mutations with `Content-Type: application/json`; uploads use multipart.
- `userId` is a workspace ID, not authorization. Shared access is checked against the login session. Explicitly send the workspace, even where `default` is accepted.
- Logical file IDs are `configs/<name>`, `images/<name>`, `libraries/<name>`, `models/<name>` (3D model files) and `results/<folder>`.
- A result query uses the returned `outputs/<workspace>/<folder>` identifier, never an OS path. `file` is relative to that result, e.g. `Az/step_0001`. URL-encode parameters.
- Revisions are opaque 64-character SHA-256 hexadecimal values. Retrieve before updating/deleting.
- Responses may be JSON, YAML text, images, TIFF or ZIP. Some legacy getters return HTTP 200 with `success:false` on error: inspect status, body and Content-Type.
- MCP Bearer tokens are MCP-specific. Ordinary shared REST calls use Web sessions. Local calls must pass loopback, Host and Origin checks. If sending Origin, match the destination.

## 2. Authentication and CSRF

Local mode requires no Web login; `/api/auth/me` returns `{success:true,mode:"local"}`.
MCP administration pairing is separate. In shared mode:

1. POST `{name,password,remember?}` to `/api/auth/login`, with a matching Origin.
2. Retain the HttpOnly/Secure/SameSite `omfdm_session` Cookie.
3. GET `/api/auth/me` for `name,role,workspaces,csrf`.
4. Mutations send Cookie, matching `Origin` and `X-CSRF-Token: <csrf>`.

| Method / path | Request | Effect |
|---|---|---|
| `POST /api/auth/login` | JSON `name,password,remember?:boolean` | Shared login; `{success:true}` and session Cookie |
| `GET /api/auth/me` | Cookie in shared mode | Identity/workspaces/CSRF; mode only locally |
| `POST /api/auth/logout` | Cookie, Origin, CSRF | Invalidate this session |
| `POST /api/auth/password` | JSON `currentPassword,password`, Cookie, Origin, CSRF | Change password; invalidate sessions |

Passwords require 12+ characters. Login throttling returns 429. Normal sessions
expire after eight idle hours or 24 total; explicit remember allows up to 30 days.
Use a client that trusts the TLS certificate. Regular users access assigned
workspaces; administrators access all. Health, solver info and MCP administration
require an administrator in shared mode.

```bash
# login.json: {"name":"alice","password":"<your password>","remember":false}
curl --fail-with-body -c cookies.txt \
  -H 'Origin: https://server.example:3000' -H 'Content-Type: application/json' \
  --data-binary @login.json https://server.example:3000/api/auth/login
curl --fail-with-body -b cookies.txt https://server.example:3000/api/auth/me
```

Use `curl.exe` in Windows PowerShell. Keep login/Cookie files private. Subsequent
shared mutations also need Origin and `X-CSRF-Token`.

## 3. Minimal analysis workflow

These examples use local mode; add session/Origin/CSRF for shared mode.

```bash
curl --fail-with-body -F 'userId=demo' -F 'image=@model.png' \
  http://localhost:3000/api/upload-image
curl --fail-with-body -D config-headers.txt -o model.yaml \
  'http://localhost:3000/api/config?userId=demo&file=model.yaml'
curl --fail-with-body -H 'Content-Type: application/json' \
  --data-binary @config-save.json http://localhost:3000/api/config
curl --fail-with-body -H 'Content-Type: application/json' \
  --data '{"userId":"demo","configFile":"model.yaml","imageFile":"model.png","idempotencyKey":"demo-run-001"}' \
  http://localhost:3000/api/jobs
curl --fail-with-body 'http://localhost:3000/api/jobs/JOB_ID?userId=demo'
```

Example `config-save.json` for a new white-only material image:

```json
{
  "userId": "demo",
  "file": "model.yaml",
  "content": "coordinate_system: cartesian\nmesh: {dx: 0.001, dy: 0.001}\nmaterials:\n  air: {rgb: [255, 255, 255], mu_r: 1, jz: 0}\nboundary_conditions:\n  left: {type: dirichlet, value: 0}\n  right: {type: dirichlet, value: 0}\n  top: {type: dirichlet, value: 0}\n  bottom: {type: dirichlet, value: 0}\n",
  "expectedRevision": null
}
```

Define every image material color. Updating an existing file requires its
retrieved revision. Use a fresh idempotency key per new analysis, reuse on retry.

## 4. Configuration, images and material libraries

| Method / path | Input | Response |
|---|---|---|
| `GET /api/config/list` | query `userId` | `{success,files:[name]}` |
| `GET /api/config` | query `userId,file?` (default `sample_config.yaml`) | YAML, `X-File-Revision` |
| `POST /api/config` | JSON `userId,file,content,expectedRevision` | `{success,revision}` |
| `POST /api/config/inspect` | JSON `content`, up to 1 MiB | `{version:1,valid,diagnostics,summary,scope}` |
| `POST /api/validate-config` | JSON `config` (YAML string) | Legacy `{valid,errors}` |
| `POST /api/upload-image` | multipart `userId,image` | `{success,filename,path,originalName}` |
| `GET /api/images` | query `userId` | `{success,images:[name]}` |
| `GET /uploads/:user/:filename` | Workspace/image in URL | Authorized image bytes |
| `GET /api/material-libraries` | query `userId` | `{success,libraries:[{filename,size,modified}]}` |
| `POST /api/material-libraries` | multipart `userId,library` | New YAML `filename,revision` |
| `GET /api/material-libraries/:filename` | query `userId` | YAML, `X-File-Revision` |
| `PUT /api/material-libraries/:filename` | JSON `userId,content,expectedRevision` | `{success,filename,revision}` |
| `POST /api/models` | multipart `userId,model,name?,expectedRevision?` | 3D model file `.json,.step,.stp,.iges,.igs,.brep,.stl,.msh` up to 512 MiB; replacing needs the current revision; `{success,file}` |
| `GET /api/models/:filename` | query `userId` | The file as a download |
| `GET /api/models/:filename/contents` | query `userId` | `{success,contents}`: parts of a section, solids of a CAD file (runs Gmsh), groups of a mesh |
| `GET /api/fem3d` | query `userId` | What the 3D solver can do: `available,version,imageSections,cadSections,gmsh` |
| `GET /api/fem3d/template` | query `userId,kind` (`machine`, `cad`) | A starter configuration: `content`, and `model:{id,content}` when it needs one |
| `POST /api/fem3d/check` | JSON `userId,configFile`, optional `materialLibraryFile` | `{success,check}`: the solver's reading of a 3D configuration, without a run |
| `GET /api/view3d` | query `userId` | What the 3D view can show: `maxElements` (the server's limit), `results:[{name,modified,steps,status,config}]`, `models:[{name,modified}]` |
| `GET /api/view3d/results/:name` | query `userId` | `{success,result}` of a 3D result: `steps` with fields, `hasMesh`, `report`, `torque`, `forces:[{step,angle,body,force,torque}]` (x, y, z in N and N m) |
| `GET /api/view3d/results/:name/mesh` | query `userId`, `step` of the field files (without it the mesh of a run without fields) | Binary mesh, see below |
| `GET /api/view3d/results/:name/field` | query `userId,step,field` (`B,H,A,J,M,mu_r,energy_density,B_magnitude`) | float32 values, element by element |
| `GET /api/view3d/models/:filename` | query `userId` | Binary mesh of a `.json`, `.msh` or CAD model by its parts (CAD runs Gmsh, which ends when the client disconnects; the surfaces are kept, see [Operations](OPERATIONS.md)) |
| `GET /api/user-files` | query `userId` | `{success,files}` across categories; `kind` is `result3d` for results of the 3D solver; results also have `config,finished` as in `/api/results` |
| `GET /api/workspace/file` | query `userId,id` | `{success,file}`; absent target is `file:null` |
| `PUT /api/user-files/rename` | JSON `userId,category,name,newName,revision` | Rename within a category; `{success,file,warning?}` |

A binary mesh is little-endian: uint32 length of the header; the header, JSON
`{points,cells,corners,arrays:[{name,components}],groups:[{id,name,rgb,air}]}`
padded to 4 bytes; float32 x, y, z of the points [m]; uint32 connectivity
(`corners` 3: triangles, 4: tetrahedra, 6: prisms); int32 group of each element.
Meshes and fields come with their `Content-Length`. Errors before the first byte are JSON as elsewhere; a later one ends the
connection early.

A missing config GET returns server-default YAML with an empty revision; use
workspace metadata to check existence. Creation uses `expectedRevision:null`;
replacement uses the current revision. Missing revision never grants unconditional
overwrite. Config/material YAML saving is limited to 100 KiB. Images are PNG,
JPEG or BMP, up to 10 MiB, with additional decoded-pixel guards. CLI quotas apply.
Inspection positions use zero-based `row,column`. Editor validity does not
establish physical validity, evaluated expressions, file resolution or convergence.

## 5. Persistent jobs

| Method / path | Input | Response |
|---|---|---|
| `POST /api/jobs` | JSON `userId,configFile,imageFile,idempotencyKey`, optional `materialLibraryFile`; 3D (`dimension: 3`) without `imageFile`, optional `meshOnly: true` | 202 initially, 200 on retry; `jobId,status,resultId,...` |
| `GET /api/jobs` | query `userId` | `{success,jobs}`, newest first, including history |
| `GET /api/jobs` (current source) | query `userId,view,offset,limit` | Paged active/history view and counts; see below |
| `GET /api/jobs/:jobId` | query `userId` | State, progress, completion/convergence/warning, `logTail` |
| `DELETE /api/jobs/:jobId` | query `userId` | 202; state after cancellation request |
| `POST /api/jobs/resume` | JSON `userId` | `{success,jobs}` after releasing held jobs |
| `POST /api/jobs/hold` | JSON `userId` | Hold every waiting job of the workspace |
| `POST /api/jobs/cancel-waiting` | JSON `userId` | Cancel every waiting job; running ones go on |
| `POST /api/jobs/:jobId/move` | JSON `userId,direction` (`up`, `down`, `first`) | Change the place of a waiting job |
| `GET`, `PUT /api/jobs/settings` | PUT: JSON `maxProcesses,maxPerWorkspace,threads,maxMemoryGb,maxElements` (number or null) | Parallel analyses and the size of a 3D analysis; PUT needs an administrator in shared mode |
| `POST /api/jobs/history/delete` | JSON `userId,period` | Delete matching finished history and return `{success,deleted}` |

History periods are `hour`, `day`, `week`, `month`, `older-month`, and `all`,
measured from completion time (or creation time when completion is unavailable).
The operation is scoped to the authorized workspace and leaves active and held
jobs and all result files intact. Deleting a job record also removes its
idempotency record; a later retry with the same key can create a new job.
Result names created by the WebUI use `output_webui_`; MCP submissions retain
`output_mcp_`. Existing names remain valid.

Rename requests use the current file revision and never overwrite a target.
References in YAML are not rewritten. Renaming a completed result updates its
job history `resultId` and retrieval `resultPath`; a `warning` reports a history
update failure after the file
has already been renamed. YAML names must retain a `.yaml` or `.yml` suffix;
image names must retain their original suffix. Material-library reads and saves
preserve the exact filename, including `+` and Unicode characters; unsafe path
components are rejected rather than rewritten to another filename.

In current source, `view=active|history|all` requests a page (`offset=0`,
`limit=20`, maximum 100), returning `total,nextOffset,counts:{active,history}`.
A page also has `slots:{total,perWorkspace,busy}`; running jobs carry
`activity` (phase, step, iteration, residual, remaining time) and waiting ones
their `position`. `GET /api/jobs/:jobId?lines=` returns up to 500 log lines.
`view=overview` returns at most 50 active and 20 recent finished records for
background status/result discovery. Finished history is ordered by completion
time, including jobs resumed after newer submissions. Omitting `view` preserves the previous
response contract. MCP `analysis_list` is unchanged. Every view remains scoped
to the authorized workspace. Finished records are hidden by default in the
WebUI and resident console; they remain durable for idempotency, convergence
and recovery, and can be inspected explicitly. Hiding history does not delete
jobs or results.

CLI result-folder and storage admission quotas apply to this common job
service. A quota rejection returns `409 QUOTA_EXCEEDED`; new solver processes
are not launched. See [CLI file/result limits](CLI.md#6-file-limits-live-changes)
for queued starts and the running-solver storage limitation.

Keys must be nonempty and at most 128 characters. The same workspace/key/input
names return the original job; reusing the key for different names returns 409.
Use saved workspace filenames. YAML file references use logical IDs such as
`configs/...`. Inputs, effective configuration, materials and references are
frozen at acceptance. This server stores its durable job ledger in local private
JSON; it is not a result-directory index. Result listings scan actual storage.

States: `preparing,queued,held,running,cancelling,completed,failed,cancelled,interrupted`.
Completion and convergence differ: check `converged,warning,exitCode,message`
and logs. `resultId` is a logical file ID; `resultPath` is for retrieval APIs and
may be null before preparation. Disconnect does not stop jobs. Poll after
reconnection/cancellation until final state. Restart interrupts running jobs
and holds queued jobs; calculations do not automatically resume midway.

## 6. Results, fields and images

Inputs below are query parameters unless specified in the URL.

| Method / path | Input | Response / behavior |
|---|---|---|
| `GET /api/results` | `userId` | `{success,results}`, newest first, with `name,path,steps,config,finished,description` (`config`: name of the configuration or `null`; `finished`: ISO time; `description`: the first 300 characters of the notes) |
| `GET /api/user-outputs` | `userId` | `{success,outputs}` including sizes |
| `GET /api/detect-steps` | `result` | `{success,steps,hasTiff,hasCsv}`; deduplicates CSV/TIFF steps |
| `GET /api/load-field` | `result,file,prefer?` | Raw TIFF or decoded CSV JSON |
| `GET /api/load-csv-raw` | `result,file` | CSV text, preserving time-series headers |
| `GET /api/load-conditions` | `result` | Conditions JSON |
| `GET /api/get-conditions` | `result` | Alias for conditions |
| `GET /api/get-log` | `result` | `log.txt` text |
| `GET /api/get-flux-linkage` | `result` | `{success,steps,series,step_column}` |
| `GET /api/get-original-input` | `result` | Accepted initial image, or 404 if absent |
| `GET /api/get-step-input-image` | `result,step?` (default 0) | Step `InputImg`, or 404 |
| `GET /api/get-boundary-image` | `result,step?` (default 0) | `BoundaryImg` PNG |
| `GET /api/get-coarsening-mask` | `result,step?` (missing/0 means 1) | Legacy mask, or 404 |
| `GET /api/results/:resultFolder/field-at-point` | `userId,x,y,step?` | Point values; Cartesian x/y [m], polar x=r [m], y=theta [rad]; default step 0 |

`resultFolder` is a folder name. Handle missing optional output and legacy data.

```bash
curl --get --data-urlencode 'result=outputs/demo/output_example' \
  --data-urlencode 'file=Az/step_0001' \
  --output field.tiff http://localhost:3000/api/load-field
```

`load-field` accepts an omitted extension. Default preference is TIFF then CSV;
`prefer=csv` reverses it. TIFF returns `image/tiff` and `X-Field-Format: tiff`.
CSV returns `{success:true,data:[[...]],format:"csv",precision:"double"}` with
vertically reversed rows and null missing values. Raw TIFF has no such row
conversion. Decode according to Content-Type, not the requested extension.
Az field lines do not require an image. An initial image is not a substitute
for moved/rotated step material geometry.

## 7. Descriptions, rename and deletion

| Method / path | JSON input (GET uses query) | Response |
|---|---|---|
| `GET /api/user-outputs/:folderName/description` | `userId` | `{success,description,revision}`; absent description is empty/null |
| `PUT /api/user-outputs/:folderName/description` | `userId,description,expectedRevision` | Saved metadata; description up to 32 KiB |
| `PUT /api/user-outputs/:folderName/rename` | `userId,newName,revision` | `{success,newName,revision}` |
| `POST /api/file-operations` | `userId,files:[{id,revision}]` | 200 `{success,operation}`; accepts asynchronous deletion |
| `GET /api/file-operations` | `userId` | Latest 100 `operations` |
| `GET /api/file-operations/:id` | `userId` | Current `operation` |

Retrieve each target's current revision first. One operation accepts 1..100
targets; concurrent workspace deletion returns 409. Current-source WebUI splits
larger selections into operations automatically.

```json
{"userId":"demo","files":[{"id":"results/output_example","revision":"<current 64-character SHA-256>"}]}
```

Operation fields include `id,status,total,current,results,created,finished?`.
States are `running,complete,interrupted`. **`complete` does not mean deletion
succeeded**: count each result's `success` and inspect `error,code`. Reconnect
using the operation ID. Refresh state/revisions before retrying interrupted
targets. A timeout is not proof of failure. Active/queued results are protected.
Current source keeps failed selections and displays target-specific errors after
list refresh; large-result inspection/deletion no longer uses the transfer-entry cap.
Progress remains in server memory; current-source journals are written at
acceptance and completion only. After a server restart, an interrupted operation
may have removed targets without a persisted outcome: refresh actual files.

Legacy synchronous DELETE paths: `/api/config/:filename`, `/api/images/:filename`,
`/api/material-libraries/:filename`, `/api/user-outputs/:folderName`. Send
`userId,revision` in the body, or query `userId` and the `If-Match` header.
`DELETE /api/user-files` takes `userId,category,name,revision`;
`DELETE /api/user-outputs/bulk` takes `userId,files:[{name,revision}]`.
Use asynchronous operations for large results.

## 8. ZIP backups

| Method / path | Input | Response |
|---|---|---|
| `GET /api/backup-manifest` | query `userId` | `categories,totalSize` |
| `GET /api/export` | query `userId,include?` | ZIP; default include `configs,images,libraries` |
| `POST /api/export` | JSON `userId,entries:[logical ID]` | ZIP of selected 1..10000 files |
| `POST /api/import/check` | JSON `userId,size` (compressed bytes) | Early storage check; `409 QUOTA_EXCEEDED` if over limit |
| `POST /api/import` | multipart `userId,backup` | Preview `transferId,files:[{id,size,expectedRevision}],...` |
| `POST /api/import/commit` | JSON `userId,transferId,files:[{id,revision}]` | `success,written,skipped` |
| `DELETE /api/import/:transferId` | query `userId` | Release preview data |

`include` is comma-separated; request `results` explicitly. Initial import only
inspects/stages data. Commit all preview targets using the preview's
`expectedRevision` as `revision` (null for new targets). This adapter does not
commit subsets. Conflicts return 409; partial failures may include `applied`
IDs. ZIP upload limit is 1 GiB, with additional expanded-size/resource guards.
GUI commit failures discard the uploaded preview and release its transfer slot;
upload and inspect again before retrying. Already applied files are reported in
`applied` and are retained. Pending upload bytes also count toward result-write
and job-admission checks. Reservations live only in server memory.
The optional pre-upload check uses compressed bytes; commit separately checks
the aggregate expanded result growth against the current stored results.
MCP backup transfers are also rejected at admission if their declared size
would exceed the workspace's `result-mib` budget, counting pending transfers.
Legacy JSON backups are limited to 16 MiB. Links, encryption and foreign paths
are rejected. Backup transfer-entry limits still apply to large directories.

## 9. Image preprocessing

Saved-image operations share JSON `userId,filename`.

| Method / path | Additional input | Effect |
|---|---|---|
| `POST /api/materials/detect` | multipart `image`; optional query `rareThreshold,blendTolerance,minColorDist,blendBaseMinRatio` | Colors, anti-alias candidates and material YAML |
| `POST /api/preprocess-polar/detect` | optional `hint,color_groups` | Estimate center, radii and periodicity |
| `POST /api/preprocess-polar/warp` | `center_x,center_y,r_start_px,r_end_px,theta_start,theta_end,nr,ntheta`; optional `r_orientation,output_filename,r_outer_physical,preview` | Polar image and domain |
| `POST /api/preprocess-polar/cleanup-preview` | Common input | Remove this image's warp preview |
| `POST /api/preprocess-filter/quick-stats` | Common input | `unique_colors,image_width,image_height,looks_noisy` |
| `POST /api/preprocess-filter/auto-tune` | optional `nTargets,maxEvals,subsampleSize,initial,rareThreshold` | Search quantization settings |
| `POST /api/preprocess-filter/quantize` | optional `rareThreshold,nTargets,minTargetDist,despeckleRadius,bilateralSigmaSpatial,bilateralSigmaColor,minIslandSize,preview,output_filename` | Quantized image |

Warp angles use radians; image center/radii use pixels; `r_outer_physical` uses
metres. `nr,ntheta` are integers >=2 with product <=16*1024*1024.
Orientation is `horizontal` (default) or `vertical`. Outputs include `filename,path`.
`preview:true` uses a fixed per-input preview name. Output images share workspace
quotas. Review inferred geometry/materials before analysis.

## 10. Diagnostics, MCP administration and retired APIs

| Method / path | Purpose |
|---|---|
| `GET /api/health` | Solver availability and storage writability; 200 `ok`, 503 `degraded` |
| `GET /api/solver/info` | Solver version/path/features and Node/OS |
| `GET /api/get-transient-config` | Server-default motion settings; use conditions for result-specific settings |
| `GET /api/automation/activity?userId=...` | Local job/operation activity |
| `GET /api/manuals` | `{success,manuals:[{document,title}]}`; the installed manuals |
| `GET /api/manuals/:document` | One of them as `text/markdown` |
| `POST /api/automation/jobs/:id/cancel` | Legacy local cancellation; prefer common jobs API |

MCP management adds loopback checks/browser pairing to ordinary REST auth.
POST `{code,remember?}` to `/api/mcp/pair` for an `omfdm_admin` Cookie and `csrf`.
Management mutations use `X-OMFDM-CSRF`, separate from Web-session CSRF.

| Method / path | Input / effect |
|---|---|
| `GET /api/mcp/status` | Listener/connections and administration CSRF |
| `POST /api/mcp/forget-browser` | Remove trusted-browser state |
| `GET /api/mcp/solver` | Saved solver path/detection |
| `PUT /api/mcp/solver` | `{path}`; absolute, or empty for detection; restart required |
| `PUT /api/mcp/settings` | `{enabled:boolean,port:1024..65535}` |
| `POST /api/mcp/connections` | `{name,user,permissions}`; raw token shown once |
| `PATCH /api/mcp/connections/:id` | Update permissions/revocation |
| `POST /api/mcp/connections/:id/test` | Server-side connection check |
| `GET /api/mcp/setup/:id` | HTTP URL and stdio arguments, without raw token |

See [MCP](MCP_INTEGRATION.md) for the shared HTTPS limitation. MCP JSON-RPC tools
use the separate `/mcp` listener. Old POST `/api/solve`, `/api/solve-stream`,
`/api/stop-solver` and `/data` return 410. `/api/load-csv` is deprecated CSV-only
compatibility; prefer `load-field`. `/api/get-material-image` returns 410 in
shared mode; use workspace-scoped image routes.

### Assistant

| Method / path | Input / effect |
|---|---|
| `GET /api/helper/status` | Settings, models, what is installed, download progress, `ready` when messages can be sent, `destination` (see below); for an administrator the last diagnosis in `devices` |
| `PUT /api/helper/settings` | `{enabled?,model?,place?,tokensPerDay?}`; `place` is `local` or `service`; administrator |
| `PUT /api/helper/service` | `{url,model,key?}`; use a model at an OpenAI-compatible service. Without `key` the one saved for this address stays, `null` deletes it; administrator |
| `DELETE /api/helper/service` | Forget the service and its key, and use a model on this computer; administrator |
| `POST /api/helper/service/check` | `{url,model?,key?}`; without `model` the names in `models`, with it whether the model uses `tools`; saves nothing; administrator |
| `POST` / `DELETE /api/helper/install` | Start / stop the download of what the chosen model needs, with `{only:"runtime"}` of llama.cpp alone, with `{only:"search"}` of the search in the manuals; administrator |
| `POST /api/helper/devices` | Look which graphics processors can be used; the status with `devices` and a `fit` for each model; administrator |
| `GET /api/helper/repository?name=<owner/name>` | The GGUF files of a repository at Hugging Face; administrator |
| `POST /api/helper/models` | `{repo,file}`; add one of them to the list; administrator |
| `DELETE /api/helper/models/:id` | Remove a downloaded model, an added one from the list too; administrator |
| `GET /api/helper/manual?document=...&section=...` | A section of the manuals |
| `POST /api/helper/chat` | `{userId,text,conversation?,editor?,refused?,destination?}`; a stream of events |
| `POST /api/helper/decisions` | `{userId,conversation,decisions:{<request id>:true/false},destination?}`; a stream of events |
| `DELETE /api/helper/conversations/:id` | `{userId}`; forget a conversation |

Every `POST` needs a JSON body with `Content-Type: application/json`, `{}` when there is
nothing to tell.

The streams are `text/event-stream`, one JSON object with a `type` in each
`data:` line. The first event, `conversation`, has the id for the next message.
`editor` is the open configuration, `{name,yaml,saved}` with at most 100 KiB, and
`refused: true` tells that the last draft no longer counts: the user did not want it,
or has saved it and works on it in the editor. A `draft` event
has a proposed configuration in `yaml`; when it changes the open file, `name` and
the lines in `changes` tell what. Nothing is written until the client does it.
`approval` events describe operations that wait for a decision; `waiting` ends the
stream until then. Other streams end with `done`, `stopped` or `error`. Closing
the connection stops the answer. While one is written, others get 409
`HELPER_BUSY`.

In the status `service` tells `{url,model,key}` of the service, where `key` is
only `true` or `false`; other users than administrators get the `model` alone.
`usage` has the tokens of `today` and the `limit`. `destination` is `local` or the
host that receives the messages. Send it along as the user has seen it: when it
is out of date, the answer is 409 `HELPER_DESTINATION` and nothing is sent.
Errors of the service come as `HELPER_SERVICE`, `HELPER_CONTEXT` (the conversation
is too long for its model) or `HELPER_LIMIT` (the tokens of the day are used).

## 11. Errors and retries

| HTTP | Typical meaning | Action |
|---|---|---|
| 400 | Invalid input/path/format | Correct from response details |
| 401 | Login absent/expired | Log in; retrieve workspace and CSRF again |
| 403 | Ownership, Origin or CSRF | Check assignment, Cookie and headers |
| 404 | Target/output absent | Distinguish optional, legacy and deleted output |
| 409 | Revision/idempotency/quota/busy conflict | Refresh or inspect existing operation |
| 410 | Retired route | Use common jobs/scoped routes |
| 413 | Resource/size limit | Check endpoint-specific limits |
| 428 | Required revision absent | Retrieve metadata first |
| 429 | Attempt/resource throttling | Wait before retry |
| 500 / 503 | Server/readiness/capacity issue | Inspect logs/status; query accepted operations |

Errors vary by adapter: `{success:false,error,code?}`, `{error,code}`, or text.
After disconnection, retry jobs with the same key and query deletions by operation ID.
