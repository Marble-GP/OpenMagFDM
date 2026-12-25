# MCP integration

This manual covers the local integration shipped with v2.0.0. Agents access a
fixed workspace and perform explicitly permitted operations. See [REST API](REST_API.md)
for ordinary HTTP clients.

## Setup

1. Start `webui-server.exe`, `./webui-server`, or the source server with `npm start`.
2. Open **Help & Integrations**.
3. Pair using the terminal's **MCP management pairing code**. Explicitly choose **Trust this browser for 30 days** if needed.
4. Check **Assigned workspace**, name a connection and **Create connection**, initially with read permission only.
5. Apply **Enable MCP**; verify the listening state and URL. MCP initially defaults to OFF.
6. Run **Test**, then register the values under **Settings** in your MCP client.

Retrieve a lost pairing code by running the same installation with `--mcp-admin-code`.
Different installation paths or OS accounts do not share profiles. Default MCP
URL: `http://127.0.0.1:3001/mcp`. Change the port in its management UI; an MCP
bind conflict does not stop the WebUI.

## Transports

| Transport | Client setup |
|---|---|
| Streamable HTTP | Displayed URL and `Authorization: Bearer <token shown at creation>` |
| stdio | Displayed `stdio.command` and `stdio.args` in the client's configuration format |

Packaged stdio uses `webui-server[.exe] --mcp-stdio --connection <id>`.
Source stdio uses Node, the absolute launcher path and remaining arguments.
Copy the displayed settings. Stdio bridges to an already running server; it
does not start the server or enable MCP. A raw HTTP token is shown only at
creation; a connection ID is not a token.

Connections survive server restarts: HTTP clients keep the same URL and token,
the stdio bridge re-reads the saved port on reconnect and waits up to 30 s for
a server that starts later, and a listener that lost its port retries binding
automatically. Calls interrupted by such an outage are reported as not
completed and must be retried by the client; the bridge never replays them.
Change the URL of a direct HTTP client when the saved MCP port changes.
Authorization failures (401/403) always mean the token, revocation state or
enabled state — not a restart.

## Workspaces and permissions

A connection is fixed to its assigned workspace. Grant only the required
`read`, `edit`, `images`, `run`, `cancel`, `delete` and `replace` permissions.
File mutations use retrieved revisions; submission uses an idempotency key.
Shared-mode ownership and enabled-account checks use the common server policy.

An initial request can be:

```text
Use workspace_status and list the assigned workspace's inputs and results.
Summarize one result's conditions, convergence and warnings. Do not edit files
or start analyses yet.
```

## 3D analyses

With the 3D solver of the solver package next to the server (`MagFEM3D`, see the
[3D configuration](CONFIGURATION_3D.md)), agents can run rotating machines in 3D.
The server finds it next to `MagFDMsolver`, in the repository's `build` or
`build_3d` folder, or at `SOLVER3D_PATH`. `workspace_status` tells whether it is
there (`solver3d`: version, the sections it reads, whether Gmsh was found).
Without it every other tool works as before.

A 3D configuration has `dimension: 3` and names its model files by workspace ID:
`models/NAME.json` (polygon section), `models/NAME.step` (CAD section or whole
model), `models/NAME.msh` (Gmsh mesh) or `images/NAME.png` (label image).

| Step | Tools |
|---|---|
| Learn the keys | `config_reference` (document `3d`; lists sections, then reads one), `yaml_template` with kind `fem3d` (a small machine that runs as it is) or `fem3d_cad` (a skeleton for a whole CAD model) |
| Store the model | `model_write` (section JSON up to 512 KiB), or `transfer_begin` with kind `model`, `transfer_append` and `model_import` (CAD files and meshes up to 512 MiB); `image_import` for label images |
| Look into it | `model_inspect`: the parts of a section and the free annuli for the air-gap band, the numbered solids of a CAD file, the named volumes of a mesh |
| Check the case | `analysis_check`: reads the YAML and its files as the solver does, without a run |
| Check the mesh | `analysis_start` with `meshOnly: true`, then `result_summary` (warnings, memory estimate) and `result_field3d_slice` with field `material` |
| Solve | `analysis_start` without `image`; `analysis_get` for progress, `analysis_cancel` to stop |
| Read the results | `result_summary` (convergence, torque over the steps), `results_table` (the CSV files), `result_field3d_slice` (a picture of any plane with its numbers), `result_field3d_sample` (values at points or on an air-gap circle) |

`model_inspect`, `analysis_check` and `analysis_start` need the `run` permission;
they start `MagFEM3D`, which runs Gmsh for CAD models. Gmsh `.geo` scripts and the
key `mesh_3d.gmsh` are refused here: both would run a program of the caller's
choice. A check or an inspection may take 50 s at most. The pictures come as PNG
images in the tool's answer; `.vtu` files open in ParaView.

A first request can be:

```text
Use the 3D tools of OpenMagFDM. Start from yaml_template kind fem3d, store its
section and configuration, check it, build the mesh only and show me the material
picture and the memory estimate. Wait for my approval before the full run.
```

The page *Files* of the WebUI lists, uploads, downloads, renames and deletes the files of
`models/` (**3D models**) and 3D results; "Show in 3D" draws them on the page *3D View*.

Disconnecting, revoking or turning MCP OFF does not cancel running analyses.
Server shutdown terminates solvers. The server stores its queue/state in local
private JSON; workspace/result discovery reads actual directories. See
[Operations](OPERATIONS.md#data-and-metadata).

## Shared HTTPS limitation

MCP remains local. Its management UI uses a loopback HTTP Origin policy and is
not fully integrated with shared HTTPS administration. Create profiles and
save client settings in local mode before switching. Keep the same OS account
and installation path, and assign workspaces to enabled accounts. Web login/CSRF
and MCP management pairing/CSRF are separate mechanisms.

## Troubleshooting

| Symptom | Check |
|---|---|
| GUI Test passes, client fails | Client URL/token or command/arguments; restart connection |
| Connection refused | Server running, MCP enabled/listening, port conflict; the listener retries binding automatically once the port is free |
| Stdio failure | Same OS account/install, absolute executable path and arguments |
| "Authorization was refused" after a restart | Token, revocation state or MCP enabled state — restarts do not invalidate tokens |
| `SOLVER_UNAVAILABLE` | `MagFEM3D` is not installed next to the solver; set `SOLVER3D_PATH` before starting the server |
| `solver3d.gmsh` is false | CAD models cannot be meshed: install Gmsh on the PATH, set `OMFDM_GMSH` or install FreeCAD; `.msh` meshes and sections still work |
| Missing files | Assigned workspace, ownership, permissions and browser workspace ID |
| 409 conflict | Retrieve revision and rebuild the operation |
| Lost token | Revoke the old connection and create a replacement |

Release CI tests packaged HTTP/stdio on three OSes. Long-duration memory,
all manual browser interactions and first-time agent usability require separate
acceptance. Historical records: [integration archive](archive/integrations/MCP_INTEGRATION_BEFORE_v1.7.2.md)
and [external-client acceptance guide](archive/acceptance/MCP_ACCEPTANCE_TEST.md).
