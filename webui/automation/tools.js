'use strict';
const {McpServer} = require('@modelcontextprotocol/server');
const z = require('zod');
const fs = require('node:fs');
const yaml = require('js-yaml');
const {Workspace, WorkspaceError, fail} = require('./workspace');
const core = require('../public/workspace-core');
const schema = require('../public/yaml-schema.json');
const {MODEL_ID, parseModelJSON} = require('./models');
const {FIELDS, COMPONENTS} = require('./fields3d');
const {isFem3dReport, torqueSummary, stepSummary, forceSummary, fem3dWarnings, fieldSteps, fieldSlice, fieldSample} = require('./results3d');
const {ironLoss} = require('./iron-loss');
const {configReference, machineTemplate, cadTemplate} = require('./reference');
// The release version (package.json; a copy of the server without it still runs).
const PACKAGE_VERSION = (() => { try { return require('../package.json').version; } catch { return 'unknown'; } })();
const id=z.string().min(1).max(1024), revision=z.string().regex(/^[a-f0-9]{64}$/), expected=revision.nullable();
const file=z.object({id,revision}).strict();
const target=z.object({id,revision:expected}).strict();
const number=z.number().finite();
const step=z.number().int().min(0).optional(), field3d=z.enum(Object.keys(FIELDS));
const page={offset:z.number().int().min(0).default(0),limit:z.number().int().min(1).max(200).default(50)};
const definitions = [
    ['workspace_status','read','Show the assigned workspace, permissions, running analyses and the solvers of this server (solver3d: the 3D solver, the sections it reads, whether Gmsh is there to mesh CAD models).',{}],
    ['files_list','read','List one directory level ONLY in this workspace. Use prefix to enter a returned directory, and files_stat for edit revisions. Paging can change while files are created.',{category:z.enum(['configs','libraries','images','models','results']).optional(),prefix:id.optional(),...page}],
    ['files_stat','read','Get size and revision. For deletion, inspect this exact target first; directories include descendants.',{id}],
    ['files_read','read','Read a bounded text or binary segment of a workspace file. Never accepts OS paths.',{id,offset:page.offset,length:z.number().int().min(1).max(524288).default(262144),text:z.boolean().default(false)}],
    ['config_reference','read','Read the configuration manual by section: document 2d (FDM and image FEM) or 3d (dimension: 3). Without section it lists the sections; read the ones you need before writing YAML.',{document:z.enum(['2d','3d']),section:z.string().min(1).max(200).optional(),offset:page.offset}],
    ['yaml_inspect','read','Editor-level YAML checks; does not certify physics or resolve external references. For dimension: 3 only the syntax: use analysis_check.',{content:z.string().max(1024*1024)}],
    ['yaml_template','read','Generate a conservative editable starter configuration or material library, without saving it. kind fem / fem_polar: cartesian / polar model on the image-based FEM engine, starting with a mesh-only check. kind fem3d: a small rotating machine in 3D that runs as it is, with its section (model) for model_write; fem3d_cad: a skeleton for a whole 3D CAD model.',{kind:z.enum(['cartesian','polar','materials','fem','fem_polar','fem3d','fem3d_cad'])}],
    ['yaml_write','edit','Create/update configuration or materials. expectedRevision=null means create only. Replacing also requires replace permission.',{id,content:z.string().max(100*1024),expectedRevision:expected}],
    ['files_rename','edit','Rename an unchanged file or result directory within its category. Never overwrites another target.',{id,targetId:id,revision}],
    ['files_delete','delete','PERMANENTLY delete this exact unchanged target. Obtain its revision/size with files_stat first. No recycle bin; active output cannot be deleted.',{id,revision}],
    ['image_info','read','Inspect PNG/JPEG/BMP dimensions and up to 256 dominant RGB colors.',{id}],
    ['image_process','images','Detect polar geometry or produce polar/quantized PNG using the same algorithms as the GUI. Omit outputId for an expiring preview.',{
        id,revision,operation:z.enum(['detect_polar','warp','quantize']),shape:z.enum(['auto','circular','rectangular']).optional(),outputId:id.optional(),expectedRevision:expected.optional(),
        warp:z.object({center_x:number,center_y:number,r_start_px:number.min(0),r_end_px:number.positive(),theta_start:number,theta_end:number,nr:z.number().int().min(2).max(16384),ntheta:z.number().int().min(2).max(16384),r_orientation:z.enum(['horizontal','vertical']).default('horizontal'),r_outer_physical:number.positive().default(1)}).strict().optional(),
        filter:z.object({rareThreshold:number.min(0).max(1).optional(),nTargets:z.number().int().min(1).max(64).optional(),minTargetDist:number.min(0).max(442).optional(),despeckleRadius:z.number().int().min(0).max(10).optional(),bilateralSigmaSpatial:number.min(0).max(8).optional(),bilateralSigmaColor:number.min(1).max(150).optional(),minIslandSize:z.number().int().min(0).max(1024).optional()}).strict().optional()
    }],
    ['model_write','edit','Create/update a 3D polygon section or part data file (models/NAME.json, up to 512 KiB of JSON text). Its format: config_reference, document 3d, section Polygon section. CAD files and meshes go through transfer_begin and model_import.',{id,content:z.string().max(512*1024),expectedRevision:expected}],
    ['model_import','edit','Publish a completed model upload as models/NAME.step, .stp, .iges, .igs, .brep (CAD), .stl, .msh (Gmsh mesh) or .json.',{transferId:z.uuid(),id,expectedRevision:expected}],
    ['model_inspect','run','List what a 3D model file holds: the parts of a polygon section with their extents and the free annuli for the air-gap band; the numbered solids of a CAD file (runs Gmsh) with extents, volume and centroid; the named volumes and surfaces of a Gmsh mesh. Lengths in metres. STL files cannot be inspected.',{id}],
    ['transfer_begin','read','Begin a bounded upload: image (images permission), model (3D model file) or backup ZIP (edit permission). Transfers expire after one hour.',{kind:z.enum(['image','model','backup']),size:z.number().int().positive().max(1024*1024*1024)}],
    ['transfer_append','read','Append at most 256 KiB of base64 bytes at the acknowledged offset.',{transferId:z.uuid(),offset:page.offset,base64:z.string().max(349528)}],
    ['transfer_read','read','Download the next bounded archive chunk.',{transferId:z.uuid(),offset:page.offset}],
    ['transfer_release','read','Discard this connection\'s temporary upload/download and free its quota; does not remove published files.',{transferId:z.uuid()}],
    ['image_import','images','Validate and publish a completed image upload to the assigned images folder.',{transferId:z.uuid(),id,expectedRevision:expected}],
    ['backup_export','read','Export selected versioned files/directories to a streamed ZIP (maximum 1 GiB).',{files:z.array(file).min(1).max(200)}],
    ['backup_preview','read','Inspect a completed ZIP upload and get exact target revisions before import.',{transferId:z.uuid()}],
    ['backup_import','edit','Import the inspected ZIP into this workspace only. Replacement requires replace permission. An error reports already-applied entries.',{transferId:z.uuid(),files:z.array(target).min(1).max(10000)}],
    ['analysis_check','run','Read a 3D configuration (dimension: 3) and its model files as the solver does, without a run: errors in the YAML, missing files, the material of every part, warnings. ok false comes with error or problems.',{config:file,library:file.optional()}],
    ['analysis_start','run','Start an async analysis from fixed versioned inputs. A 2D analysis needs image. A 3D one (dimension: 3) takes no image: its YAML names the model files; meshOnly true builds and checks the mesh with a memory estimate, without solving. File references inside YAML must be workspace IDs (models/NAME.step, images/NAME.png). Retrying the same key does not launch twice.',{config:file,image:file.optional(),library:file.optional(),meshOnly:z.boolean().optional(),idempotencyKey:z.string().min(1).max(128)}],
    ['analysis_list','read','List this workspace\'s automation analyses, including interrupted records.',{}],
    ['analysis_get','read','Get owned job progress, convergence/warnings and bounded log tail.',{jobId:z.uuid()}],
    ['analysis_cancel','cancel','Request cancellation of a job in this workspace.',{jobId:z.uuid()}],
    ['analysis_resume','run','Resume held queued jobs in this workspace after a server restart. Interrupted computations are not resumed.',{}],
    ['result_summary','read','Get conditions, recorded convergence/warnings and available Az steps; for FEM results also the run report (fem_report.json) and mesh checks (Mesh/mesh.json: quality, size_control, per-material element edges and angles). 3D results: the run report, the torque over the steps (motion instead for a model without a rotor: co-energy and the places of the moved parts), the forces on the parts with calc_force (Forces/forces.csv: mean and peak-to-peak [x, y, z]) and the steps with fields. iron_loss: the loss over one period per material and in total (2D: W per metre of depth; per harmonic in IronLoss/harmonics.csv), null without it. Unknown convergence is never reported as success.',{id,...page}],
    ['result_field3d_slice','read','Draw a plane through a 3D result as a PNG picture with its numbers (range, peak, minimum/mean/maximum per material). The field loss_density (iron loss) belongs to the run, not to a step. Without step: the last step with fields, or the mesh of a mesh-only run (field material). position [m] along axis, default the middle of the mesh; bounds [m]: the window [low, high, low, high] of the two other axes; component r/t: radial/tangential about the z axis.',{id,step,field:field3d.default('B'),component:z.enum(COMPONENTS).default('magnitude'),axis:z.enum(['x','y','z']).default('z'),position:number.optional(),bounds:z.array(number).length(4).optional(),range:z.array(number).length(2).optional(),width:z.number().int().min(200).max(1200).default(640)}],
    ['result_field3d_sample','read','Field values of a 3D result at points [x, y, z] in metres, or on a circle about the z axis (the air gap, say): count points from start_deg over span_deg. Vectors come with radial and tangential parts (Br, Bt).',{id,step,fields:z.array(field3d).min(1).max(8).default(['B']),points:z.array(z.array(number).length(3)).min(1).max(200).optional(),circle:z.object({radius:number.positive(),z:number,count:z.number().int().min(1).max(720).default(72),start_deg:number.default(0),span_deg:number.default(360)}).strict().optional()}],
    ['results_table','read','Read a bounded row/column window of a CSV field or waveform; no full-matrix buffering.',{id,row:page.offset,rows:z.number().int().min(1).max(200).default(50),column:page.offset,columns:z.number().int().min(1).max(200).default(20)}],
    ['result_description','edit','Set a result description without changing calculation data.',{id,content:z.string().max(8192),expectedRevision:expected}]
];
const meta=z.object({id,name:z.string(),kind:z.enum(['file','directory']),size:z.number(),modified:z.string(),revision}).passthrough();
const job=z.object({jobId:z.string(),resultId:id,status:z.string(),progress:z.number(),completed:z.boolean(),converged:z.boolean(),warning:z.boolean()}).passthrough();
const transfer=z.object({transferId:z.uuid(),size:z.number(),chunkBytes:z.number(),expires:z.string()}).passthrough();
const solver=z.object({available:z.boolean()}).passthrough();
const strings=z.array(z.string());
const outputs={
    workspace_status:z.object({workspace:z.string(),permissions:z.array(z.string()),jobs:z.array(job),solver2d:solver,solver3d:solver}),
    files_stat:meta,files_rename:meta,yaml_write:meta,model_write:meta,image_import:meta,model_import:meta,result_description:meta,
    files_read:meta.extend({offset:z.number(),nextOffset:z.number().nullable(),encoding:z.enum(['utf8','base64']),content:z.string()}),
    files_list:z.object({items:z.array(z.object({id,kind:z.enum(['file','directory']),name:z.string(),size:z.number().nullable(),modified:z.string()})),total:z.number(),nextOffset:z.number().nullable()}),
    files_delete:z.object({deleted:id,permanent:z.literal(true),bytes:z.number()}),
    config_reference:z.object({document:z.string(),section:z.string().optional(),sections:z.array(z.object({section:z.string(),level:z.number(),characters:z.number()})).optional(),content:z.string().nullable(),nextOffset:z.number().nullable()}),
    yaml_template:z.object({content:z.string(),model:z.object({id,content:z.string()}).optional()}),
    model_inspect:z.object({}).passthrough(),
    analysis_check:z.object({ok:z.boolean(),error:z.string().optional(),warnings:strings.optional(),problems:strings.optional()}).passthrough(),
    yaml_inspect:z.object({version:z.number(),valid:z.boolean(),diagnostics:z.array(z.object({row:z.number(),column:z.number(),type:z.string(),text:z.string()}).passthrough())}).passthrough(),
    image_info:z.object({width:z.number(),height:z.number(),uniqueColors:z.number(),colors:z.array(z.object({rgb:z.array(z.number()),count:z.number()})),truncated:z.boolean()}),
    image_process:z.object({id:id.optional(),revision:revision.optional()}).passthrough(),
    transfer_begin:transfer,backup_export:transfer,
    transfer_append:z.object({transferId:z.uuid(),received:z.number(),ready:z.boolean()}),
    transfer_read:z.object({base64:z.string(),size:z.number(),nextOffset:z.number().nullable()}),
    transfer_release:z.object({released:z.uuid()}),
    backup_preview:z.object({files:z.array(z.object({id,size:z.number(),expectedRevision:expected})),permanentReplacement:z.boolean()}),
    backup_import:z.object({applied:z.array(id)}),
    analysis_start:job,analysis_get:job.extend({logTail:z.array(z.string())}),analysis_cancel:job.extend({logTail:z.array(z.string())}),analysis_list:z.object({jobs:z.array(job)}),analysis_resume:z.object({jobs:z.array(job)}),
    result_summary:z.object({id,status:z.string(),converged:z.boolean().nullable(),conditions:z.unknown(),steps:z.array(z.number()),totalSteps:z.number(),nextOffset:z.number().nullable(),warnings:z.array(z.string()),
        fem:z.object({report:z.unknown(),mesh:z.unknown().nullable(),problems:z.array(z.string()).optional()}).nullable(),torque:z.object({}).passthrough().nullable().optional(),motion:z.object({}).passthrough().nullable().optional(),forces:z.object({}).passthrough().nullable().optional(),iron_loss:z.object({}).passthrough().nullable()}),
    result_field3d_slice:z.object({id,file:id,step:z.number().nullable(),field:z.string()}).passthrough(),
    result_field3d_sample:z.object({id,file:id,step:z.number().nullable(),columns:strings,units:z.record(z.string(),z.string()),rows:z.array(z.array(z.union([z.number(),z.string(),z.null()]))),outside:z.number()}),
    results_table:z.object({row:z.number(),column:z.number(),rows:z.array(z.array(z.string())),nextRow:z.number().nullable()})
};
function template(kind) {
    if(kind==='materials')return schema.snippets?.lib_file_template?.snippet || 'material_presets:\n  air:\n    mu_r: 1.0\n';
    const bc={type:'dirichlet',value:0};
    if(kind==='fem'||kind==='fem_polar')return `# Starter FEM model (${kind==='fem'?'cartesian':'polar'}; materials, formulas and transient as for the FDM). mesh_only builds and checks the mesh\n`+
        '# (Mesh/mesh.png, Mesh/mesh.json, fem_report.json) without solving; set it to false to solve. With calc_force\n'+
        '# materials the mesh is refined until the forces change by less than refinement.force_tolerance.\n'+
        '# Element sizes: mesh.min_spacing / max_spacing [m], mesh.max_growth_ratio (e.g. 1.3, grading from the\n'+
        '# interfaces) and materials.<name>.fem_max_spacing [m] (finer or coarser inside one material).\n'+
        template(kind==='fem'?'cartesian':'polar').replace(/^#.*\n/,'')+yaml.dump({solver:{engine:'fem',fem:{mesh_only:true,mesh:{min_angle_deg:25}}}});
    return '# Starter model: set RGB materials and physical dimensions before running.\n'+yaml.dump({coordinate_system:kind,mesh:{dx:0.001,dy:0.001},
        ...(kind==='polar'?{polar_domain:{r_start:0.01,r_end:0.1,r_orientation:'horizontal',theta_range:'2*pi'},polar_boundary_conditions:{inner:bc,outer:bc,theta_min:{type:'periodic',value:1},theta_max:{type:'periodic',value:1}}}:{boundary_conditions:{left:bc,right:bc,top:bc,bottom:bc}}),
        materials:{air:{rgb:[255,255,255],mu_r:1,jz:0}},nonlinear_solver:{enabled:false},transient:{enabled:false}}, {noRefs:true});
}
async function table(ws,input) {
    if(!input.id.startsWith('results/')||!input.id.endsWith('.csv'))fail('INVALID_INPUT','Expected a results CSV file');
    const stream=fs.createReadStream(await ws.resolve(input.id));
    const rows=[];let index=0,pending=''; stream.setEncoding('utf8');
    const row = line => {
        if(index++<input.row)return;
        rows.push(line.replace(/\r$/,'').split(',').slice(input.column,input.column+input.columns));
    };
    try {
        for await(const chunk of stream) {
            pending+=chunk;
            let newline;
            while((newline=pending.indexOf('\n'))>=0) {
                if(newline>4*1024*1024)fail('LIMIT_EXCEEDED','CSV row exceeds limit');
                row(pending.slice(0,newline));pending=pending.slice(newline+1);
                if(rows.length>=input.rows)break;
            }
            if(rows.length>=input.rows)break;
            if(pending.length>4*1024*1024)fail('LIMIT_EXCEEDED','CSV row exceeds limit');
        }
        if(pending && rows.length<input.rows)row(pending);
    } finally {stream.destroy();}
    return {row:input.row,column:input.column,rows,nextRow:rows.length===input.rows?input.row+rows.length:null};
}
async function execute(name,input,actor,services) {
    if(!(await services.backend.workspaceEnabled?.(actor.user) ?? true)) fail('FORBIDDEN','Workspace is unassigned or disabled',403);
    const ws=new Workspace(services.base,actor.user,{guard:actor.guard,busy:id=>services.jobs.busy(actor.user,id)});
    switch(name) {
        case 'workspace_status': return {workspace:actor.user,permissions:actor.permissions??services.access.state.connections.find(c=>c.id===actor.id).permissions,jobs:services.jobs.list(actor.user),
            solver2d:{available:!!services.backend.solverStatus?.().available},solver3d:await services.solver3d.capabilities()};
        case 'files_list': return ws.list(input);
        case 'files_stat': return ws.describe(input.id);
        case 'files_read': return ws.read(input.id,input);
        case 'yaml_inspect': return core.inspect(input.content,schema,yaml);
        case 'config_reference': return configReference(services.base,input);
        case 'yaml_template': return input.kind==='fem3d'?machineTemplate():input.kind==='fem3d_cad'?cadTemplate():{content:template(input.kind)};
        case 'yaml_write': {
            if(!/^(configs|libraries)\/[^/]+\.ya?ml$/.test(input.id))fail('INVALID_INPUT','Expected a configuration or material YAML file');
            if(Buffer.byteLength(input.content)>100*1024)fail('LIMIT_EXCEEDED','YAML limit is 100 KiB');
            yaml.load(input.content);return ws.write(input.id,Buffer.from(input.content),input.expectedRevision);
        }
        case 'model_write': {
            if(!MODEL_ID.test(input.id)||!/\.json$/i.test(input.id))fail('INVALID_INPUT','Expected a section file ID, such as models/machine.json');
            const content=Buffer.from(input.content);
            if(content.length>512*1024)fail('LIMIT_EXCEEDED','Section text is limited to 512 KiB here; upload a larger file with transfer_begin');
            parseModelJSON(input.content);return ws.write(input.id,content,input.expectedRevision);
        }
        case 'model_import': return services.transfers.model(actor,ws,input);
        case 'model_inspect': {
            if(!MODEL_ID.test(input.id))fail('INVALID_INPUT','Expected a 3D model file ID, such as models/motor.step');
            const {ok,error,...model}=await services.solver3d.inspect(ws,input.id);
            if(!ok)fail('INVALID_MODEL',error||'The model could not be read');
            return {id:input.id,...model};
        }
        case 'files_rename': {
            const result=/^results\/[^/]+$/;
            if(result.test(input.id)&&!result.test(input.targetId))fail('INVALID_PATH','A result stays directly in results: inside another one no list and no job would find it');
            const renamed=await ws.rename(input.id,input.targetId,input.revision);
            // As on the Files page: the job of a result keeps leading to it.
            if(result.test(input.id))try {await services.jobs.renameResult?.(actor.user,input.id,input.targetId);}
            catch {return {...renamed,warning:'The folder was renamed, but job history could not be updated.'};}
            return renamed;
        }
        case 'files_delete': return ws.remove(input.id,input.revision);
        case 'image_info': return services.images.info(ws,input.id);
        case 'image_process': return services.images.process(ws,input);
        case 'transfer_begin': return services.transfers.begin(actor,ws,input.kind,input.size);
        case 'transfer_append': return services.transfers.append(actor,input);
        case 'transfer_read': return services.transfers.read(actor,input);
        case 'transfer_release': return services.transfers.release(actor,input.transferId);
        case 'image_import': return services.transfers.image(actor,ws,input);
        case 'backup_export': return services.transfers.export(actor,ws,input);
        case 'backup_preview': return services.transfers.preview(actor,ws,input);
        case 'backup_import': return services.transfers.import(actor,ws,input);
        case 'analysis_check': return services.jobs.check(actor,input);
        case 'analysis_start': return services.jobs.start(actor,input);
        case 'analysis_list': return {jobs:services.jobs.list(actor.user)};
        case 'analysis_get': return services.jobs.get(actor.user,input.jobId);
        case 'analysis_cancel': return services.jobs.cancel(actor.user,input.jobId,actor.guard);
        case 'analysis_resume': return {jobs:await services.jobs.resume(actor.user)};
        case 'result_summary': {
            if(!/^results\/[^/]+$/.test(input.id))fail('INVALID_INPUT','Expected a result directory ID');
            await ws.resolve(input.id);
            const state=services.jobs.list(actor.user).find(job=>job.resultId===input.id);
            let conditions=null;
            try {const data=await ws.read(`${input.id}/conditions.json`,{text:true,length:524288});if(data.nextOffset!==null)fail('LIMIT_EXCEEDED','Conditions exceed 512 KiB');conditions=JSON.parse(data.content);}
            catch(e){if(e.code!=='ENOENT')throw e;}
            const fem=await femSummary(ws,input.id),three=isFem3dReport(fem?.report)||state?.dimension===3;
            if(three)return summary3d(ws,input,state,fem&&{...fem,report:await services.jobs.scrubReport(actor.user,fem.report)});
            const steps=new Set();let offset=0;
            do {
                const list=await ws.list({prefix:`${input.id}/Az`,offset,limit:200});
                for(const file of list.items){const match=/^step_(\d+)\.(csv|tiff)$/.exec(file.name);if(match)steps.add(Number(match[1]));}
                offset=list.nextOffset;
            }while(offset!==null);
            const ordered=[...steps].sort((a,b)=>a-b);
            // A FEM mesh-only run exits 0 without solving: no convergence to report.
            const meshOnly=fem?.report?.status==='mesh_only',loss=await ironLoss(ws,input.id);
            return {id:input.id,status:state?.status||'unknown',converged:state&&!meshOnly?state.converged:null,conditions,
                steps:ordered.slice(input.offset,input.offset+input.limit),totalSteps:ordered.length,nextOffset:input.offset+input.limit<ordered.length?input.offset+input.limit:null,
                warnings:[...(meshOnly?[]:!state?['No persisted convergence record: do not infer convergence from output files.']:state.warning||!state.converged?['These outputs are not certified as converged.']:[]),...(!conditions?['conditions.json is not available yet.']:[]),...femWarnings(fem),...loss?.warnings||[]],
                fem,iron_loss:loss};
        }
        case 'result_field3d_slice': {const {png,info}=await fieldSlice(ws,input);return {...info,picture:png};}
        case 'result_field3d_sample': return fieldSample(ws,{...input,fields:[...new Set(input.fields)]});
        case 'results_table': return table(ws,input);
        case 'result_description': {
            if(!/^results\/[^/]+$/.test(input.id))fail('INVALID_INPUT','Expected a result directory ID');
            return ws.write(`${input.id}/description.txt`,Buffer.from(input.content),input.expectedRevision);
        }
        default: fail('NOT_FOUND','Unknown operation',404);
    }
}
// The summary of a 3D result. The run's report is a record of its convergence; a run without one tells nothing.
async function summary3d(ws,input,state,fem) {
    const report=fem?.report||null,steps=[...(await fieldSteps(ws,input.id)).keys()];
    const converged=report?{ok:true,not_converged:false}[report.status]??null:null;
    return {id:input.id,status:state?.status||'unknown',converged,conditions:null,
        steps:steps.slice(input.offset,input.offset+input.limit),totalSteps:steps.length,nextOffset:input.offset+input.limit<steps.length?input.offset+input.limit:null,
        warnings:[...(report?fem3dWarnings(report):['fem_report.json is not available: the run has not ended, or it was stopped. Do not infer convergence from output files.']),...(fem?.problems||[]).map(p=>`3D: ${p}`)],
        fem,torque:await torqueSummary(ws,input.id),motion:await stepSummary(ws,input.id),forces:await forceSummary(ws,input.id),iron_loss:await ironLoss(ws,input.id)};
}
// FEM run report and mesh checks of a result, or null for FDM results. A file
// that is too large or not JSON is listed in problems (and the warnings): the
// rest of the summary stays usable.
const FEM_SUMMARY_LIMIT=524288; // the largest workspace read
async function femSummary(ws,id,limit=FEM_SUMMARY_LIMIT) {
    const json=async name=>{
        try {
            const data=await ws.read(`${id}/${name}`,{text:true,length:limit});
            if(data.nextOffset!==null)return {problem:`${name} exceeds ${limit>>10} KiB and was not read`};
            return {value:JSON.parse(data.content)};
        } catch(e) {
            if(e.code==='ENOENT')return {missing:true};
            if(e instanceof SyntaxError)return {problem:`${name} is not valid JSON`};
            throw e;
        }
    };
    const report=await json('fem_report.json');
    if(report.missing)return null;
    if(isFem3dReport(report.value))return {report:report.value,mesh:null}; // its mesh checks are in the report
    const mesh=await json('Mesh/mesh.json');
    const problems=[report.problem,mesh.problem].filter(Boolean);
    return {report:report.value??null,mesh:mesh.value??null,...(problems.length?{problems}:{})};
}
function femWarnings(fem) {
    if(!fem)return [];
    const r=fem.report||{},out=[];
    if(r.status==='mesh_only')out.push('FEM mesh-only run: no fields were solved. Check the mesh, then remove solver.fem.mesh_only to solve.');
    else if(r.status&&r.status!=='completed')out.push(`FEM run status ${r.status}${r.error?`: ${r.error}`:''}`);
    for(const p of fem.problems||[])out.push(`FEM: ${p}`);
    if(!fem.mesh&&r.mesh&&!(fem.problems||[]).some(p=>p.startsWith('Mesh/')))out.push('FEM mesh checks (Mesh/mesh.json) are missing.');
    if(r.solver?.force_not_converged_steps>0)out.push(`FEM forces did not converge to force_tolerance in ${r.solver.force_not_converged_steps} step(s): refine the mesh before relying on them.`);
    for(const issue of Array.isArray(fem.mesh?.issues)?fem.mesh.issues:[])out.push(`FEM mesh: ${issue}`);
    return out;
}
function createToolServer(invoke) {
    const server=new McpServer({name:'OpenMagFDM',version:PACKAGE_VERSION},{instructions:'Operate only on assigned workspace IDs. Never supply OS paths. Inspect revisions before writes; deletion is permanent. Editor validation is not physical validation. Nonconverged outputs are diagnostic, not converged solutions. '+
        '3D analyses (dimension: 3, rotating machines): workspace_status shows whether solver3d is there; read config_reference (document 3d) or start from yaml_template kind fem3d; store sections with model_write and CAD files with transfer_begin and model_import, and look into them with model_inspect; '+
        'then analysis_check, analysis_start with meshOnly true, result_summary and result_field3d_slice (field material) to verify geometry, materials and the memory estimate, and only then the full run. Lengths are metres in the YAML.'});
    for(const [name,permission,description,shape] of definitions) server.registerTool(name,{
        description,inputSchema:z.object(shape).strict(),outputSchema:outputs[name],
        annotations:{readOnlyHint:permission==='read'&&!name.startsWith('transfer_'),destructiveHint:['delete','edit','images'].includes(permission),openWorldHint:false}
    },input=>invoke(name,input,permission));
    return server;
}
// One operation with its permission and its audit record: {data, picture}, or {error} that may be shown to a client.
async function operate(name,input,permission,actor,services) {
    try {
        actor.guard(permission);
        const {picture,...data}=await execute(name,input,actor,services);
        services.access.audit(actor,name,input.id||input.jobId||null);
        return {data,picture};
    } catch(e) {
        const code=e instanceof WorkspaceError?e.code:(e.code==='ENOENT'?'NOT_FOUND':'OPERATION_FAILED');
        services.access.audit(actor,name,input.id||input.jobId||null,code);
        return {error:{code,message:e instanceof WorkspaceError?e.message:'Operation failed; check the input and local server diagnostics',...(e.applied?{applied:e.applied}:{})}};
    }
}
function serverFor(actor,services) {
    return createToolServer(async(name,input,permission)=>{
        const {data,picture,error}=await operate(name,input,permission,actor,services);
        if(error)return {isError:true,content:[{type:'text',text:JSON.stringify({error})}],structuredContent:{error}};
        // a picture (PNG) goes into the answer as an image, not into its data
        return {content:[{type:'text',text:JSON.stringify(data)},...(picture?[{type:'image',data:picture.toString('base64'),mimeType:'image/png'}]:[])],structuredContent:data};
    });
}
module.exports={definitions,outputs,execute,operate,createToolServer,serverFor,template,femSummary};
