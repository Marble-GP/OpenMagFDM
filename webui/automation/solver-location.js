'use strict';
const fs=require('node:fs');
const path=require('node:path');
const {fail}=require('./workspace');
function available(filename) {
    try {return fs.statSync(filename).isFile() && (process.platform==='win32' || (fs.accessSync(filename,fs.constants.X_OK),true));} catch {return false;}
}
function validate(filename) {
    if(typeof filename!=='string'||!path.isAbsolute(filename)||filename.includes('\0')||!available(filename) || (process.platform==='win32'&&!filename.toLowerCase().endsWith('.exe')))
        fail('INVALID_SOLVER','Specify an existing solver executable using its full path');
    return filename;
}
function locate(base,saved='',env=process.env.SOLVER_PATH) {
    const name=process.platform==='win32'?'MagFDMsolver.exe':'MagFDMsolver';
    const candidates=[path.join(base,name),path.join(base,'build','Release',name),path.join(base,'build',name)];
    const selected=env||saved||candidates.find(available)||candidates[0];
    return {path:selected,available:available(selected),source:env?'environment':saved?'saved':'automatic'};
}
// The 3D solver (an optional program): SOLVER3D_PATH, next to the 2D solver in use, or a build folder.
function locate3d(base,solver2d='',env=process.env.SOLVER3D_PATH) {
    const name=process.platform==='win32'?'MagFEM3D.exe':'MagFEM3D';
    const builds=['build','build_3d'].flatMap(folder=>[path.join(base,folder,'solver3d','Release',name),path.join(base,folder,'solver3d',name)]);
    const candidates=[path.join(base,name),...(solver2d?[path.join(path.dirname(solver2d),name)]:[]),...builds];
    const selected=env||candidates.find(available)||candidates[0];
    return {path:selected,available:available(selected),source:env?'environment':'automatic'};
}
module.exports={locate,locate3d,validate};
