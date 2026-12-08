// PR 適用後（head コミット）のファイルを、エージェントが読める場所にテキストとして置く。
//
// - Actions ではベースコミットだけをチェックアウトしているため、PR で追加・変更された
//   ファイルの中身はそのままでは読めない。分割レビューの各パートや統合パスが
//   他の実装を確認できるよう、変更ファイルの PR 適用後の内容を取得する。
// - 取得は信頼済みの gh（GitHub API）で行い、ファイルは書き出すだけで実行しない。
// - OpenCode が設定や指示として読み込む可能性のあるファイル（.opencode/, AGENTS.md 等）や、
//   エージェントが読めない秘密情報系のファイルは置かない。
import { mkdirSync, writeFileSync } from "node:fs";
import { dirname, join, resolve, sep } from "node:path";

import { sh as defaultSh } from "./shell.mjs";

export const MAX_HEAD_FILE_BYTES = 1_000_000;
export const MAX_HEAD_TOTAL_BYTES = 20_000_000;
// 指示文に列挙できる件数（prompt.mjs の MAX_LISTED_FILES）と揃える。
// 列挙されない取得済みファイルがあると、エージェントが PR 適用前の内容を読んでしまうため
export const MAX_HEAD_FILES = 200;
// 1 ファイルの取得にかける時間の上限
const FETCH_TIMEOUT_MS = 30 * 1000;

const BLOCKED_SEGMENTS = [/^\.opencode$/i, /^\.claude$/i, /^\.git$/i, /^\.github$/i, /^\.prbot$/i];
const BLOCKED_NAMES = [
  /^AGENTS\.md$/i, /^CLAUDE\.md$/i, /^opencode\.jsonc?$/i,
  /\.env$/i, /\.env\..*/i, /\.pem$/i, /\.key$/i,
];

/** 置いてよいパスか（パストラバーサルや設定ファイルを拒否） */
export function isSafeHeadPath(path) {
  if (typeof path !== "string" || path === "" || path.length > 500) return false;
  if (path.startsWith("/") || path.startsWith("\\") || /^[A-Za-z]:/.test(path)) return false;
  if (/[\0\r\n]/.test(path)) return false;
  const segs = path.split(/[\\/]/);
  if (segs.some((s) => s === "" || s === "." || s === "..")) return false;
  if (segs.slice(0, -1).some((s) => BLOCKED_SEGMENTS.some((re) => re.test(s)))) return false;
  if (BLOCKED_SEGMENTS.some((re) => re.test(segs[0]))) return false;
  const name = segs[segs.length - 1];
  if (BLOCKED_NAMES.some((re) => re.test(name))) return false;
  return true;
}

/** 差分上で削除されたファイルか */
export function isDeletedFile(fileDiffText) {
  return /^deleted file mode /m.test(fileDiffText) || /^\+\+\+ \/dev\/null$/m.test(fileDiffText);
}

/**
 * GitHub API の contents パス用にエンコードする。
 * encodeURIComponent が残す !'()* も符号化し、Windows のシェル経由でも特殊文字が残らないようにする。
 */
export function encodeRepoPath(path) {
  return path.split("/").map((s) => encodeURIComponent(s).replace(/[!'()*]/g, (c) => `%${c.charCodeAt(0).toString(16).toUpperCase()}`)).join("/");
}

/**
 * PR 適用後のファイルを destDir 配下に書き出す。
 * files: [{ path, text }]（filterDiff 済みの splitDiff の結果）
 * 戻り値: { fetched: [path], skipped: [{ path, reason }] }
 */
export function fetchHeadFiles({ repo, sha, files, destDir, env, sh = defaultSh, deadline = Infinity, now = Date.now }) {
  const fetched = [];
  const skipped = [];
  if (!/^[0-9a-f]{7,64}$/i.test(String(sha ?? ""))) {
    return { fetched, skipped: files.map((f) => ({ path: f.path, reason: "head commit unknown" })) };
  }
  const root = resolve(destDir);
  let total = 0;
  for (const f of files) {
    if (fetched.length >= MAX_HEAD_FILES) { skipped.push({ path: f.path, reason: "too many files" }); continue; }
    if (isDeletedFile(f.text)) { skipped.push({ path: f.path, reason: "deleted" }); continue; }
    // サブモジュール（160000）とシンボリックリンク（120000）は通常のファイルとして取得しない
    if (/^(?:new file mode|new mode|index [0-9a-f]+\.\.[0-9a-f]+) (?:160000|120000)$/m.test(f.text)) {
      skipped.push({ path: f.path, reason: "submodule or symlink" }); continue;
    }
    if (!isSafeHeadPath(f.path)) { skipped.push({ path: f.path, reason: "not allowed" }); continue; }
    const out = resolve(join(root, f.path));
    if (!out.startsWith(root + sep)) { skipped.push({ path: f.path, reason: "not allowed" }); continue; }
    const left = deadline - now();
    if (left < 1000) { skipped.push({ path: f.path, reason: "time limit" }); continue; }
    // バイト列のまま受け取る（Shift_JIS など UTF-8 以外のテキストも壊さずに置く）
    const r = sh("gh", [
      "api", "-H", "Accept: application/vnd.github.raw",
      `repos/${repo}/contents/${encodeRepoPath(f.path)}?ref=${sha}`,
    ], { env, encoding: "buffer", maxBuffer: MAX_HEAD_FILE_BYTES + 1, timeout: Math.min(FETCH_TIMEOUT_MS, left) });
    if (r.error?.code === "ENOBUFS") { skipped.push({ path: f.path, reason: "too large" }); continue; }
    if (r.error?.code === "ETIMEDOUT" || (r.status === null && r.error)) { skipped.push({ path: f.path, reason: "fetch timed out" }); continue; }
    if (r.status !== 0 || r.error) { skipped.push({ path: f.path, reason: "fetch failed" }); continue; }
    const content = Buffer.isBuffer(r.stdout) ? r.stdout : Buffer.from(String(r.stdout), "utf8");
    const bytes = content.length;
    if (bytes > MAX_HEAD_FILE_BYTES) { skipped.push({ path: f.path, reason: "too large" }); continue; }
    if (content.includes(0)) { skipped.push({ path: f.path, reason: "binary" }); continue; }
    if (total + bytes > MAX_HEAD_TOTAL_BYTES) { skipped.push({ path: f.path, reason: "total size limit" }); continue; }
    mkdirSync(dirname(out), { recursive: true });
    writeFileSync(out, content);
    total += bytes;
    fetched.push(f.path);
  }
  return { fetched, skipped };
}
