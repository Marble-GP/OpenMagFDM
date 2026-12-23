import { basename } from "node:path";

import { isDeletedFile } from "./headfiles.mjs";

export function globToRegExp(glob) {
  let re = "";
  for (let i = 0; i < glob.length; i++) {
    const c = glob[i];
    if (c === "*") {
      if (glob[i + 1] === "*" && glob[i + 2] === "/") {
        // "**/" は 0 階層以上のディレクトリに一致する（"**/vendor/**" は "vendor/x" にも一致）
        re += "(?:.*/)?";
        i += 2;
      } else if (glob[i + 1] === "*") {
        re += ".*";
        i++;
      } else {
        re += "[^/]*";
      }
    } else if (c === "?") {
      re += "[^/]";
    } else {
      re += c.replace(/[.+^${}()|[\]\\]/g, "\\$&");
    }
  }
  return new RegExp(`^${re}$`);
}

export function isExcluded(path, patterns) {
  return patterns.some((pattern) => {
    const target = pattern.includes("/") ? path : basename(path);
    return globToRegExp(pattern).test(target);
  });
}

/**
 * git が引用符で囲んだパス（"a/\346\227\245.txt" など）を元の文字列に戻す。
 * 非 ASCII 文字は UTF-8 のバイト列が 8 進数（\ooo）で表記されるため、バイト列として復元してから復号する。
 */
export function unquoteGitPath(s) {
  if (!(s.length >= 2 && s.startsWith('"') && s.endsWith('"'))) return s;
  const bytes = [];
  const body = s.slice(1, -1);
  const esc = { a: 7, b: 8, t: 9, n: 10, v: 11, f: 12, r: 13, '"': 34, "\\": 92 };
  for (let i = 0; i < body.length; i++) {
    const c = body[i];
    if (c !== "\\") { bytes.push(...Buffer.from(c, "utf8")); continue; }
    const oct = body.slice(i + 1, i + 4);
    if (/^[0-3][0-7]{2}$/.test(oct)) { bytes.push(parseInt(oct, 8)); i += 3; continue; }
    const n = body[i + 1];
    bytes.push(esc[n] ?? n.charCodeAt(0));
    i += 1;
  }
  return Buffer.from(bytes).toString("utf8");
}

const stripSide = (p) => p.replace(/^[ab]\//, "");

// 1 ファイル分の差分から、変更後のパス（削除の場合は変更前のパス）を求める
function diffPath(text) {
  const line = (re) => text.match(re)?.[1]?.replace(/\t$/, "");
  const plus = line(/^\+\+\+ (.+)$/m);
  const minus = line(/^--- (.+)$/m);
  if (plus && plus !== "/dev/null") return stripSide(unquoteGitPath(plus));
  if (minus && minus !== "/dev/null") return stripSide(unquoteGitPath(minus));
  // バイナリ・モード変更・名前の変更のみの場合は ---/+++ 行がない
  const renameTo = line(/^rename to (.+)$/m);
  if (renameTo) return unquoteGitPath(renameTo);
  const head = text.match(/^diff --git (.+)$/m)?.[1] ?? "";
  const quoted = head.match(/^("(?:[^"\\]|\\.)*"|\S+) ("(?:[^"\\]|\\.)*")$/) ?? head.match(/^("(?:[^"\\]|\\.)*") (.+)$/);
  if (quoted) return stripSide(unquoteGitPath(quoted[2]));
  const plain = head.match(/^a\/(.+?) b\/(.+)$/);
  return plain ? plain[2] : "";
}

export function splitDiff(diff) {
  return diff
    .split(/^(?=diff --git )/m)
    .filter(Boolean)
    .map((text) => ({ path: diffPath(text), text }));
}

/** excludeDeletedPaths は、差分上で削除されたファイルにだけ適用する */
export function filterDiff(diff, excludePaths, excludeDeletedPaths = []) {
  const files = splitDiff(diff);
  const deleted = new Set(files.filter((file) => isDeletedFile(splitHunks(file.text).header)).map((file) => file.path));
  const kept = files.filter((file) => !isExcluded(file.path, excludePaths) &&
    !(deleted.has(file.path) && isExcluded(file.path, excludeDeletedPaths)));
  return {
    text: kept.map((file) => file.text).join(""),
    total: files.length,
    excluded: files.length - kept.length,
    // PR で削除されるファイル（除外したものも含む）
    deletedFiles: [...deleted],
  };
}

/**
 * レビューする範囲を、パスの指定で絞る。paths があれば一致するファイルだけ、skip に一致するファイルは除く。
 * ルート直下のファイル名が別のディレクトリの同名ファイルに一致しないよう、常にパス全体で比べる。
 */
export function selectFiles(diff, { paths = [], skip = [] } = {}) {
  const match = (patterns, path) => patterns.some((pattern) => globToRegExp(pattern).test(path));
  const files = splitDiff(diff);
  const kept = files.filter((file) => (paths.length === 0 || match(paths, file.path)) && !match(skip, file.path));
  const unmatched = [...paths, ...skip].filter((pattern) => !files.some((file) => match([pattern], file.path)));
  return { text: kept.map((file) => file.text).join(""), files: kept.length, total: files.length, unmatched };
}

export function truncateText(text, maxChars) {
  if (text.length <= maxChars) return { text, truncated: false };
  return { text: `${text.slice(0, maxChars)}\n\n... (差分は上限のため切り捨てました)\n`, truncated: true };
}

// 依存ライブラリの取り込み（vendoring）など、レビューしても意味のない差分の既定除外パターン
export const DEFAULT_EXCLUDE_PATHS = [
  "package-lock.json", "yarn.lock", "pnpm-lock.yaml", "*.min.js", "*.map",
  "**/third_party/**", "**/vendor/**", "**/node_modules/**",
];

const CUT_MARKER = "\n... (このハンクは長すぎるため途中で切り捨てました)\n";

// 1 ファイル分の差分を、ヘッダ（最初の @@ より前）とハンクに分ける
export function splitHunks(fileText) {
  const m = fileText.match(/^@@ /m);
  if (!m) return { header: fileText, hunks: [] };
  const header = fileText.slice(0, m.index);
  const hunks = fileText.slice(m.index).split(/^(?=@@ )/m).filter(Boolean);
  return { header, hunks };
}

// 行境界で maxChars 以内に切る（1 行が長すぎる場合のみ行の途中で切る）
function cutAtLine(text, maxChars) {
  if (text.length <= maxChars) return text;
  const slice = text.slice(0, maxChars);
  const nl = slice.lastIndexOf("\n");
  return nl > 0 ? slice.slice(0, nl + 1) : slice;
}

const HUNK_HEADER = /^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(.*)$/;
const LINE_CUT_MARKER = " ... (この行は長すぎるため途中で切り捨てました)";

/**
 * 上限を超える 1 ハンクを、行単位で maxChars 以内の小ハンクに分ける。
 * 各小ハンクには行番号を計算し直したハンクヘッダを付けるため、分けた後も行番号で指摘できる。
 * 1 行だけで上限を超える場合（minify されたコードなど）のみ、その行を途中で切り、cut とする。
 * 戻り値: [{ text, cut }]
 */
export function splitHunk(hunk, maxChars) {
  if (hunk.length <= maxChars) return [{ text: hunk, cut: false }];
  const nl = hunk.indexOf("\n");
  const headLine = nl >= 0 ? hunk.slice(0, nl) : hunk;
  const m = headLine.match(HUNK_HEADER);
  if (!m) return [{ text: cutAtLine(hunk, maxChars - CUT_MARKER.length) + CUT_MARKER, cut: true }];
  const context = m[5];
  let oldLine = Number(m[1]);
  let newLine = Number(m[3]);
  const lines = hunk.slice(nl + 1).split(/(?<=\n)/);

  const out = [];
  let seg = [];
  let segLen = 0;
  let segOld = oldLine;
  let segNew = newLine;
  let segCut = false;
  let oldCount = 0;
  let newCount = 0;
  const headerFor = (os, oc, ns, nc) =>
    `@@ -${oc === 0 ? Math.max(0, os - 1) : os},${oc} +${nc === 0 ? Math.max(0, ns - 1) : ns},${nc} @@${context}\n`;
  // ヘッダ行の長さは行番号の桁数で変わるため、元のヘッダ + 余裕を見込む
  // 元のヘッダで件数が省略されていても（"@@ -1 +1 @@"）、",N" の追加と行番号の桁増えに足りる余裕を取る
  const headerReserve = headLine.length + 48;
  // 分割位置の直後に来る "\ No newline at end of file" 行（約 30 文字）も収まるよう余裕を取る
  const lineBudget = maxChars - headerReserve - 40;
  const flush = () => {
    if (seg.length === 0) return;
    out.push({ text: headerFor(segOld, oldCount, segNew, newCount) + seg.join(""), cut: segCut });
    seg = []; segLen = 0; segCut = false; oldCount = 0; newCount = 0;
    segOld = oldLine; segNew = newLine;
  };
  for (let line of lines) {
    let lineCut = false;
    if (line.length > lineBudget) {
      line = line.slice(0, Math.max(1, lineBudget - LINE_CUT_MARKER.length - 1)) + LINE_CUT_MARKER + "\n";
      lineCut = true;
    }
    // "\ No newline at end of file" は直前の行の注記なので、その前では分けない
    if (segLen + line.length > lineBudget && line[0] !== "\\") flush();
    seg.push(line);
    segLen += line.length;
    segCut = segCut || lineCut;
    const tag = line[0];
    if (tag === " " || tag === "\n") { oldLine++; newLine++; oldCount++; newCount++; }
    else if (tag === "-") { oldLine++; oldCount++; }
    else if (tag === "+") { newLine++; newCount++; }
    // "\ No newline at end of file" は行番号に数えない
  }
  flush();
  return out;
}

/**
 * 1 ファイルの差分を maxChars 以内の断片に分ける。
 * 収まる場合は 1 断片。収まらない場合はハンク単位で分け、各断片にファイルヘッダを付ける。
 * 1 ハンクだけで収まらない場合は、そのハンクを行単位の小ハンクに分ける（内容は捨てない）。
 */
export function splitFileDiff(file, maxChars) {
  if (file.text.length <= maxChars) {
    return [{ path: file.path, text: file.text, part: 1, parts: 1, cut: false }];
  }
  const { header, hunks } = splitHunks(file.text);
  const budget = maxChars - header.length;
  if (hunks.length === 0 || budget < 400) {
    // ヘッダだけで上限近い（巨大なバイナリ/リネーム情報など）: 先頭だけを使う
    return [{ path: file.path, text: cutAtLine(file.text, maxChars - CUT_MARKER.length) + CUT_MARKER, part: 1, parts: 1, cut: true }];
  }
  const pieces = [];
  let cur = "";
  let cut = false;
  const flush = () => {
    if (cur) pieces.push({ text: header + cur, cut });
    cur = ""; cut = false;
  };
  for (const sub of hunks.flatMap((h) => splitHunk(h, budget))) {
    if (cur && cur.length + sub.text.length > budget) flush();
    cur += sub.text;
    cut = cut || sub.cut;
  }
  flush();
  return pieces.map((p, i) => ({ path: file.path, text: p.text, part: i + 1, parts: pieces.length, cut: p.cut }));
}

/**
 * 差分全体を、1 回のレビューで扱える maxChars 以内の塊（chunk）に分ける。
 * - ファイル単位で順に詰め、1 ファイルが上限を超える場合はハンク単位で分割する。
 * - 塊が maxChunks を超えた分はレビューせず、skipped に記録する。
 * 戻り値:
 *   chunks:        [{ text, entries: [{ path, part, parts, cut }] }]
 *   skippedFiles:  1 断片もレビューされないファイル
 *   partialFiles:  一部の断片だけがレビューされた、またはハンクを切り捨てたファイル
 */
export function buildChunks(diffText, { maxChars, maxChunks }) {
  const files = splitDiff(diffText);
  const pieces = files.flatMap((f) => splitFileDiff(f, maxChars));

  const all = [];
  let cur = null;
  for (const p of pieces) {
    if (!cur || cur.text.length + p.text.length > maxChars) {
      cur = { text: "", entries: [] };
      all.push(cur);
    }
    cur.text += p.text;
    cur.entries.push({ path: p.path, part: p.part, parts: p.parts, cut: p.cut });
  }

  const chunks = all.slice(0, maxChunks);
  const reviewed = new Map(); // path -> レビューした断片数
  const cutPaths = new Set();
  for (const c of chunks) {
    for (const e of c.entries) {
      reviewed.set(e.path, (reviewed.get(e.path) ?? 0) + 1);
      if (e.cut) cutPaths.add(e.path);
    }
  }
  const totalParts = new Map(pieces.map((p) => [p.path, p.parts]));
  const skippedFiles = [];
  const partialFiles = [];
  for (const f of files) {
    const n = reviewed.get(f.path) ?? 0;
    if (n === 0) skippedFiles.push(f.path);
    else if (n < totalParts.get(f.path) || cutPaths.has(f.path)) partialFiles.push(f.path);
  }
  return { chunks, totalChunks: all.length, skippedFiles, partialFiles, files: files.map((f) => f.path) };
}
