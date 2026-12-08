import { basename } from "node:path";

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

export function splitDiff(diff) {
  return diff
    .split(/^(?=diff --git )/m)
    .filter(Boolean)
    .map((text) => {
      const match = text.match(/^diff --git a\/(.+?) b\/(.+)$/m);
      let path = match ? match[2].trim() : "";
      // git quotes paths containing special characters
      if (path.startsWith('"') && path.endsWith('"')) {
        path = path.slice(1, -1).replace(/\\(.)/g, "$1");
      }
      return { path, text };
    });
}

export function filterDiff(diff, excludePaths) {
  const files = splitDiff(diff);
  const kept = files.filter((file) => !isExcluded(file.path, excludePaths));
  return {
    text: kept.map((file) => file.text).join(""),
    total: files.length,
    excluded: files.length - kept.length,
  };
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

/**
 * 1 ファイルの差分を maxChars 以内の断片に分ける。
 * 収まる場合は 1 断片。収まらない場合はハンク単位で分け、各断片にファイルヘッダを付ける。
 * 1 ハンクだけで収まらない場合はそのハンクを切り捨てて partial とする。
 */
export function splitFileDiff(file, maxChars) {
  if (file.text.length <= maxChars) {
    return [{ path: file.path, text: file.text, part: 1, parts: 1, cut: false }];
  }
  const { header, hunks } = splitHunks(file.text);
  const budget = maxChars - header.length - CUT_MARKER.length;
  if (hunks.length === 0 || budget < 200) {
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
  for (const hunk of hunks) {
    let h = hunk;
    let hunkCut = false;
    if (h.length > budget) { h = cutAtLine(h, budget) + CUT_MARKER; hunkCut = true; }
    if (cur && cur.length + h.length > maxChars - header.length) flush();
    cur += h;
    cut = cut || hunkCut;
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
