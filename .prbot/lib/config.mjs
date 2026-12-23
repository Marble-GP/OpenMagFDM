import { readFileSync, writeFileSync, existsSync } from "node:fs";
import { resolve } from "node:path";

export const REPO_PATTERN = /^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/;
export const MODEL_PATTERN = /^[A-Za-z0-9_.-]+\/[A-Za-z0-9_./:-]+(#\w+)?$/;
export const MAX_CHUNKS_LIMIT = 40;

/** OpenCode の最大実行回数（分割レビュー + 統合パス） */
export function maxOpencodeRuns({ maxChunks = 5, integrate = true } = {}) {
  return maxChunks + (integrate !== false && maxChunks > 1 ? 1 : 0);
}

/** 生成するワークフローのジョブ全体のタイムアウト（分）。OpenCode の最大実行回数ぶん確保する */
export function workflowTimeoutMinutes({ timeoutMinutes = 15, maxChunks = 5, integrate = true } = {}) {
  // OpenCode 実行 × 回数 + セットアップ等の余裕。GitHub ホストランナーの上限 360 分を超えない
  return Math.min(360, timeoutMinutes * maxOpencodeRuns({ maxChunks, integrate }) + 15);
}

export function defaultConfig() {
  return {
    language: "ja",
    skipDrafts: true,
    maxDiffChars: 120000,
    excludePaths: [],
    // PR で削除されたときだけレビュー対象外にするパス（変更されたときはレビューする）
    excludeDeletedPaths: [],
    timeoutMinutes: 15,
    // 差分が maxDiffChars を超えたときに分割してレビューする最大回数（OpenCode の実行回数）
    maxChunks: 5,
    // 分割した場合に、全パートの結果を突き合わせる統合パスを 1 回実行する
    integrate: true,
    // PR 適用後の変更ファイルを取得し、エージェントが他の実装を読めるようにする
    fetchHeadFiles: true,
  };
}

export function validateConfig(config) {
  if (typeof config.repo !== "string" || !REPO_PATTERN.test(config.repo)) {
    throw new Error("設定の repo は owner/name 形式で指定してください");
  }
  if (typeof config.model !== "string" || !MODEL_PATTERN.test(config.model)) {
    throw new Error("設定の model は provider/model 形式で指定してください");
  }
  const merged = { ...defaultConfig(), ...config };
  if (!Array.isArray(merged.excludePaths) || !merged.excludePaths.every((p) => typeof p === "string")) {
    throw new Error("設定の excludePaths は文字列の配列で指定してください");
  }
  if (!Array.isArray(merged.excludeDeletedPaths) || !merged.excludeDeletedPaths.every((p) => typeof p === "string")) {
    throw new Error("設定の excludeDeletedPaths は文字列の配列で指定してください");
  }
  if (!Number.isInteger(merged.maxDiffChars) || merged.maxDiffChars < 1000) {
    throw new Error("設定の maxDiffChars は 1000 以上の整数で指定してください");
  }
  if (!Number.isInteger(merged.timeoutMinutes) || merged.timeoutMinutes < 1) {
    throw new Error("設定の timeoutMinutes は 1 以上の整数で指定してください");
  }
  if (!Number.isInteger(merged.maxChunks) || merged.maxChunks < 1 || merged.maxChunks > MAX_CHUNKS_LIMIT) {
    throw new Error(`設定の maxChunks は 1 以上 ${MAX_CHUNKS_LIMIT} 以下の整数で指定してください`);
  }
  for (const key of ["integrate", "fetchHeadFiles"]) {
    if (typeof merged[key] !== "boolean") throw new Error(`設定の ${key} は true か false で指定してください`);
  }
  if (merged.secretName && !/^[A-Z_][A-Z0-9_]*$/.test(merged.secretName)) {
    throw new Error("設定の secretName は大文字英数字とアンダースコアで指定してください");
  }
  return merged;
}

export function loadConfig(path = ".prbot.json") {
  const full = resolve(path);
  if (!existsSync(full)) throw new Error(`設定ファイルが見つかりません: ${full}\n先に \`prbot init\` を実行してください。`);
  let raw;
  try {
    raw = JSON.parse(readFileSync(full, "utf8"));
  } catch (e) {
    throw new Error(`設定ファイルの JSON が不正です: ${full}\n${e.message}`);
  }
  return validateConfig(raw);
}

export function saveConfig(config, path = ".prbot.json") {
  writeFileSync(resolve(path), JSON.stringify(config, null, 2) + "\n", "utf8");
}
