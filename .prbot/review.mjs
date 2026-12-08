#!/usr/bin/env node
// prbot review runner
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { parseArgs } from "node:util";

import { loadConfig } from "./lib/config.mjs";
import { buildChunks, filterDiff } from "./lib/diff.mjs";
import { buildInstructions, buildReviewBody } from "./lib/prompt.mjs";
import { must, sh } from "./lib/shell.mjs";

// OpenCode 子プロセスへ渡してよい環境変数の許可リスト。
// GitHub のトークン（GH_TOKEN / GITHUB_TOKEN）やその他の GITHUB_* は決して渡さない。
const ENV_ALLOWLIST = [
  // 実行環境
  "PATH", "Path", "PATHEXT", "HOME", "USERPROFILE", "HOMEDRIVE", "HOMEPATH",
  "APPDATA", "LOCALAPPDATA", "TEMP", "TMP", "TMPDIR",
  "SystemRoot", "SYSTEMROOT", "windir", "ComSpec", "COMSPEC",
  "LANG", "LC_ALL", "LC_CTYPE", "TZ", "TERM", "NO_COLOR",
  // OpenCode の設定/認証情報の探索先
  "XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_CACHE_HOME", "XDG_STATE_HOME",
  "OPENCODE_CONFIG", "OPENCODE_CONFIG_DIR",
];

// プロバイダの API キーのみを許可する（GH_TOKEN 等は *_API_KEY ではないため除外される）
function isProviderKey(name) {
  return /_API_KEY$/.test(name) && !/^(GH|GITHUB)_/.test(name);
}

export function buildOpencodeEnv(model, source = process.env) {
  const env = {};
  for (const key of ENV_ALLOWLIST) {
    if (source[key] !== undefined) env[key] = source[key];
  }
  for (const [key, value] of Object.entries(source)) {
    if (isProviderKey(key) && value !== undefined) env[key] = value;
  }
  // 念のため: GitHub のトークンは絶対に含めない
  for (const key of Object.keys(env)) {
    if (/^(GH|GITHUB)_/.test(key) || key === "GH_TOKEN" || key === "GITHUB_TOKEN") {
      delete env[key];
    }
  }
  env.OPENCODE_MODEL = model;
  return env;
}

export async function runReview(options) {
  const config = loadConfig(options.config ?? ".prbot.json");
  const log = (m) => console.log(`[prbot] ${m}`);

  const pr = options.pr;
  if (!pr || !/^\d+$/.test(String(pr))) throw new Error("--pr <番号> を指定してください");

  // gh コマンドには GH_TOKEN を含む完全な環境を渡す（信頼済みツール）
  const ghEnv = process.env;

  const meta = JSON.parse(
    must("gh", ["pr", "view", String(pr), "--repo", config.repo, "--json",
      "number,title,body,author,isDraft,baseRefName,headRefName,additions,deletions,changedFiles"], { env: ghEnv }).stdout,
  );

  if (meta.isDraft && config.skipDrafts) {
    log(`PR #${meta.number} はドラフトのためスキップします`);
    return { skipped: true, reason: "draft" };
  }

  const rawDiff = must("gh", ["pr", "diff", String(pr), "--repo", config.repo], { env: ghEnv }).stdout;
  const filtered = filterDiff(rawDiff, config.excludePaths);
  if (!filtered.text.trim()) {
    log(`PR #${meta.number} にレビュー対象の差分がないためスキップします`);
    return { skipped: true, reason: "no-diff" };
  }
  // 差分が maxDiffChars を超える場合は、ファイル（必要ならハンク）単位で分割し、
  // 最大 maxChunks 回に分けてレビューする。先頭だけを切り出して残りを捨てることはしない。
  const plan = buildChunks(filtered.text, { maxChars: config.maxDiffChars, maxChunks: config.maxChunks });
  const total = plan.chunks.length;
  if (total > 1 || plan.skippedFiles.length > 0) {
    log(`差分 ${filtered.text.length} 文字を ${total} 回に分けてレビューします` +
      (plan.totalChunks > total ? `（必要回数 ${plan.totalChunks} 回のうち上限 maxChunks=${config.maxChunks} 回まで）` : ""));
  }
  if (plan.skippedFiles.length > 0) log(`上限を超えたためレビューしないファイル: ${plan.skippedFiles.join(", ")}`);
  if (plan.partialFiles.length > 0) log(`一部のみレビューするファイル: ${plan.partialFiles.join(", ")}`);

  // prbot 専用エージェント（.opencode/agents/prbot-review.md）を使用する。
  // 権限はこのエージェントにのみ適用され、開発セッションには影響しない。
  const agentFile = join(process.cwd(), ".opencode", "agents", "prbot-review.md");
  if (!existsSync(agentFile)) {
    throw new Error(
      ".opencode/agents/prbot-review.md が見つかりません。\n" +
      "`prbot init` を実行して生成し、コミットしてください。");
  }

  // 作業ファイルはリポジトリ内の .prbot/work/ に置く。
  // システムの一時ディレクトリを使うとエージェントの外部ディレクトリ参照が必要になるため、
  // プロジェクト内に閉じることで external_directory を全面拒否できる。
  const workRoot = join(process.cwd(), ".prbot", "work");
  mkdirSync(workRoot, { recursive: true });
  const workDir = mkdtempSync(join(workRoot, "run-"));
  try {
    // 全体の持ち時間。ワークフローのジョブタイムアウトより先に打ち切り、取れた結果だけでも投稿する
    const perRunMs = config.timeoutMinutes * 60 * 1000;
    const deadline = Date.now() + perRunMs * config.maxChunks;
    const parts = [];
    let lastFailure = "";
    for (let i = 0; i < total; i++) {
      const chunk = plan.chunks[i];
      const part = { index: i + 1, total, entries: chunk.entries };
      parts.push(part);
      const remaining = deadline - Date.now();
      if (remaining < 60 * 1000) {
        part.error = config.language === "en"
          ? "skipped because the overall time limit was reached"
          : "全体の制限時間に達したため実行しませんでした";
        log(`パート ${part.index}/${total}: ${part.error}`);
        continue;
      }
      // 1 パートごとにディレクトリを分け、添付ファイル名は常に instructions.md / diff.patch とする
      const partDir = join(workDir, `part-${part.index}`);
      mkdirSync(partDir);
      const instructionsPath = join(partDir, "instructions.md");
      const diffPath = join(partDir, "diff.patch");
      writeFileSync(instructionsPath, buildInstructions({
        language: config.language, meta, truncated: false, excludedFiles: filtered.excluded,
        chunk: { index: part.index, total, entries: chunk.entries, allFiles: plan.files },
      }), "utf8");
      writeFileSync(diffPath, chunk.text, "utf8");

      log(`PR #${meta.number} をレビュー中（model: ${config.model}）` +
        (total > 1 ? ` パート ${part.index}/${total}: ${chunk.entries.length} ファイル, ${chunk.text.length} 文字` : ""));
      // OpenCode には最小限の環境変数のみを渡す。
      // GH_TOKEN / GITHUB_TOKEN は含めないため、diff 経由のプロンプトインジェクションで
      // トークンを窃取・悪用されることはない。
      const run = sh("opencode", [
        "run", "--standalone", "--auto", "--agent", "prbot-review", "--model", config.model,
        "--file", instructionsPath, "--file", diffPath,
        "Follow the attached instructions and review the attached diff.",
      ], { timeout: Math.min(perRunMs, remaining), env: buildOpencodeEnv(config.model) });
      if (run.status !== 0 || run.error) {
        // 詳細（stderr）はジョブログにのみ出す。PR のコメントには載せない
        const timedOut = run.error?.code === "ETIMEDOUT" || run.status === null;
        lastFailure = `opencode run が失敗しました (${timedOut ? "タイムアウト" : `exit ${run.status}`}): ${run.stderr.trim().slice(-2000)}`;
        log(`パート ${part.index}/${total}: ${lastFailure}`);
        part.error = timedOut ? (config.language === "en" ? "timed out" : "タイムアウト") : `exit ${run.status}`;
        continue;
      }
      if (!run.stdout.trim()) {
        lastFailure = "OpenCode の出力が空でした";
        log(`パート ${part.index}/${total}: ${lastFailure}`);
        part.error = config.language === "en" ? "empty output" : "出力が空でした";
        continue;
      }
      part.review = run.stdout;
    }
    // 1 パートも成功しなかった場合は投稿せずに失敗させる（従来どおり）
    if (parts.every((p) => p.error)) throw new Error(lastFailure || "すべてのパートのレビューに失敗しました");

    const body = buildReviewBody({
      model: config.model, parts, truncated: false, excludedFiles: filtered.excluded, language: config.language,
      skippedFiles: plan.skippedFiles, partialFiles: plan.partialFiles,
    });

    if (options.dryRun) {
      process.stdout.write(body + "\n");
      log("dry-run のため投稿していません");
      return { posted: false, body };
    }

    const bodyPath = join(workDir, "review.md");
    writeFileSync(bodyPath, body, "utf8");
    must("gh", ["pr", "review", String(pr), "--repo", config.repo, "--comment", "--body-file", bodyPath], { env: ghEnv });
    log(`PR #${meta.number} にレビューを投稿しました`);
    return { posted: true };
  } finally {
    rmSync(workDir, { recursive: true, force: true });
  }
}

export async function main(argv) {
  const { values } = parseArgs({
    args: argv,
    options: {
      pr: { type: "string" },
      config: { type: "string", default: ".prbot.json" },
      "dry-run": { type: "boolean", default: false },
    },
  });
  await runReview({ pr: values.pr, config: values.config, dryRun: values["dry-run"] });
}

const isEntry = process.argv[1] && /[\\/]review\.mjs$/.test(process.argv[1]);
if (isEntry) {
  main(process.argv.slice(2)).catch((error) => {
    console.error(`[prbot] エラー: ${error.message}`);
    process.exitCode = 1;
  });
}
