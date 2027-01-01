#!/usr/bin/env node
// prbot review runner
import { appendFileSync, existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { join, relative, resolve, sep } from "node:path";
import { parseArgs } from "node:util";

import { loadConfig } from "./lib/config.mjs";
import { CrosscheckBoard, parseCrosscheck } from "./lib/crosscheck.mjs";
import { buildChunks, filterDiff, selectFiles, splitDiff } from "./lib/diff.mjs";
import { fetchHeadFiles } from "./lib/headfiles.mjs";
import { buildInstructions, buildIntegrationInstructions, buildPartsDigest, buildReviewBody } from "./lib/prompt.mjs";
import { fetchPrDiff } from "./lib/prdiff.mjs";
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

// PR 適用後のファイルの取得に使う時間の上限
const HEAD_FETCH_BUDGET_MS = 5 * 60 * 1000;
// 統合パスを始めるのに必要な最低の残り時間（これ未満なら実行せず、パート別の結果を投稿する）
const MIN_INTEGRATION_MS = 3 * 60 * 1000;
// ジョブのタイムアウトから差し引く余裕（セットアップ、取得、投稿の時間）
const JOB_MARGIN_MS = 10 * 60 * 1000;
// ジョブサマリーは 1 ステップ 1 MiB まで（超えると全体が表示されない）
const MAX_SUMMARY_BYTES = 1_000_000;

/**
 * GitHub Actions 上で、チェックアウトしたワークフローの timeout-minutes から使える時間を求める。
 * Actions 外で実行している場合や、読み取れない場合は null（設定上の持ち時間だけを使う）。
 */
export function jobBudgetMs({ env = process.env, cwd = process.cwd() } = {}) {
  if (env.GITHUB_ACTIONS !== "true") return null;
  const wf = join(cwd, ".github", "workflows", "prbot-review.yml");
  if (!existsSync(wf)) return null;
  const m = readFileSync(wf, "utf8").match(/^\s*timeout-minutes:\s*(\d+)\s*$/m);
  if (!m) return null;
  return Math.max(60 * 1000, Number(m[1]) * 60 * 1000 - JOB_MARGIN_MS);
}

// モデル側の利用上限に達したか。続けて呼んでも失敗するだけなので、残りは実行しない。
// レビュー対象のコードにも同じ語句があり得るため、OpenCode のエラー行だけを見る
export function isUsageLimit(stderr) {
  return /^Error:.*usage limit reached/im.test(String(stderr ?? "").replace(/\x1b\[[0-9;]*m/g, ""));
}

// "a,b c" や改行区切りの指定をパスの一覧にする
export function parsePathList(text) {
  return String(text ?? "").split(/[\s,]+/).filter(Boolean);
}

// OpenCode を 1 回実行する。失敗の詳細（stderr）はジョブログにだけ出し、呼び出し側には短い理由を返す
function runOpencode({ config, files, timeoutMs, log, label }) {
  const run = sh("opencode", [
    "run", "--standalone", "--auto", "--agent", "prbot-review", "--model", config.model,
    ...files.flatMap((f) => ["--file", f]),
    "Follow the attached instructions and review the attached files.",
  ], { timeout: timeoutMs, env: buildOpencodeEnv(config.model) });
  const en = config.language === "en";
  if (run.status !== 0 || run.error) {
    const timedOut = run.error?.code === "ETIMEDOUT" || run.status === null;
    const detail = `opencode run が失敗しました (${timedOut ? "タイムアウト" : `exit ${run.status}`}): ${run.stderr.trim().slice(-2000)}`;
    log(`${label}: ${detail}`);
    if (isUsageLimit(run.stderr)) return { error: en ? "usage limit reached" : "利用上限に達しました", detail, stop: true };
    return { error: timedOut ? (en ? "timed out" : "タイムアウト") : `exit ${run.status}`, detail };
  }
  if (!run.stdout.trim()) {
    log(`${label}: OpenCode の出力が空でした`);
    return { error: en ? "empty output" : "出力が空でした", detail: "OpenCode の出力が空でした" };
  }
  return { output: run.stdout };
}

export async function runReview(options) {
  const config = loadConfig(options.config ?? ".prbot.json");
  const log = (m) => console.log(`[prbot] ${m}`);
  const en = config.language === "en";

  const pr = options.pr;
  if (!pr || !/^\d+$/.test(String(pr))) throw new Error("--pr <番号> を指定してください");

  // gh コマンドには GH_TOKEN を含む完全な環境を渡す（信頼済みツール）
  const ghEnv = process.env;

  const meta = JSON.parse(
    must("gh", ["pr", "view", String(pr), "--repo", config.repo, "--json",
      "number,title,body,author,isDraft,isCrossRepository,baseRefName,headRefName,headRefOid,additions,deletions,changedFiles"], { env: ghEnv }).stdout,
  );

  if (meta.isDraft && config.skipDrafts) {
    log(`PR #${meta.number} はドラフトのためスキップします`);
    return { skipped: true, reason: "draft" };
  }

  // 手動実行では番号を指定できるため、フォークの PR はここでも断る（Secrets を使うジョブで扱わない）
  if (meta.isCrossRepository && process.env.GITHUB_ACTIONS === "true") {
    log(`PR #${meta.number} はフォークからの PR のためスキップします`);
    return { skipped: true, reason: "fork" };
  }

  const { text: rawDiff, local } = fetchPrDiff({
    repo: config.repo, pr, baseRefName: meta.baseRefName, headSha: meta.headRefOid, env: ghEnv,
  });
  if (local) log("gh pr diff では差分を受け取れないため、マージベースと head のコミットから差分を作りました");
  const filtered = filterDiff(rawDiff, config.excludePaths, config.excludeDeletedPaths);
  if (!filtered.text.trim()) {
    log(`PR #${meta.number} にレビュー対象の差分がないためスキップします`);
    return { skipped: true, reason: "no-diff" };
  }
  // 差分が maxDiffChars を超える場合は、ファイル（必要ならハンク）単位で分割し、
  // 最大 maxChunks 回に分けてレビューする。先頭だけを切り出して残りを捨てることはしない。
  const paths = options.paths ?? [];
  const skip = options.skip ?? [];
  let target = filtered.text;
  let selection;
  if (paths.length > 0 || skip.length > 0) {
    const picked = selectFiles(filtered.text, { paths, skip });
    if (!picked.text.trim()) throw new Error("paths / skip の指定に一致するレビュー対象のファイルがありません");
    target = picked.text;
    selection = { files: picked.files, total: picked.total };
    if (picked.unmatched.length > 0) log(`どのファイルにも一致しない指定があります: ${picked.unmatched.join(", ")}`);
    log(`指定により ${picked.total} ファイル中 ${picked.files} ファイルをレビューします`);
  }
  const plan = buildChunks(target, { maxChars: config.maxDiffChars, maxChunks: config.maxChunks });
  const total = plan.chunks.length;
  const split = total > 1 || plan.totalChunks > total || plan.skippedFiles.length > 0;
  // 大きな PR は push のたびに全体を読み直さない（利用枠を使い切る）。必要なときは手動で実行する
  if (options.eventAction === "synchronize" && plan.totalChunks > 1) {
    log(`PR #${meta.number} は ${plan.totalChunks} パートの大きな PR のため、push ではレビューしません。` +
      "Actions の「Run workflow」で実行してください（paths / skip で範囲を指定できます）");
    return { skipped: true, reason: "large-push" };
  }
  if (split) {
    log(`差分 ${target.length} 文字を ${total} 回に分けてレビューします` +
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
    // 全体の持ち時間。ワークフローのジョブタイムアウトより先に打ち切り、取れた結果だけでも投稿する。
    // - 設定上の最大: timeoutMinutes × (maxChunks + 統合パス 1 回)
    // - Actions では、チェックアウトしたワークフローの timeout-minutes から余裕を引いた時間も上限にする
    //   （古いワークフローの短い timeout-minutes のままでも、ジョブが打ち切られる前に投稿する）
    // PR 適用後のファイルの取得もこの持ち時間に含める。
    const perRunMs = config.timeoutMinutes * 60 * 1000;
    const integrate = config.integrate && total > 1;
    const startedAt = Date.now();
    const jobLimitMs = jobBudgetMs();
    const deadline = startedAt + Math.min(perRunMs * (config.maxChunks + (integrate ? 1 : 0)), jobLimitMs ?? Infinity);
    // 統合パスを実行する場合は、その 1 回分の時間をパートに使い切らせない
    // 持ち時間が短いときは予約を 4 分の 1 までにして、パートの時間がなくならないようにする
    const reserveMs = integrate ? Math.min(perRunMs, (deadline - startedAt) / 4) : 0;
    const partsDeadline = Math.min(startedAt + perRunMs * config.maxChunks, deadline - reserveMs);
    if (jobLimitMs !== null) log(`ジョブの残り時間から、持ち時間を ${Math.round((deadline - startedAt) / 60000)} 分とします`);

    // PR 適用後の変更ファイルを置き、各パートと統合パスが他の実装を読めるようにする。
    // 分割しない場合も、差分の外側（同じファイルの変更されていない部分など）を読めるので取得する。
    let headFiles;
    if (config.fetchHeadFiles) {
      const headDir = join(workDir, "pr-head");
      const res = fetchHeadFiles({
        repo: config.repo, sha: meta.headRefOid, destDir: headDir, env: ghEnv,
        // 件数・容量・時間の上限があるため、今回レビューするファイルを先に取得する
        files: [...new Map([...splitDiff(target), ...splitDiff(filtered.text)].map((f) => [f.path, f])).values()],
        deadline: Math.min(startedAt + HEAD_FETCH_BUDGET_MS, partsDeadline - 60 * 1000),
      });
      const rel = relative(process.cwd(), headDir).split(sep).join("/");
      headFiles = { dir: rel, paths: res.fetched };
      log(`PR 適用後のファイルを ${res.fetched.length} 件取得しました` +
        (res.skipped.length ? `（取得しなかったもの ${res.skipped.length} 件: ${res.skipped.map((s) => `${s.path} (${s.reason})`).join(", ")}）` : ""));
    }

    const board = new CrosscheckBoard();
    const parts = [];
    let lastFailure = "";
    let stopReason = "";
    const resultsFile = process.env.PRBOT_RESULTS_FILE;
    const fullResults = () => buildPartsDigest({ language: config.language, parts, questions: board.all(), full: true });
    // 途中でジョブが打ち切られても残るよう、パートごとに書き直す
    const saveResults = () => {
      if (!resultsFile) return;
      try {
        writeFileSync(resultsFile, fullResults(), "utf8");
      } catch (e) {
        log(`結果ファイルに書き込めませんでした: ${e.message}`);
      }
    };
    for (let i = 0; i < total; i++) {
      const chunk = plan.chunks[i];
      const part = { index: i + 1, total, entries: chunk.entries };
      saveResults();
      parts.push(part);
      if (stopReason) { part.error = stopReason; continue; }
      const remaining = partsDeadline - Date.now();
      if (remaining < 60 * 1000) {
        part.error = en ? "skipped because the overall time limit was reached" : "全体の制限時間に達したため実行しませんでした";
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
        chunk: {
          index: part.index, total, needed: plan.totalChunks, entries: chunk.entries,
          allFiles: selection ? splitDiff(filtered.text).map((f) => f.path) : plan.files,
          skippedFiles: plan.skippedFiles, partialPr: !!selection,
        },
        headFiles, deletedFiles: filtered.deletedFiles,
        crosscheck: total > 1 ? { open: board.openFor(part.index) } : undefined,
      }), "utf8");
      writeFileSync(diffPath, chunk.text, "utf8");

      log(`PR #${meta.number} をレビュー中（model: ${config.model}）` +
        (total > 1 ? ` パート ${part.index}/${total}: ${chunk.entries.length} ファイル, ${chunk.text.length} 文字` : ""));
      // OpenCode には最小限の環境変数のみを渡す。
      // GH_TOKEN / GITHUB_TOKEN は含めないため、diff 経由のプロンプトインジェクションで
      // トークンを窃取・悪用されることはない。
      const r = runOpencode({
        config, files: [instructionsPath, diffPath], timeoutMs: Math.min(perRunMs, remaining),
        log, label: `パート ${part.index}/${total}`,
      });
      if (r.error) {
        part.error = r.error;
        lastFailure = r.detail;
        if (r.stop) stopReason = r.error;
        continue;
      }
      if (total > 1) {
        const cc = parseCrosscheck(r.output);
        board.record(part.index, cc);
        // 出力が共有ボードのブロックだけだった場合も、見出しだけの空のパートにしない
        part.review = cc.review || (en ? "_(No review text; only cross-part notes were given.)_" : "_（レビュー本文はなく、パート間の確認事項のみでした）_");
        if (cc.asks.length || cc.answers.length) log(`パート ${part.index}/${total}: 確認事項 ${cc.asks.length} 件、回答 ${cc.answers.length} 件`);
      } else {
        part.review = r.output;
      }
    }
    saveResults();
    // レビューできなかったファイル。paths にそのまま指定して、続きだけを実行できる
    const entries = plan.chunks.flatMap((c) => c.entries);
    // 回数の上限で一部の断片だけが残ったファイルも含める
    const truncatedPaths = entries.filter((e) => entries.filter((o) => o.path === e.path).length < e.parts).map((e) => e.path);
    const unreviewed = [...new Set([...parts.filter((p) => p.error).flatMap((p) => p.entries.map((e) => e.path)), ...truncatedPaths, ...plan.skippedFiles])];
    if (unreviewed.length > 0) log(`未レビューのファイル（paths に指定して実行できます）: ${unreviewed.join(",")}`);
    // 1 パートも成功しなかった場合は投稿せずに失敗させる（従来どおり）
    if (parts.every((p) => p.error)) throw new Error(lastFailure || "すべてのパートのレビューに失敗しました");

    // 統合パス: 全パートの結果と共有ボードを突き合わせ、PR 全体の最終レビューを 1 つにまとめる
    let integrated;
    if (integrate) {
      const remaining = deadline - Date.now();
      if (stopReason) {
        integrated = { error: stopReason };
        log(`統合パス: ${stopReason}`);
      } else if (remaining < MIN_INTEGRATION_MS) {
        integrated = { error: en ? "time limit reached" : "制限時間に達したため" };
        log(`統合パス: ${integrated.error}`);
      } else {
        const dir = join(workDir, "integrate");
        mkdirSync(dir);
        const instructionsPath = join(dir, "instructions.md");
        const digestPath = join(dir, "parts.md");
        writeFileSync(instructionsPath, buildIntegrationInstructions({
          language: config.language, meta, parts, questions: board.all(),
          skippedFiles: plan.skippedFiles, partialFiles: plan.partialFiles, excludedFiles: filtered.excluded, headFiles,
          deletedFiles: filtered.deletedFiles, selection,
        }), "utf8");
        writeFileSync(digestPath, buildPartsDigest({ language: config.language, parts, questions: board.all() }), "utf8");
        log(`統合パスを実行中（パート ${total} 件、確認事項 ${board.all().length} 件）`);
        const r = runOpencode({
          config, files: [instructionsPath, digestPath], timeoutMs: Math.min(perRunMs, remaining), log, label: "統合パス",
        });
        // 統合パスの出力にブロックが混ざっていても本文からは除く
        if (r.error) {
          integrated = { error: r.error };
        } else {
          const review = parseCrosscheck(r.output).review;
          integrated = review ? { review } : { error: en ? "empty output" : "出力が空でした" };
        }
        if (integrated.error) log(`統合パス: ${integrated.error}（パート別の結果を投稿します）`);
      }
    }

    // 投稿する本文ではパート別の結果が大きく省略されることがあるため、Actions ではジョブサマリーにも残す
    if (total > 1 && process.env.GITHUB_STEP_SUMMARY) {
      try {
        let summary = fullResults();
        // 上限を超える場合は省略版にする（全文は結果ファイルに残る）
        if (Buffer.byteLength(summary, "utf8") > MAX_SUMMARY_BYTES) {
          summary = buildPartsDigest({ language: config.language, parts, questions: board.all() });
        }
        appendFileSync(process.env.GITHUB_STEP_SUMMARY, summary, "utf8");
      } catch (e) {
        log(`ジョブサマリーに書き込めませんでした: ${e.message}`);
      }
    }

    const body = buildReviewBody({
      model: config.model, parts, truncated: false, excludedFiles: filtered.excluded, language: config.language,
      skippedFiles: plan.skippedFiles, partialFiles: plan.partialFiles, integrated, selection,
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
      paths: { type: "string" },
      skip: { type: "string" },
    },
  });
  // Actions からは、入力値を引数に埋め込まず環境変数で受け取る
  await runReview({
    pr: values.pr, config: values.config, dryRun: values["dry-run"],
    paths: parsePathList(values.paths ?? process.env.PRBOT_PATHS),
    skip: parsePathList(values.skip ?? process.env.PRBOT_SKIP),
    eventAction: process.env.PRBOT_EVENT_ACTION,
  });
}

const isEntry = process.argv[1] && /[\\/]review\.mjs$/.test(process.argv[1]);
if (isEntry) {
  main(process.argv.slice(2)).catch((error) => {
    console.error(`[prbot] エラー: ${error.message}`);
    process.exitCode = 1;
  });
}
