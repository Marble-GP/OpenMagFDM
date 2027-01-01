// PR の差分を取得する。
//
// - 通常は gh pr diff（GitHub が作る差分）を使う。
// - GitHub は大きな PR の差分を返さない（300 ファイル超、2 万行超などで HTTP 406 too_large）。
//   gh は、端末のエスケープ文字を含む差分（minified のライブラリなど）も出力しない。
//   これらの場合だけ、マージベースと head の 2 コミットを使い捨ての bare リポジトリに取得し、git diff で作る。
//   作業ツリーには展開しないため、PR のコードがチェックアウト・実行されることはない。
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { encodeRepoPath } from "./headfiles.mjs";
import { must as defaultMust, sh as defaultSh } from "./shell.mjs";

const GIT_TIMEOUT_MS = 5 * 60 * 1000;
const SHA = /^[0-9a-f]{40,64}$/i;

/** gh pr diff の失敗が「差分が大きすぎる」ためか */
export function isDiffTooLarge(stderr) {
  return /too_large|diff exceeded the maximum/i.test(String(stderr ?? ""));
}

/** gh pr diff の失敗が、差分に端末のエスケープ文字が含まれるためか（差分はファイルにだけ渡り、端末には出さない） */
export function hasEscapeSequences(stderr) {
  return /contains terminal escape sequences/i.test(String(stderr ?? ""));
}

/** マージベースと head の差分をローカルで作る */
export function localDiff({ repo, baseRefName, headSha, env, must = defaultMust, tmpRoot = tmpdir() }) {
  if (!SHA.test(String(headSha ?? ""))) throw new Error("PR の head コミットを特定できません");
  // GitHub の PR 差分と同じく、ベースブランチとのマージベースを起点にする
  const base = must("gh", [
    "api", `repos/${repo}/compare/${encodeRepoPath(baseRefName)}...${headSha}?per_page=1`, "--jq", ".merge_base_commit.sha",
  ], { env, timeout: GIT_TIMEOUT_MS }).stdout.trim();
  if (!SHA.test(base)) throw new Error("PR のマージベースを特定できません");

  const dir = mkdtempSync(join(tmpRoot, "prbot-git-"));
  const git = (args) => must("git", ["--git-dir", dir, ...args], { env, timeout: GIT_TIMEOUT_MS });
  try {
    must("git", ["init", "--quiet", "--bare", dir], { env, timeout: GIT_TIMEOUT_MS });
    // 認証は gh に任せる（トークンを引数や設定ファイルに書かない）。非公開リポジトリでも取得できる
    git([
      "-c", "credential.helper=", "-c", "credential.helper=!gh auth git-credential",
      "fetch", "--quiet", "--no-tags", "--depth=1", `https://github.com/${repo}.git`, base, headSha,
    ]);
    return git(["diff", "--no-color", "--no-ext-diff", "--no-textconv", "--find-renames", base, headSha]).stdout;
  } finally {
    rmSync(dir, { recursive: true, force: true, maxRetries: 3 });
  }
}

/** PR の差分を返す。戻り値: { text, local }（local は gh から受け取れず、ローカルで作ったとき true） */
export function fetchPrDiff({ repo, pr, baseRefName, headSha, env, sh = defaultSh, must = defaultMust, tmpRoot }) {
  const r = sh("gh", ["pr", "diff", String(pr), "--repo", repo], { env });
  if (r.status === 0 && !r.error) return { text: r.stdout, local: false };
  if (!isDiffTooLarge(r.stderr) && !hasEscapeSequences(r.stderr)) {
    throw new Error(`gh pr diff が失敗しました (${r.error?.message ?? `exit ${r.status}`}): ${String(r.stderr).trim().slice(-2000)}`);
  }
  return { text: localDiff({ repo, baseRefName, headSha, env, must, tmpRoot }), local: true };
}
