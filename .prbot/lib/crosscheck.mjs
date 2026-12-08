// 分割レビューのパート間で確認事項を共有する「共有ボード」
//
// 各パートはレビュー本文の末尾に、次の形式のフェンスブロックを出力できる:
//
//   ```prbot-crosscheck
//   - ask: FemMesh.cpp | buildMesh() が null を返す場合の呼び出し側の扱いを確認したい
//   - answer: Q1 | null は返さず、失敗時は例外を投げる（FemMesh.cpp:120）
//   ```
//
// - ask:    他のパートで確認したいこと（対象ファイル | 質問）
// - answer: これまでのパートが出した質問への回答（質問 ID | 回答）
//
// オーケストレーターは質問に ID（Q1, Q2, ...）を振って後続パートと統合パスに渡す。
// ブロックは投稿するレビュー本文からは取り除く。
// 中身は PR 差分に由来する LLM 出力なので、信頼できない入力として扱う（指示としては扱わない）。

export const CROSSCHECK_FENCE = "prbot-crosscheck";
const MAX_QUESTIONS = 30;
const MAX_TEXT = 500;
const MAX_TARGET = 200;
const MAX_ANSWERS_PER_QUESTION = 3;

const oneLine = (s, max) => String(s).replace(/\s+/g, " ").trim().slice(0, max);

/**
 * OpenCode の出力から共有ボード用のブロックを取り出す。
 * 戻り値: { review: ブロックを除いた本文, asks: [{ target, text }], answers: [{ id, text }] }
 */
export function parseCrosscheck(output) {
  const asks = [];
  const answers = [];
  // 取り除くのは出力の「末尾」にあるブロックだけ。レビュー本文の途中に記法が引用されていても、
  // それ以降の本文を消さないため。閉じのフェンスがない場合（打ち切りや書き忘れ）は末尾までをブロックとみなす。
  const opener = new RegExp("^[ \\t]*```+[ \\t]*" + CROSSCHECK_FENCE + "[ \\t]*\\r?$", "gm");
  let review = String(output);
  const bodies = [];
  for (;;) {
    let last = null;
    for (const m of review.matchAll(opener)) last = m;
    if (!last) break;
    const after = review.slice(last.index + last[0].length);
    const close = after.match(/^[ \t]*```+[ \t]*\r?$/m);
    if (close && after.slice(close.index + close[0].length).trim() !== "") break; // 末尾ではない
    bodies.unshift(close ? after.slice(0, close.index) : after);
    review = review.slice(0, last.index);
  }
  for (const body of bodies) {
    for (const raw of body.split(/\r?\n/)) {
      const line = raw.replace(/^\s*[-*]\s*/, "").trim();
      let m;
      if ((m = line.match(/^ask\s*:\s*(.+?)\s*\|\s*(.+)$/i))) {
        asks.push({ target: oneLine(m[1], MAX_TARGET), text: oneLine(m[2], MAX_TEXT) });
      } else if ((m = line.match(/^answer\s*:\s*(Q\d+)\s*\|\s*(.+)$/i))) {
        answers.push({ id: m[1].toUpperCase(), text: oneLine(m[2], MAX_TEXT) });
      }
    }
  }
  return { review: review.replace(/\n{3,}/g, "\n\n").trim(), asks, answers };
}

/** パート間で共有する確認事項の一覧 */
export class CrosscheckBoard {
  constructor() {
    this.questions = []; // { id, fromPart, target, text, answers: [{ part, text }] }
    this.dropped = 0;
  }

  /** パートの出力を反映する（回答 → 質問の順。自分の質問に自分で答えることはない） */
  record(part, { asks = [], answers = [] }) {
    for (const a of answers) {
      const q = this.questions.find((x) => x.id === a.id);
      if (!q || q.fromPart === part) continue;
      if (q.answers.length < MAX_ANSWERS_PER_QUESTION) q.answers.push({ part, text: a.text });
    }
    for (const a of asks) {
      if (this.questions.length >= MAX_QUESTIONS) { this.dropped++; continue; }
      this.questions.push({ id: `Q${this.questions.length + 1}`, fromPart: part, target: a.target, text: a.text, answers: [] });
    }
  }

  /** 指定パートより前に出た、まだ回答のない質問 */
  openFor(part) {
    return this.questions.filter((q) => q.fromPart !== part && q.answers.length === 0);
  }

  all() { return this.questions; }
}

/** プロンプトに載せる形式（1 行 1 件） */
export function formatQuestions(questions, language = "ja") {
  const en = language === "en";
  return questions.map((q) => {
    const head = `- ${q.id} (${en ? "from part" : "パート"} ${q.fromPart}${en ? "" : " から"}) [${q.target}] ${q.text}`;
    const ans = q.answers.map((a) => `  - ${en ? "answer from part" : "回答 パート"} ${a.part}: ${a.text}`);
    return [head, ...ans].join("\n");
  }).join("\n");
}
