// The notice over the picture while the view reads or works something out: all over it for a new model, in a corner
// (and only when it takes a moment) for a change of what is shown.
const size = bytes => bytes < 1e6 ? `${Math.round(bytes / 1e3)} kB` : `${(bytes / 1e6).toFixed(bytes < 1e7 ? 1 : 0)} MB`;
// `what` arrives: how much of it, if its length is known
export const arrived = (what, done, total) => total ? `Receiving ${what}: ${size(done)} of ${size(total)}` : `Receiving ${what}: ${size(done)}`;

export class Loading {
    constructor(root) {
        this.root = root; this.tasks = [];
        [this.title, this.detail, this.bar, this.time] = ['strong', 'span', 'progress', 'small'].map(tag => root.querySelector(tag));
    }
    // Gives {report(text, share from 0 to 1 if known), end()}. Tasks may overlap: one that covers the picture gives the
    // title, the newest that has reported gives the text.
    start(title, cover = false) {
        const task = { title, cover, begun: performance.now(), text: '', share: undefined };
        this.tasks.push(task);
        this.update();
        return { report: (text, share) => { Object.assign(task, { text, share }); this.update(); }, end: () => { this.tasks = this.tasks.filter(other => other !== task); this.update(); } };
    }
    update() {
        const task = this.tasks.find(({ cover }) => cover) || this.tasks.at(-1);
        this.root.hidden = !task;
        if (!task) { clearInterval(this.clock); this.clock = null; return; }
        const { text, share } = this.tasks.findLast(({ text }) => text) || task;
        if (this.detail.textContent !== text) this.detail.textContent = text;
        if (share === undefined) this.bar.removeAttribute('value'); else this.bar.value = share;
        const seconds = Math.floor((performance.now() - task.begun) / 1000);
        this.root.dataset.cover = task.cover;
        this.title.textContent = task.title;
        this.time.textContent = seconds >= 2 ? `${seconds} s` : '';
        this.clock ||= setInterval(() => this.update(), 1000);
    }
}
