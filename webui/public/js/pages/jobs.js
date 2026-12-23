// Page "Jobs".
import { enter as show, mount } from '../jobs/queue-view.js';

export function init() {
    mount();
}

export function enter() {
    void show();
}
