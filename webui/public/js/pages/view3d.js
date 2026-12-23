// Page "3D View".
import { enter as show, mount } from '../view3d/page.js';

export function init() {
    mount();
}

export function enter() {
    void show();
}
