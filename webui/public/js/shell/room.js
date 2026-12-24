// The room that the pages have: a small window, or the rest of a large one beside the open assistant, whose
// width the user sets. The style sheet lays the pages out by these classes.
export function watchRoom() {
    new ResizeObserver(([{ contentRect: { width } }]) => {
        document.body.classList.toggle('narrow', width <= 1100);
        document.body.classList.toggle('slim', width <= 850);
    }).observe(document.querySelector('.container'));
}
