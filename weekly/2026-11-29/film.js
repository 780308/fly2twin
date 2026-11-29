'use strict';

const video = document.querySelector('#walkthrough');

for (const cue of document.querySelectorAll('[data-time]')) {
  cue.addEventListener('click', (event) => {
    if (event.button !== 0 || event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
    event.preventDefault();
    video.currentTime = Number(cue.dataset.time);
    video.focus({ preventScroll: true });
    video.play().catch(() => {});
  });
}
