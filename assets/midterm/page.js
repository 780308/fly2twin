const videos = document.querySelectorAll(".player video");
for (const video of videos) {
  const button = document.createElement("button");
  const title = document.getElementById(video.getAttribute("aria-labelledby"));
  button.type = "button";
  button.className = "start";
  button.setAttribute("aria-label", "播放" + title.lastChild.textContent);
  const duration = document.createElement("span");
  duration.textContent = video.dataset.duration;
  button.append(duration);

  // Keep native controls as the fallback, and expose them as soon as playback starts.
  function showControls() {
    video.controls = true;
    button.remove();
  }
  button.addEventListener("click", event => {
    showControls();
    if (event.detail === 0) video.focus({ preventScroll: true });
    video.play().catch(showControls);
  });
  video.addEventListener("play", () => {
    showControls();
    for (const other of videos) {
      if (other !== video && !other.paused) other.pause();
    }
  });
  if (video.paused && video.currentTime === 0 && !video.error) {
    video.addEventListener("error", showControls, { once: true });
    video.after(button);
    video.controls = false;
  }
}

const links = [...document.querySelectorAll('nav a[href^="#"]')];
const sections = links.map(link => document.querySelector(link.hash));
function highlightSection() {
  const threshold = Math.max(80, window.innerHeight * 0.32);
  const atEnd = window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 2;
  let active = 0;
  sections.forEach((section, index) => {
    if (atEnd || section.getBoundingClientRect().top <= threshold) active = index;
  });
  links.forEach((link, index) => {
    if (index === active) link.setAttribute("aria-current", "location");
    else link.removeAttribute("aria-current");
  });
}
window.addEventListener("scroll", highlightSection, { passive: true });
window.addEventListener("resize", highlightSection);
highlightSection();
