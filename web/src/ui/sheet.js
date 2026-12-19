// Bottom sheet for small screens: the kennel card peeks as a bar and opens upwards.
// Drag tracks the finger 1:1 from where it was grabbed, a flick is projected to where
// it would land, the release velocity is handed to a spring, the sheet resists past
// its limits, and it can be grabbed again mid-animation. Tap or keyboard toggles it.
import { Spring, project, rubberband } from "./spring.js";

const TAP_SLOP = 10; // px of movement before a press becomes a drag

export function createSheet({ sheet, handle, scrim, media = "(max-width: 900px)" }) {
  const mq = window.matchMedia(media);
  const reduce = window.matchMedia("(prefers-reduced-motion: reduce)");
  let closedY = 0; // translateY when only the bar shows; 0 = fully open
  let open = false;

  const apply = (y) => {
    sheet.style.transform = `translate3d(0, ${y}px, 0)`;
    // Continuous feedback: the scrim follows the sheet, not just the end state.
    const progress = closedY > 0 ? Math.min(Math.max(1 - y / closedY, 0), 1) : 0;
    scrim.style.opacity = String(progress);
    scrim.style.pointerEvents = progress > 0.02 ? "auto" : "none";
  };
  const spring = new Spring(0, apply);

  function measure() {
    if (!mq.matches) {
      spring.stop();
      sheet.style.transform = "";
      scrim.style.opacity = "0";
      scrim.style.pointerEvents = "none";
      return;
    }
    closedY = sheet.offsetHeight - handle.offsetHeight;
    spring.set(open ? 0 : closedY);
  }

  function settle(toOpen, { velocity, momentum = false } = {}) {
    open = toOpen;
    handle.setAttribute("aria-expanded", String(open));
    sheet.classList.toggle("is-open", open);
    document.documentElement.classList.toggle("sheet-open", open);
    const target = open ? 0 : closedY;
    if (reduce.matches) {
      // Reduced motion: no slide, a short cross-fade instead.
      sheet.animate([{ opacity: 0.4 }, { opacity: 1 }], { duration: 180, easing: "ease-out" });
      spring.set(target);
      return;
    }
    // Drawer values Apple ships: damping 0.8 / response 0.3 after a flick, otherwise
    // critically damped so a plain tap doesn't wobble.
    spring.to(target, momentum ? { damping: 0.8, response: 0.3, velocity } : { damping: 1, response: 0.35 });
  }

  // ------------------------------------------------------------ pointer tracking
  let drag = null;
  handle.addEventListener("pointerdown", (e) => {
    if (!mq.matches || e.button !== 0) return;
    spring.stop(); // interrupt: continue from the presented value
    drag = { id: e.pointerId, startY: e.clientY, origin: spring.value, moved: false, history: [] };
    handle.setPointerCapture(e.pointerId);
    sheet.classList.add("is-pressed");
  });
  handle.addEventListener("pointermove", (e) => {
    if (!drag || e.pointerId !== drag.id) return;
    const dy = e.clientY - drag.startY;
    if (!drag.moved && Math.abs(dy) < TAP_SLOP) return;
    drag.moved = true;
    let y = drag.origin + dy;
    if (y < 0) y = rubberband(y, closedY); // pulling past fully open
    else if (y > closedY) y = closedY + rubberband(y - closedY, closedY);
    drag.history.push({ y, t: e.timeStamp });
    if (drag.history.length > 6) drag.history.shift();
    spring.set(y);
  });
  const end = (e) => {
    if (!drag || e.pointerId !== drag.id) return;
    sheet.classList.remove("is-pressed");
    const d = drag;
    drag = null;
    if (!d.moved) return; // a tap: the click handler toggles
    const h = d.history;
    const first = h[0], last = h[h.length - 1];
    const dt = (last.t - first.t) / 1000;
    const v = h.length > 1 && dt > 0 ? (last.y - first.y) / dt : 0; // px/s, + = downwards
    const landing = spring.value + project(v);
    const toOpen = Math.abs(landing - 0) < Math.abs(landing - closedY);
    settle(toOpen, { velocity: v, momentum: true });
    handle.dataset.suppressClick = "1";
  };
  handle.addEventListener("pointerup", end);
  handle.addEventListener("pointercancel", end);

  handle.addEventListener("click", (e) => {
    if (handle.dataset.suppressClick) { delete handle.dataset.suppressClick; e.preventDefault(); return; }
    if (mq.matches) settle(!open);
  });
  scrim.addEventListener("click", () => settle(false));
  document.addEventListener("keydown", (e) => { if (e.key === "Escape" && open) { settle(false); handle.focus(); } });

  mq.addEventListener("change", measure);
  window.addEventListener("resize", () => { if (!spring.running && !drag) measure(); });
  new ResizeObserver(() => { if (!spring.running && !drag) measure(); }).observe(handle);
  measure();
  return { measure, open: () => settle(true), close: () => settle(false) };
}
