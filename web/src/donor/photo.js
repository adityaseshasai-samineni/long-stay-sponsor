// Drawn portraits. The demo pets are invented (ml/build_demo_pets.py): the competition
// rules don't allow PetFinder.my's photos or listings to be republished. Each drawing
// uses the pet's species and main fur colour, so the feed still reads as different pets.
import { t } from "../i18n/index.js";

// Kaggle colour ids: 1 Black, 2 Brown, 3 Golden, 4 Yellow, 5 Cream, 6 Gray, 7 White
const FUR = { 1: "#3a3634", 2: "#8a5a3c", 3: "#c9963f", 4: "#dcbc5a", 5: "#e8d8b8", 6: "#8f9296", 7: "#f4f2ee" };
const BG = { 1: "#e4ece9", 2: "#efe6dc", 3: "#f1e7d2", 4: "#efe9cf", 5: "#e3ebe8", 6: "#e6e9ec", 7: "#dfe8e4" };
const NS = "http://www.w3.org/2000/svg";

function svg(tag, attrs, ...kids) {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  e.append(...kids);
  return e;
}

function face(p) {
  const fur = FUR[p.Color1] ?? FUR[2];
  const light = [5, 7].includes(p.Color1);
  const line = light ? "#b9b2a6" : "none";
  const eye = p.Color1 === 1 ? "#e9d48a" : "#2b2623";
  const common = { fill: fur, stroke: line, "stroke-width": 3 };
  if (p.Type === 2) { // cat
    return [
      svg("path", { d: "M178 158 L192 70 L238 126 Z", ...common }),
      svg("path", { d: "M302 158 L288 70 L242 126 Z", ...common }),
      svg("circle", { cx: 240, cy: 196, r: 84, ...common }),
      svg("ellipse", { cx: 208, cy: 186, rx: 9, ry: 13, fill: eye }),
      svg("ellipse", { cx: 272, cy: 186, rx: 9, ry: 13, fill: eye }),
      svg("path", { d: "M232 222 L248 222 L240 232 Z", fill: "#c98a8a" }),
    ];
  }
  return [ // dog
    svg("ellipse", { cx: 166, cy: 190, rx: 30, ry: 62, transform: "rotate(18 166 190)", ...common, fill: light ? "#d9c7a6" : fur }),
    svg("ellipse", { cx: 314, cy: 190, rx: 30, ry: 62, transform: "rotate(-18 314 190)", ...common, fill: light ? "#d9c7a6" : fur }),
    svg("ellipse", { cx: 240, cy: 190, rx: 80, ry: 88, ...common }),
    svg("ellipse", { cx: 240, cy: 238, rx: 40, ry: 30, fill: light ? "#fffaf2" : "#f3e7d6", opacity: 0.9 }),
    svg("ellipse", { cx: 212, cy: 178, rx: 9, ry: 11, fill: eye }),
    svg("ellipse", { cx: 268, cy: 178, rx: 9, ry: 11, fill: eye }),
    svg("ellipse", { cx: 240, cy: 226, rx: 13, ry: 9, fill: "#2b2623" }),
  ];
}

/** A drawn stand-in for a pet's photo (4:3, like the photos). */
export function placeholder(p, label) {
  return svg("svg", {
    viewBox: "0 0 480 360", class: "pet-placeholder", role: "img", preserveAspectRatio: "xMidYMid slice",
    "aria-label": label ?? t("photo.placeholder"),
  }, svg("rect", { width: 480, height: 360, fill: BG[p.Color1] ?? BG[2] }), ...face(p));
}
