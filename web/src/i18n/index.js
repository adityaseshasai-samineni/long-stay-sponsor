// Interface languages: English, Bahasa Melayu, 中文 (Simplified), தமிழ்.
// One file of strings per language (en.js is the reference; scripts/i18n_check.mjs
// checks the others have exactly the same keys). Messages are strings with {name}
// placeholders, or functions when grammar needs it (plurals, joins).
import enBase from "./en.js";
import msBase from "./ms.js";
import zhBase from "./zh.js";
import taBase from "./ta.js";
import enDonor from "./donor/en.js";
import msDonor from "./donor/ms.js";
import zhDonor from "./donor/zh.js";
import taDonor from "./donor/ta.js";

// Listing-assistant strings and donor-app strings live in separate files per language.
const en = { ...enBase, ...enDonor };
const ms = { ...msBase, ...msDonor };
const zh = { ...zhBase, ...zhDonor };
const ta = { ...taBase, ...taDonor };

export const LOCALES = [
  { code: "en", name: "English", html: "en-MY" },
  { code: "ms", name: "Bahasa Melayu", html: "ms-MY" },
  { code: "zh", name: "中文", html: "zh-Hans-MY" },
  { code: "ta", name: "தமிழ்", html: "ta-MY" },
];
export const DICTS = { en, ms, zh, ta };
const KEY = "lss-lang";
const listeners = [];

function initial() {
  try {
    const saved = localStorage.getItem(KEY);
    if (saved && DICTS[saved]) return saved;
  } catch { /* storage blocked: fall through */ }
  for (const tag of navigator.languages ?? [navigator.language ?? "en"]) {
    const base = tag.toLowerCase().split("-")[0];
    if (base === "ms" || base === "id") return "ms";
    if (base === "zh") return "zh";
    if (base === "ta") return "ta";
    if (base === "en") return "en";
  }
  return "en";
}

let current = initial();
document.documentElement.lang = LOCALES.find((l) => l.code === current).html;

export const locale = () => current;

export function setLocale(code) {
  if (!DICTS[code] || code === current) return;
  current = code;
  try { localStorage.setItem(KEY, code); } catch { /* not persisted */ }
  document.documentElement.lang = LOCALES.find((l) => l.code === code).html;
  for (const fn of listeners) fn(code);
}

export const onLocaleChange = (fn) => listeners.push(fn);

/** Translate `key` with {placeholders}; falls back to English, then to the key itself. */
export function t(key, vars = {}) {
  const m = DICTS[current][key] ?? en[key];
  if (m === undefined) {
    console.warn("missing string", key);
    return key;
  }
  if (typeof m === "function") return m(vars);
  return m.replace(/\{(\w+)\}/g, (_, k) => (vars[k] ?? ""));
}

/** "18 Jan" in the interface language. */
export const dateShort = (ms) => new Intl.DateTimeFormat(LOCALES.find((l) => l.code === current).html,
  { day: "numeric", month: "short" }).format(ms);

/** Fill every element marked data-i18n="key" (static text in index.html). */
let titleKey = "app.title";
/** Which string is the page title ("app.title" for the assistant, "donor.title" for the donor app). */
export const setTitleKey = (key) => { titleKey = key; };

export function translateStatic(root = document) {
  for (const e of root.querySelectorAll("[data-i18n]")) e.textContent = t(e.dataset.i18n);
  for (const e of root.querySelectorAll("[data-i18n-aria]")) e.setAttribute("aria-label", t(e.dataset.i18nAria));
  document.title = t(titleKey);
}
