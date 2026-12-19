// Every language must have exactly the keys of en.js (state.* names are optional),
// with the same kind of value (text or function) and the same {placeholders}.
// Run: npm run i18n:check
import enB from "../src/i18n/en.js";
import msB from "../src/i18n/ms.js";
import zhB from "../src/i18n/zh.js";
import taB from "../src/i18n/ta.js";
import enD from "../src/i18n/donor/en.js";
import msD from "../src/i18n/donor/ms.js";
import zhD from "../src/i18n/donor/zh.js";
import taD from "../src/i18n/donor/ta.js";

const en = { ...enB, ...enD }, ms = { ...msB, ...msD }, zh = { ...zhB, ...zhD }, ta = { ...taB, ...taD };

const holes = (s) => [...s.matchAll(/\{(\w+)\}/g)].map((m) => m[1]).sort().join(",");
let problems = 0;
for (const [code, d] of Object.entries({ ms, zh, ta })) {
  for (const k of Object.keys(en)) {
    if (!(k in d)) { console.log(`${code}: missing ${k}`); problems++; continue; }
    if (typeof en[k] !== typeof d[k]) { console.log(`${code}: ${k} should be a ${typeof en[k]}`); problems++; continue; }
    if (typeof en[k] === "string" && holes(en[k]) !== holes(d[k])) {
      console.log(`${code}: ${k} placeholders {${holes(d[k])}} differ from English {${holes(en[k])}}`); problems++;
    }
  }
  for (const k of Object.keys(d)) {
    if (!(k in en) && !k.startsWith("state.")) { console.log(`${code}: extra key ${k}`); problems++; }
  }
  // Functions must run with the same arguments English gets.
  const sample = { n: 3, m: 14, photos: 2, words: 12, item: "X", name: "Bobby", species: "S", age: "A",
    state: "Selangor", wait: "W", goal: "RM100", items: "I", amount: "RM30", when: "today", pct: "50%", home: 1, many: true, dog: true };
  for (const [k, v] of Object.entries(d)) if (typeof v === "function") {
    try { if (typeof v(sample) !== "string") throw new Error("not a string"); }
    catch (e) { console.log(`${code}: ${k} fails: ${e.message}`); problems++; }
  }
}
console.log(problems ? `I18N CHECK FAILED (${problems})` : `I18N OK: ${Object.keys(en).length} keys in 4 languages`);
process.exit(problems ? 1 : 0);
