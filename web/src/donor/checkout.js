// Sandbox checkout: a bottom sheet (dialog) for one gift or a monthly sponsorship, with a
// Malaysian payment method (reports/kyc_malaysia.md) and an optional name for the sponsor
// list. Plain FPX needs the payer's approval every time, so monthly sponsorships offer
// DuitNow AutoDebit (one consent, from a bank account or e-wallet) and cards.
// Nothing is charged; gifts are stored on this device.
import { dateShort, t } from "../i18n/index.js";
import { nameInSentence } from "../i18n/names.js";
import { rm } from "../assistant/card.js";
import { PERIOD } from "../stay/monthlyPlan.js";
import { activePlans, addGift, addPlan, addUpdate, changePlan, clock, notePayment, nowMs, payments } from "./store.js";
import { PAY_LIMITS, paymentLimit } from "../safeguards/limits.js";
import { el } from "./dom.js";

const dialog = document.getElementById("checkout");
const METHODS = { once: ["duitnow", "fpx", "tng", "card"], monthly: ["autodebit", "card"] };

const choices = (name, legend, options) => el("fieldset", { class: "field methods" }, el("legend", {}, legend),
  options.map(([value, label, hint], i) => el("label", { class: "method" },
    el("input", { type: "radio", name, value, checked: i === 0 }),
    el("span", {}, label, hint ? el("small", {}, hint) : null))));

export function openCheckout(ctx, pet, amount, onDone, { monthly = false } = {}) {
  const name = nameInSentence(pet);
  const cta = (v) => t(monthly ? "plan.cta" : "co.confirm", { amount: rm(v) });
  const err = el("p", { class: "error-text", role: "alert" });
  const amountIn = el("input", { id: "co-amount", type: "number", inputmode: "numeric", min: 5, max: 5000, step: 1,
    value: amount > 0 ? amount : "", required: true });
  const who = el("input", { id: "co-who", type: "text", placeholder: t("co.namePh"), maxlength: 40, autocomplete: "nickname" });
  const confirm = el("button", { type: "submit", class: "btn primary big" }, cta(amount || 0));
  amountIn.addEventListener("input", () => { confirm.textContent = cta(Number(amountIn.value) || 0); showFee(); });
  // The gateway's fee, shown before paying (rates: ml/funding_inputs.json).
  const feeLine = el("p", { class: "hint", "aria-live": "polite" });
  const showFee = () => {
    const v = Number(amountIn.value) || 0, f = ctx.fees[form.querySelector("input[name=method]:checked").value];
    const fee = f.pct * v + f.fixed;
    feeLine.textContent = v >= 5 ? t("co.fee", { fee: "RM" + fee.toFixed(2), rest: "RM" + (v - fee).toFixed(2) }) : "";
  };

  // novalidate: our own message, in the page language (the browser's bubble uses its own)
  const form = el("form", { method: "dialog", class: "co-form", novalidate: true, onsubmit: (e) => {
    e.preventDefault();
    const v = Math.round(Number(amountIn.value));
    if (!(v >= 5 && v <= 5000)) { err.textContent = t("co.invalid"); amountIn.focus(); return; }
    const stop = paymentLimit(payments(), v);
    if (stop) {
      err.textContent = stop.reason === "burst" ? t("co.limitBurst", { n: PAY_LIMITS.burst, m: stop.minutes })
        : t("co.limitDay", { n: PAY_LIMITS.perDay, amount: rm(PAY_LIMITS.rmPerDay) });
      err.scrollIntoView({ block: "center" });
      return;
    }
    notePayment(v);
    const picked = (n) => form.querySelector(`input[name=${n}]:checked`).value;
    const gift = { petId: pet.PetID, amount: v, method: picked("method"), who: who.value.trim() };
    if (monthly) {
      const plan = addPlan({ ...gift, onAdopt: picked("adopt") });
      addGift({ ...gift, planId: plan.id });
      changePlan(plan.id, { next: clock() + PERIOD });
    } else addGift(gift);
    addUpdate({ kind: "paid", petId: pet.PetID, day: clock(), amount: v });
    success(name, v, monthly, onDone);
  } },
  el("div", { class: "grabber", "aria-hidden": "true" }),
  el("h2", { id: "checkout-title" }, t(monthly ? "co.titleMonthly" : "co.title", { name })),
  el("p", { class: "sandbox" }, t("co.sandbox")),
  el("div", { class: "field" }, el("label", { for: "co-amount" }, t(monthly ? "co.amountMonthly" : "co.amount")), amountIn, err,
    monthly ? el("p", { class: "hint" }, t("co.schedule")) : null),
  pet.verified ? null : el("p", { class: "note" }, t("pet.unverified")),
  monthly ? choices("adopt", t("co.onAdopt"), [["move", t("co.move"), t("co.moveHint")], ["stop", t("co.stop")]]) : null,
  choices("method", t("co.method"), METHODS[monthly ? "monthly" : "once"].map((m) => [m, t(`co.${m}`)])),
  feeLine,
  el("div", { class: "field" }, el("label", { for: "co-who" }, t("co.name")), who),
  el("div", { class: "co-actions" },
    el("button", { type: "button", class: "btn", onclick: () => dialog.close() }, t("co.cancel")), confirm));

  for (const r of form.querySelectorAll("input[name=method]")) r.addEventListener("change", showFee);
  showFee();
  dialog.replaceChildren(form);
  dialog.showModal();
  dialog.scrollTop = 0;
  amountIn.focus({ preventScroll: true });
}

function success(name, amount, monthly, onDone) {
  const done = el("button", { type: "button", class: "btn primary big", onclick: () => dialog.close() }, t("co.done"));
  const see = el("a", { class: "btn", href: "#/sponsoring", onclick: () => dialog.close() }, t("co.seeUpdates"));
  dialog.replaceChildren(el("div", { class: "co-form co-done", role: "status" },
    el("div", { class: "grabber", "aria-hidden": "true" }),
    el("p", { class: "co-check", "aria-hidden": "true" }, "✓"),
    el("h2", { id: "checkout-title" }, t(monthly ? "co.thanksMonthly" : "co.thanks", { amount: rm(amount), name })),
    monthly ? el("p", {}, t("co.next", { date: dateShort(nowMs(clock() + PERIOD)) })) : null,
    el("p", { class: "note" }, t("co.receipt")),
    done, see));
  done.focus();
  dialog.addEventListener("close", () => onDone?.(), { once: true });
}

/** This donor's running sponsorship of a pet, if any. */
export const planFor = (petId) => activePlans().find((p) => p.petId === petId);

// Tap on the dimmed backdrop closes the sheet.
dialog.addEventListener("click", (e) => { if (e.target === dialog) dialog.close(); });
