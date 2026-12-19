// Sandbox checkout: a bottom sheet (dialog) with the amount, a Malaysian payment method
// (DuitNow QR, FPX and Touch 'n Go first, cards last: reports/kyc_malaysia.md) and an
// optional name for the sponsor list. Nothing is charged; the gift is stored on this
// device so the pet's progress and sponsor list update.
import { t } from "../i18n/index.js";
import { listingName } from "../i18n/names.js";
import { rm } from "../assistant/card.js";
import { addGift } from "./store.js";
import { el } from "./dom.js";

const dialog = document.getElementById("checkout");
const METHODS = ["duitnow", "fpx", "tng", "card"];

export function openCheckout(ctx, pet, amount, onDone) {
  const name = listingName(pet);
  const err = el("p", { class: "error-text", role: "alert" });
  const amountIn = el("input", { id: "co-amount", type: "number", inputmode: "numeric", min: 5, max: 5000, step: 1,
    value: amount > 0 ? amount : "", required: true });
  const who = el("input", { id: "co-who", type: "text", placeholder: t("co.namePh"), maxlength: 40, autocomplete: "nickname" });
  const confirm = el("button", { type: "submit", class: "btn primary big" }, t("co.confirm", { amount: rm(amount || 0) }));
  amountIn.addEventListener("input", () => { confirm.textContent = t("co.confirm", { amount: rm(Number(amountIn.value) || 0) }); });

  // novalidate: our own message, in the page language (the browser's bubble uses its own)
  const form = el("form", { method: "dialog", class: "co-form", novalidate: true, onsubmit: (e) => {
    e.preventDefault();
    const v = Math.round(Number(amountIn.value));
    if (!(v >= 5 && v <= 5000)) { err.textContent = t("co.invalid"); amountIn.focus(); return; }
    const method = form.querySelector("input[name=method]:checked").value;
    addGift({ petId: pet.PetID, amount: v, method, who: who.value.trim() });
    success(name, v, onDone);
  } },
  el("div", { class: "grabber", "aria-hidden": "true" }),
  el("h2", { id: "checkout-title" }, t("co.title", { name })),
  el("p", { class: "sandbox" }, t("co.sandbox")),
  el("div", { class: "field" }, el("label", { for: "co-amount" }, t("co.amount")), amountIn, err),
  el("fieldset", { class: "field methods" }, el("legend", {}, t("co.method")),
    METHODS.map((m, i) => el("label", { class: "method" },
      el("input", { type: "radio", name: "method", value: m, checked: i === 0 }), el("span", {}, t(`co.${m}`))))),
  el("div", { class: "field" }, el("label", { for: "co-who" }, t("co.name")), who),
  el("div", { class: "co-actions" },
    el("button", { type: "button", class: "btn", onclick: () => dialog.close() }, t("co.cancel")), confirm));

  dialog.replaceChildren(form);
  dialog.showModal();
  amountIn.focus();
}

function success(name, amount, onDone) {
  const done = el("button", { type: "button", class: "btn primary big", onclick: () => dialog.close() }, t("co.done"));
  dialog.replaceChildren(el("div", { class: "co-form co-done", role: "status" },
    el("div", { class: "grabber", "aria-hidden": "true" }),
    el("p", { class: "co-check", "aria-hidden": "true" }, "✓"),
    el("h2", { id: "checkout-title" }, t("co.thanks", { amount: rm(amount), name })),
    el("p", { class: "note" }, t("co.receipt")),
    done));
  done.focus();
  dialog.addEventListener("close", () => onDone?.(), { once: true });
}

// Tap on the dimmed backdrop closes the sheet.
dialog.addEventListener("click", (e) => { if (e.target === dialog) dialog.close(); });
