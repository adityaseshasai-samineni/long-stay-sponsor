# Money flow (draft, weeks 6–7)

Answers the writeup's required question: who pays, and how the money reaches
PetFinder.my, shelters or individual rescuers. The in-app version is `#/how` on the donor
site, in four languages. This is the design for launch; in the demo everything below is
simulated.

```
Donor ──pays──▶ PetFinder.my (merchant of record)
                through a licensed Malaysian payment gateway
                  │  payment fee deducted, shown before paying
                  ▼
          Ledger per pet (goal capped by the cost model)
                  │
     verified rescuer or shelter (e-KYC + bank account in own / shelter's name
                  │                + PetFinder.my account history)
                  ▼
   monthly: food and routine care        on receipt: vet items
                  │
     adopted early ──▶ surplus to the rescuer's next long-stayer,
                       else the highest-need pet in the same state
```

## Decisions

| Question | Choice | Why |
|---|---|---|
| Who holds the money | PetFinder.my, via a licensed gateway | Rescuers shouldn't handle card data; donors fear paying strangers' personal accounts (reports/kyc_malaysia.md) |
| Who can be paid | Rescuers and shelters that pass the gateway's e-KYC, with a bank account in their own or their shelter's name, plus a PetFinder.my account history check | Most PetFinder.my listings come from individual rescuers, so "registered charities only" would exclude most pets |
| What is paid, when | Food and routine care monthly; vet items on an uploaded clinic receipt | Ties payouts to the itemised goal; limits the loss from a fake listing to one month of food |
| Goal size | Set by the cost model, with shelter or individual-rescuer prices; above RM2,000 for 30 days a person checks first | A rescuer can't type in an amount. Claiming extra pets or injuries below that limit is still possible, so vet items are paid on receipts |
| Before the identity check | Gifts are held, and returned if the rescuer hasn't passed within 30 days | A fake rescuer never receives money |
| While a listing is being checked | No payouts and no monthly charges; if it is removed, unused money goes back to the sponsors | One report can't hide a pet, but money can't leave either |
| Surplus after adoption | Same rescuer's longest-waiting pet, else the highest-need pet in the state; the donor is told | Keeps money where the donor meant it to go |
| Monthly sponsorships | One consent, then a payment every 30 days until adoption, through [DuitNow AutoDebit](https://docs.developer.paynet.my/docs/duitNow-AutoDebit/introduction/overview) (bank or e-wallet) or a card. Plain FPX stays for single gifts | [FPX needs the payer's approval each time](https://docs.stripe.com/payments/fpx) |
| Size of the monthly amount | Expected 90-day cost ÷ expected number of payments, from the stay model; donors can give a share of it | On held-out predictions it collects 99.9% of the cost ([monthly_plan.json](monthly_plan.json)) |
| Monthly sponsorship after adoption | The sponsor chooses at checkout: move the same amount to the pet with the highest need in the same state, or stop. They are told first and nothing is charged for 7 days | Steady funding without a subscription trap |
| Fees | Payment fee from the gift, shown before paying; PetFinder.my keeps an optional tip only | Sustains the platform without a hidden cut |
| Tax | No deduction claims unless the payee is approved under section 44(6) | Malaysian law; already in the app's receipt text |

## Still open (week 9)

- **Fees with sources:** current FPX, DuitNow, Touch 'n Go and card rates from licensed
  Malaysian gateways, and the fee share of a typical RM30–50 gift. This goes into cost
  per 1,000 users.
- **Gateway e-KYC for individuals:** which licensed gateways onboard individuals (not
  only companies), and how payouts to individuals are taxed.
- **Payout volume:** one transfer per rescuer per month, so bank-transfer costs stay small.
- Surplus rule: confirm with PetFinder.my that moving unused money from a single gift is
  acceptable to donors. Monthly sponsors already choose at checkout.
- Which licensed gateways offer DuitNow AutoDebit to a platform like PetFinder.my, and its fees.
