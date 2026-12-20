# Money flow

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
| Size of the monthly amount | Expected 90-day cost ÷ expected number of payments, from the stay model; donors can give a share of it | On held-out predictions it collects 99.8% of the cost ([monthly_plan.json](monthly_plan.json)) |
| Monthly sponsorship after adoption | The sponsor chooses at checkout: move the same amount to the pet with the highest need in the same state, or stop. They are told first and nothing is charged for 7 days | Steady funding without a subscription trap |
| Fees | Payment fee from the gift, shown before paying; PetFinder.my keeps an optional tip only | Sustains the platform without a hidden cut |
| Tax | No deduction claims unless the payee is approved under section 44(6) | Malaysian law; already in the app's receipt text |

## Fees

Read from the gateways' own price pages on Dec 19, 2026. The app uses Billplz's Basic plan (no annual
fee) because it lists every method we need, including automatic monthly payments.

| Method | Fee (Billplz Basic) | On RM30 | On RM100 |
|---|---|---|---|
| DuitNow QR, Touch 'n Go | 1.5% | RM0.45 | RM1.50 |
| Debit or credit card | 1.8% | RM0.54 | RM1.80 |
| Online banking (FPX) | RM1.25 | RM1.25 | RM1.25 |
| Automatic monthly payment | 2.3% + RM1.25 | RM1.94 (6.5%) | RM3.55 |

- The column order on [Billplz's page](https://main.billplz.com/pricing) was inferred, so confirm it before signing.
- Other gateways differ: [HitPay](https://hitpayapp.com/my/pricing) charges RM2.50 for FPX and 1.2% for DuitNow QR;
  [Curlec](https://curlec.com/pricing/) 1.5% for FPX (at least RM1); [toyyibPay](https://www.toyyibpay.com/pricing-plans/)
  charges registered non-profits nothing for FPX.
- **Small monthly gifts lose the most to fees.** Collecting RM90 every three months instead of RM30 a month
  would cut the fee from 6.5% to 3.7%. Worth offering at launch.

## Funds raised against running cost, per 1,000 visitors

| | Low | Central | High |
|---|---|---|---|
| Visitors who give | 0.3% | 0.8% | 1.6% |
| Raised in the first year | RM69 | RM504 | RM2,880 |
| Payment fees | RM3 | RM20 | RM106 |
| Hosting, at 10,000 visitors a month | RM2 | RM2 | RM2 |
| Staff time | RM12 | RM25 | RM53 |
| Identity checks | RM12 | RM31 | RM62 |
| **Left for the pets** | **59%** | **85%** | **92%** |

- High uses the average for nonprofit websites, [1.6% of visitors](https://mrbenchmarks.com/website-performance) (mostly US charities).
  Central assumes half of that, because PetFinder.my's visitors come to adopt.
- Static pages are [free to serve](https://developers.cloudflare.com/pages/functions/pricing/). The cost is one small server
  for the ledger, limits and review queue, [USD 5 a month](https://developers.cloudflare.com/workers/platform/pricing/).
- **People cost far more than computers.** Staff match each new rescuer's bank account to their identity check, read clinic
  receipts, and look at possible copies and sponsors' reports: about 1.1 hours per 1,000 visitors in the central case.
- An hour costs RM22, from the [median clerical wage of RM2,693 a month](https://ringgitplus.com/en/blog/education-career/median-salary-climbs-5-3-to-rm2940-in-2025.html),
  plus employer contributions, over 140 working hours. An identity check with a national registration lookup is
  [USD 0.92](https://didit.me/solutions/countries/malaysia.md).
- The minutes per check are our assumptions, and every giver is counted as bringing a new rescuer, which is the most work
  there could be. With slow checks (15 minutes a rescuer), 74% is left for the pets in the central case and only 12% in the low one.
- So identity checks should start only when a pet has gifts waiting. Tips or PetFinder.my's own budget must
  cover about RM57 per 1,000 visitors for people and the server, or it has to come out of the gifts.
- Every input and its source: [ml/funding_inputs.json](../ml/funding_inputs.json).

## Questions for PetFinder.my before launch

- Which licensed gateway does it already use, and does that gateway pay out to individuals as well as companies?
- Does it already check rescuers' identities, and what does that cost? Our figure is one vendor's list price.
- Who would pay for the checks: tips, PetFinder.my's budget or a share of gifts?
- Are donors happy for unused money from a single gift to move to another pet? Monthly sponsors already choose at checkout.
- How are payouts to individual rescuers taxed?
