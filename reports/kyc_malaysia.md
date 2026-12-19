# Know your customer: who uses Long-Stay Sponsor in Malaysia, and what they expect

*Dec 19, 2026. "KYC" here means **know your customer**: who the users are and what that
means for the design. Identity checks on rescuers who receive money (regulatory KYC) are a
separate item, noted at the end.*

## The short version

- **Phones and WhatsApp.** Our users are on phones, and most are on WhatsApp. Android leads,
  but iOS is large. Speed is not the constraint; habits are.
- **Several languages.** Malay is the national language. English dominates online and in our
  own data, where almost every listing description is English. Chinese and Tamil speakers
  are large communities. Offer all four, default to the browser's language, and never force
  a single one.
- **Trust is earned with specifics.** Donation scams on social media are a live public
  concern; Malaysia's anti-corruption agency, MACC, warned about them in 2026. Donors trust
  information quality, credibility and easy payment.
- **Cats and dogs aren't culturally equal.** For many Malay Muslims, dogs carry a religious
  impurity rule. Never assume a species. Let people choose, and make filtering easy.
- **Most rescuers are individuals.** Most post once or twice, often several young animals together, and they aren't
  organisations with staff. The tool has to be quick, forgiving and plain.

## 1. The customers

| Who | What they do | How many | What they need from us |
|---|---|---|---|
| **Rescuers and fosterers** (listing assistant users) | List animals they've taken in | PetFinder.my reports 26,000+ rescuers and shelters [PF-SAVE]. In our data, 5,595 rescuers; 68% posted once; 23% of listings are for more than one pet | Quick, plain guidance; no jargon; help that works in their language; never a feeling of being judged |
| **Donors and sponsors** (donor feed, weeks 5–6) | Give money for a specific pet's care | Malaysia's public; 25.1 M social-media users (70% of the population) [DR25] | Confidence the pet and rescuer are real, that money goes where stated, and a payment method they already use |
| **PetFinder.my** (operator) | Runs the platform | 200,000+ animals listed, 80,000+ adopted [PF-SAVE] | Near-zero running cost, low moderation load, no scam risk to its reputation |

**Where they are.** 84% of listings in our data come from Selangor (58%) and Kuala Lumpur
(26%), then Penang (6%), Johor (3%) and Perak (3%). This is urban, connected Klang Valley first.

## 2. Evidence

| Topic | Finding | Source |
|---|---|---|
| Internet | 34.9 M internet users (Jan 2025) | [DR25] |
| Social media | 25.1 M user identities, 70.2% of the population (Jan 2025) | [DR25] |
| Messaging | ~92% of internet users use WhatsApp monthly; Facebook ~87% (2024) | [STAT-SM] |
| Phones | Android ≈ 54–66%, iOS ≈ 34–46% of mobile traffic, depending on month (2026) | [SC] |
| Speed | Median mobile download 154 Mbps, 25th in the world (Apr 2026) | [OOKLA] |
| Payments | QR payments are now Malaysians' most preferred method; Touch 'n Go is the most used e-wallet, then MAE, ShopeePay, Setel, GrabPay | [RP25] |
| Payments, e-commerce mix | Bank transfer (FPX) ~35%, e-wallets ~26%, credit cards ~16% (vendor figure) | [ANTOM] |
| Languages | Malay is the official language; English is widely used in business; Chinese (several varieties) and Tamil are major community languages | [WIKI-LANG] |
| Online reading | >60% of Malaysians read English Wikipedia rather than the Malay or Chinese editions (2015 study) | [MKINI-WIKI] |
| Our data | 97% of 14,993 listing descriptions are English; ~1% contain Chinese characters; ~3% use common Malay words; none Tamil script | our analysis |
| PetFinder.my app | Listed as English only on the App Store | [APP] |
| Donor trust | Information quality, service quality and trust drive donation intention on Malaysian crowdfunding platforms | [IJSE24], [MDPI23] |
| Scams | MACC: social media is the main channel for public donation appeals, and unregulated groups exploit it; verify before giving | [NST-MACC] |
| Tax | Donations are tax-deductible only to organisations approved under section 44(6), and only with that organisation's own receipt | [LHDN] |
| Culture: hierarchy | Hofstede scores: power distance 104 (very high), individualism 26 (collectivist). Endorsements and recognised bodies carry weight. Old data, use with care | [HOF] |
| Culture: pets | Cats are about 3 in 4 owned pets, dogs about 15%. Under the Shafi'i school followed in Malaysia, dogs are classed as a major impurity, and Muslim dog owners can face backlash | [STAR-PETS], [SCMP] |
| Generosity | Malaysia ranked 10th in the CAF World Giving Index in 2015–16 (latest Malaysia ranking found) | [MMAIL] |

**Gaps.** No Malaysia-specific study of app-language preference turned up, and no survey of
which payment method donors use for charity. The design below treats both as hypotheses to
test with real rescuers and donors.

## 3. Personas (hypotheses to validate, not research findings)

1. **Nurul, 29, Shah Alam. Rescues street cats.**
   - Uses: Android phone, WhatsApp all day; reads English and Malay, prefers Malay for chat.
   - Situation: has four kittens and lists them together.
   - Needs: to see quickly what's missing from the listing, and to send the card to her
     WhatsApp group to raise vet money.
2. **Mr Lim, 61, Penang. Volunteers at a small shelter.**
   - Uses: reads Chinese first, English fine; uses larger text on his phone.
   - Needs: big, clear controls and numbers; no clutter.
3. **Kavitha, 34, Petaling Jaya. Donor.**
   - Uses: iPhone; pays with DuitNow QR and Touch 'n Go.
   - Situation: has seen donation scams on Facebook.
   - Needs: proof that the pet is real, an itemised cost, and a receipt.
4. **Daniel, 41, Kuala Lumpur. Office worker and occasional donor.**
   - Situation: would sponsor a cat but not a dog. Wants to filter without explaining himself.

## 4. What this means for the design

| Finding | Design decision | Status |
|---|---|---|
| Multilingual country; English dominates online; Malay is national; Chinese and Tamil are large communities | **Four languages: English, Bahasa Melayu, 中文 (Simplified), தமிழ்.** Language names written in their own script. Default from the browser's language, remembered on the device. Breed names stay in English, as in the PetFinder data | **Done this week** |
| 97% of training descriptions are English | Say plainly that the description check learned mostly from English listings, so other languages are scored less reliably. Never penalise someone for writing in Malay, Chinese or Tamil | **Done** (note under the description box) |
| WhatsApp is near-universal; fundraising happens in chats | **Share to WhatsApp** button on the kennel card: a ready-made message with the wait, care cost and items. It opens WhatsApp only when tapped, and nothing is sent anywhere else | **Done** |
| Cultural sensitivity about dogs; cats are the majority of pets | **No default species.** The rescuer picks dog or cat before the card fills in. The donor feed (weeks 5–6) gets a species filter it remembers | **Done** (assistant); feed later |
| Phones: Android majority, many mid-range; fast networks | Mobile-first layout, ≥44 px touch targets, system fonts per script (Noto Sans Tamil, PingFang/Noto Sans SC) so nothing extra downloads. Keep the first-visit download small | Done; page weight measured in week 8 |
| Older and low-vision users | Respect the phone's text size (all sizes in rem), high-contrast mode, larger line height for Tamil script | **Done** |
| Donors fear scams; trust comes from specifics and credible bodies | Donor side: verified-rescuer badge (PetFinder.my account age and adoption history), photos from the rescuer, itemised costs with cited prices, public per-pet ledger, and "how we check" page. No vague appeals | Weeks 5–7 |
| Tax receipts only from 44(6)-approved organisations | Never imply tax deductibility. Show "tax-deductible receipt" only for approved organisations, with a link to LHDN's check | Weeks 5–7 |
| QR and e-wallets lead; FPX big online | Sandbox checkout offers **DuitNow QR, FPX online banking, Touch 'n Go eWallet** first, cards after; preset amounts in RM | Weeks 5–6 |
| Super-app habits (Shopee, Grab, Touch 'n Go): bottom navigation, cards, clear status | Donor app uses a bottom tab bar and card lists. The assistant stays a single focused form, which is right for one task | Weeks 5–6 |
| Collectivist, high power distance | Warm, respectful tone; "we" not "you must"; endorsements (SPCA prices, PetFinder.my) shown as sources, not as pressure | Copy done; badges later |
| Festive giving seasons (Hari Raya, Chinese New Year, Deepavali) | Seasonal sponsor campaigns in the feed | Week 8 idea |

## 5. Translation quality and how to check it

- **How the translations were made.** The Malay, Chinese and Tamil versions were written for
  this demo by an AI model, not a professional translator.
- **Malay and Chinese:** plain, standard Malaysian usage, likely to be understandable, but they
  need a native speaker's review before launch.
- **Tamil:** a native reviewer is essential. Machine Tamil is the most likely to read stiffly.
- **The fix:** every string is in one file per language
  (`web/src/i18n/ms.js`, `zh.js`, `ta.js`), so a reviewer can correct them without touching code.
- **Validation plan, week 7:**
  - five rescuers, at least one per language, try the assistant on their phone;
  - track time to complete a listing, any word they didn't understand, and whether they
    would share the card.

## 6. Not covered here: identity checks for payouts

When money flows (weeks 5–7, sandbox only), rescuers who receive funds will need identity
and bank-account verification (e-KYC under Bank Negara Malaysia's rules) through a licensed
payment provider. We won't build that. The writeup will say which provider-side checks a
real launch needs.

## Sources

- [DR25] DataReportal, *Digital 2025: Malaysia*. https://datareportal.com/reports/digital-2025-malaysia
- [STAT-SM] Statista, social network reach in Malaysia (citing We Are Social, DataReportal, Meltwater). https://de.statista.com/statistik/daten/studie/505966/umfrage/reichweite-von-social-networks-in-malaysia
- [SC] StatCounter, mobile OS market share, Malaysia. https://gs.statcounter.com/os-market-share/mobile/malaysia
- [OOKLA] Technave, "Malaysia is currently ranked 25th for the best mobile internet speed in the world". https://technave.com/gadget/Malaysia-is-currently-ranked-25th-for-the-best-mobile-internet-speed-in-the-world-46713.html
- [RP25] RinggitPlus, "Digital payments now lead the way as Malaysians shift away from cash". https://ringgitplus.com/en/blog/personal-finance-news/digital-payments-now-lead-the-way-as-malaysians-shift-away-from-cash.html
- [ANTOM] Antom, comparing payment methods in Malaysia (vendor data). https://knowledge.antom.com/comparing-payment-methods-in-malaysia
- [WIKI-LANG] Wikipedia, *Languages of Malaysia*. https://en.wikipedia.org/wiki/Languages_of_Malaysia
- [MKINI-WIKI] Malaysiakini, "More M'sians reading Wikipedia in English than in BM, Chinese". https://www.malaysiakini.com/news/433316
- [APP] Apple App Store, PetFinder.my. https://apps.apple.com/my/app/petfinder-my/id381962829
- [PF-SAVE] PetFinder.my, Project SAVE. https://www.petfinder.my/ProjectSAVE (read via search results only; we don't access the live site)
- [IJSE24] International Journal of Social Economics, donation-based crowdfunding in Malaysia. https://ideas.repec.org/a/eme/ijsepp/ijse-04-2023-0291.html
- [MDPI23] *Sustainability* 15(5):4301, "Why Do Donors Donate? A Study on Donation-Based Crowdfunding in Malaysia". https://mdpi.com/2071-1050/15/5/4301
- [NST-MACC] New Straits Times, "Absence of NGO law leads to abuse of online fundraising, says MACC" (2026). https://www.nst.com.my/amp/news/nation/2026/06/1476576/absence-ngo-law-leads-abuse-online-fundraising-says-macc
- [LHDN] Inland Revenue Board of Malaysia, donation receipts. https://www.hasil.gov.my/en/institusi-organisasi-tabung/resit-derma-sumbangan/
- [HOF] LibreTexts, Hofstede's dimensions of culture (tables from Hofstede 1997). https://socialsci.libretexts.org/Bookshelves/Communication/Intercultural_Communication/Intercultural_Communication_(Ahrndt)/03%3A_Beliefs_Values_and_Cultural_Universals/3.02%3A_Hofstede's_Dimensions_of_Culture_Theory
- [STAR-PETS] The Star, "Malaysia's growing pet love story" (2025). https://www.thestar.com.my/metro/metro-news/2025/07/12/malaysias-growing-pet-love-story
- [SCMP] South China Morning Post, "How Malaysia's dogs became political animals". https://www.scmp.com/week-asia/society/article/2106109/how-malaysias-dogs-became-political-animals
- [MMAIL] Malay Mail, "Malaysia 10th most generous country" (2015). https://www.malaymail.com/news/malaysia/2015/11/11/malaysia-10th-most-generous-country-survey-shows/1003015
