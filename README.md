# Long-Stay Sponsor

Some pets on PetFinder.my are adopted in days. More than a quarter are still waiting after
100 days. **Long-Stay Sponsor** predicts which pets are likely to wait, turns that into a
costed goal in ringgit, and shows donors the pets that need a sponsor most.

Built for the Kaggle hackathon [PetFinder.my - AI Fur Good](https://www.kaggle.com/competitions/petfinder-ai-fur-good).

**Live demo:** https://adityaseshasai-samineni.github.io/long-stay-sponsor/ ([listing assistant](https://adityaseshasai-samineni.github.io/long-stay-sponsor/assistant.html))

> Work in progress. Payments are simulated and no money moves. Every pet, sponsor and gift in
> the demo is invented, because the competition data can't be republished. The predicted waits,
> need scores and goals are real model output.

## What it does

- **For donors:** a feed ranked by need, a page per pet with an itemised 30-day goal, a sandbox
  checkout (DuitNow QR, FPX, Touch 'n Go, card), and a page on how money would reach the pet.
- **Monthly sponsorships until adoption:** the amount is sized by the pet's expected wait. After
  an adoption, the sponsor's choice applies: stop, or move on to the next pet in need. Sponsors get
  updates, and the demo can skip ahead a month to show them.
- **For rescuers:** a listing assistant that estimates the wait and the cost of care as they
  type, scores cover photos, and suggests only changes the evidence supports. The models run in the
  browser, so nothing typed or uploaded leaves the device. A finished listing can be published to
  the sponsor feed (in the demo, on the same device only).
- **Safeguards:** new listings are compared with earlier ones for copied photos and text, unusually
  high costs wait for a person, gifts are held until a rescuer passes an identity check (simulated),
  payments and reports are limited, and a review page shows the evidence.
- **Languages:** English, Bahasa Melayu, 中文 and தமிழ். The translations were written with an AI model and
  still need a native speaker's review.

## How well the model does

14,993 past listings, 5-fold cross-validation with folds grouped by rescuer:

| Model | AUC for 100+ days | QWK | Log loss |
|---|---|---|---|
| Class mix | 0.500 | 0.000 | 1.465 |
| Rule table | 0.670 | 0.235 | 1.416 |
| Logistic regression | 0.744 | 0.364 | 1.377 |
| LightGBM | 0.750 | 0.380 | 1.360 |
| + description text | 0.758 | 0.384 | 1.356 |
| + cover-photo appeal | 0.764 | 0.398 | 1.349 |
| + the rescuer's earlier listings (used in the app) | 0.780 | 0.403 | 1.331 |

The last row counts how many pets the rescuer had listed before. The data has no dates, so each rescuer's
listings are put in a random order, and the correction never sees the total. It closes the model's biggest gap: for a
rescuer's first listing, 39% waited 100+ days, and the prediction moves from 31% to 39%
([results](reports/need_score.json), ten random orders). The need score that ranks the feed, which ignores photos and
text so that a weak listing can't climb, reaches an AUC of 0.75.

**Who gets into the feed:** pets with one photo and ten words, which is 83% of those that waited 100+ days. The first
version asked for three photos and 20 words and would have shut out 58% of them.

Monthly sponsorships, tested on the same held-out predictions: the model-sized amount would collect
99.8% of the cost of care over 90 days, and 99–101% in every fifth of predicted risk. Assuming the
same wait for every pet gives 92–106%; billing each month's goal gives 148%
([results](reports/monthly_plan.json)).

The copy check, tested on 14,652 cover photos: it asks a person to look at 0.7% of listings and
finds 98–100% of copies that were shrunk, recoloured, mirrored, captioned or cropped by 10%, 89% of 20%
crops, but only a third of 30% crops and screenshots ([results](reports/duplicates.json)).

Two more checks send a listing to a person: no photo shows a dog or cat (0.5% of real listings; caught 87 of 98 pictures
without a pet, a small and easy test), or most of the description isn't words the text model knows (1 of 13,580 real
descriptions) ([results](reports/listing_checks.json)).

**Why rank by need:** pets still waiting after 100 days are 28% of listings but at least 59% of the cost of food
and routine care ([wait_costs.json](reports/wait_costs.json)). In 400 simulated worlds with randomly drawn, invented donors, the
app's feed order raised about as much as newest-first (0.92–1.13 times) and sent 2.6 times as much to
those pets (2.0–3.5 times) ([results](reports/feed_sensitivity.json)).

**Against "longest waiting first", which needs no model:** that order, with the same rotation, already sends 2.4 times as much.
Ours sends 1.08 times as much again (0.88–1.24), and more in 79% of worlds. The model's clearer advantage is time: among pets
listed for under 30 days, 71% of its top tenth waited 100+ days, against 50% for days waited ([results](reports/early_need.json)).

**Funds against cost:** RM70–2,900 raised per 1,000 visitors (central RM500), against about RM2 of hosting,
4% in payment fees and about RM56 of staff time and identity checks. About 85% is left for the pets. The range is wide because it rests on other charities' numbers
([money flow](reports/money_flow.md)).

**Why there is no server:** the demo is a static site. The models run in the browser, and gifts and published listings
are saved on the visitor's own device. That keeps it free to run and private, but nothing is shared between visitors. A
live version needs one small server for the ledger, shared listings and limits.

Known limits: the data is from about 2018–19 and has no dates, so the order of each rescuer's listings is assumed;
first listings now fill 73% of the top tenth of the feed, so at launch the count must follow the verified person and not
the account; donor behaviour has only been simulated. The full analysis is in
[notebooks/long_stay_sponsor.ipynb](notebooks/long_stay_sponsor.ipynb).

## Run the web app

```bash
cd web
npm ci
npm run dev          # http://localhost:5173/ and /assistant.html
npm run build        # static site in web/dist/
npm run i18n:check   # every language has the same strings
npm run safeguards:check   # copy, pet and text checks, limits and review rules (copy check needs the photo fixtures)
```

Pushing to `main` deploys the site to GitHub Pages (`.github/workflows/pages.yml`).

## Reproduce the models

The data is not in this repository. Accept the rules of both earlier competitions on Kaggle, log
in, then download it:

```bash
uv sync
uv run kaggle auth login
bash scripts/download_data.sh
```

The photo step also needs `mobilenetv2-12`, `mobilenetv2-12-int8`, `efficientnet-lite4-11` and
`efficientnet-lite4-11-int8` from the [ONNX Model Zoo](https://github.com/onnx/models) in
`data/backbones/`.

```bash
cd ml
uv run python train_stay.py                        # baselines and first model
uv run python tune_stay.py                         # LightGBM settings
uv run python photo_features.py build-backbones
uv run python photo_features.py embed paw
uv run python photo_features.py embed adopt mnv2_int8
uv run python photo_appeal.py                      # photo models compared
uv run python build_photo.py mnv2_int8 no          # shipped photo model + a score per listing
uv run python photo_stay.py                        # does appeal predict the wait?
uv run python need_score.py                        # need score, rescuer history, entry rule
uv run python photo_within.py                      # same-rescuer checks
uv run python whatif_effects.py
uv run python build_final.py vector+seg yes        # shipped stay model
uv run python monthly_plan.py                      # monthly amounts, tested on held-out predictions
uv run python duplicates.py                        # copied photos and text
uv run python listing_checks.py                    # does a photo show a pet, is the text readable
uv run python early_need.py                        # the need score against days waited
uv run python feed_sim.py                          # simulated donors (synthetic)
uv run python wait_costs.py                        # what long waits cost
uv run python feed_sensitivity.py                  # feed orders in 400 simulated worlds
uv run python funding_model.py                     # funds raised against running cost
uv run python build_demo_pets.py                   # invented demo pets
cd ../web && npm run parity && npm run parity:photo   # browser matches Python
```

## Layout

| Folder | Contents |
|---|---|
| `ml/` | Models, cost model, evaluation |
| `web/` | Donor app and listing assistant (static, no server) |
| `video/` | Records the demo video from the real app (Firefox and GStreamer) |
| `notebooks/` | The Kaggle notebook and its source |
| `reports/` | Results, charts, [user research](reports/kyc_malaysia.md), [money flow](reports/money_flow.md) |

## Licence

The code and the trained models are under the [Apache License 2.0](LICENSE): anyone may use, change
and share them, including commercially. The photo model is built on MobileNetV2 from the ONNX Model
Zoo, also Apache 2.0 ([credits](NOTICE)). The PetFinder.my competition data is not in this repository
and is not covered by this licence.
