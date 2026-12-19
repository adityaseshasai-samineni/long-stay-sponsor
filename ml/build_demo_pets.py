"""Invented demo pets for the public donor site.

The competition rules forbid publishing or redistributing the competition data, so the
public demo shows no real listing, photo or rescuer. Every pet here is made up: fields are
drawn independently from the hand-written ranges below and descriptions are assembled from
sentences written for this demo. Nothing is copied from, or sampled out of, a dataset row.

The predictions, need scores and goals shown for these pets are real model output: run
`npm --prefix web run catalog` afterwards (also part of `npm run build`).

Usage: uv run python ml/build_demo_pets.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1] / "web" / "public" / "data" / "demo_pets.json"
DOG, CAT = 1, 2

# (model breed id, weight): the ids the listing form uses
BREEDS = {DOG: [(307, 8), (141, 1), (205, 1), (179, 1), (218, 1), (109, 1), (20, 1), (213, 1)],
          CAT: [(266, 7), (265, 3), (264, 1), (299, 2), (292, 1), (285, 1), (254, 1)]}
STATES = [(41326, 8), (41401, 6), (41327, 3), (41336, 2), (41330, 2), (41332, 1), (41324, 1), (41325, 1), (41342, 1)]
AGES = [1, 2, 3, 4, 5, 6, 8, 10, 12, 14, 18, 24, 30, 36, 48, 60, 72, 84, 96]
NAMES = ["Milo", "Teh Tarik", "Kopi", "Biskut", "Luna", "Oyen", "Cincau", "Mochi", "Pandan", "Roti", "Sambal",
         "Kaya", "Bunga", "Comel", "Tofu", "Dodol", "Cendol", "Ginger", "Pepper", "Olive", "Satay", "Bulan",
         "Bintang", "Ombak", "Kuaci", "Laksa", "Nasi", "Cookie", "Peanut", "Maple", "Hazel", "Shadow", "Patches",
         "Socks", "Pearl", "Rusty", "Clover", "Daisy", "Bubur", "Ketupat", "Lemang", "Sago", "Soya", "Mango",
         "Durian", "Rambutan", "Kurma", "Halia", "Serai", "Manis", "Putih", "Coco", "Waffle", "Noodle", "Pickle",
         "Button", "Domino", "Pixel", "Comet", "Willow", "Juniper", "Basil", "Nutmeg", "Saffron", "Tiramisu",
         "Espresso", "Latte", "Mocha", "Truffle", "Sesame", "Wasabi", "Miso", "Dumpling", "Wonton", "Bao",
         "Kuih", "Onde", "Apam", "Karipap", "Murukku", "Laddu", "Jelebi", "Chapati", "Tosai", "Vadai", "Melur",
         "Kenanga", "Raya", "Embun", "Awan", "Pelangi", "Hujan", "Suria", "Kilat", "Guntur", "Angin", "Permata"]
DONORS = ["Anonymous", "Anonymous", "Demo sponsor A", "Demo sponsor B", "Demo sponsor C", "Demo sponsor D"]

# {N} starts a sentence, {n} sits inside one.
FOUND = ["{N} turned up behind a row of shops during a week of heavy rain and has been safe with us ever since.",
         "A neighbour heard crying from a storm drain, and that is how we met {n}.",
         "{N} was left in a box outside a vet clinic with a towel and half a bag of food.",
         "{N} had been living under a parked lorry at a market until the traders asked us to help.",
         "The previous family moved overseas and could not take {n} along.",
         "{N} followed one of our volunteers home from an evening walk and never left.",
         "We took in {n} when a construction site was being cleared.",
         "{N} was found at a petrol station, thin and covered in ticks, and has recovered well."]
TEMPER = ["Shy on the first day, then happy to sit close and ask for chin scratches.",
          "Full of energy in the morning and fast asleep by the afternoon.",
          "Gentle with children and calm around other animals.",
          "Curious about everything, especially shopping bags and shoelaces.",
          "Quiet, clean and easy to live with, even in a small apartment.",
          "Loves company and will follow you from room to room.",
          "A little nervous of loud noises, so a patient home would be best.",
          "Very food-motivated, which makes training easy."]
CARE = ["Eats well and is used to sleeping indoors.",
        "Had a small skin problem that has cleared up with treatment.",
        "Regular check-ups so far have found nothing to worry about.",
        "Walks on a leash and waits at the door.",
        "Uses the litter tray without fail."]
HOME = ["We hope for an indoor home that will keep up with vaccinations.",
        "A home visit and a short chat are all we ask for before adoption.",
        "We are looking for a family with time to play every day.",
        "Adopters should be ready for a long commitment.",
        "We would love to receive a photo now and then after adoption."]
GROUP = [["{N} were found together behind a row of shops during a week of heavy rain.",
          "A market trader had been feeding {n} and asked us to take over.",
          "{N} were left in a box outside a vet clinic with a towel and some food.",
          "We took in {n} when a construction site was being cleared."],
         ["They play hard, then fall asleep in a pile.",
          "One is bold, the others wait to see what happens first.",
          "They are used to people and come running at meal times.",
          "A little nervous of loud noises, but they settle quickly."],
         ["All of them eat well and sleep indoors.", "Check-ups so far have found nothing to worry about.",
          "A mild skin problem has cleared up with treatment."],
         ["They can go to separate homes, though pairs would be lovely.",
          "We hope for indoor homes that will keep up with vaccinations.",
          "A home visit and a short chat are all we ask for before adoption."]]
MALAY = ["{N} dijumpai berhampiran pasar malam dan kini sihat dan aktif.",
         "Sangat manja, suka bermain dan mudah mesra dengan orang baharu.",
         "Kami mencari keluarga yang sabar dan bersedia menjaga untuk jangka masa panjang.",
         "Makan dengan baik, tidur di dalam rumah dan tidak banyak ragam."]


def pick(rng, pairs):
    v, w = zip(*pairs)
    return int(rng.choice(v, p=np.array(w) / sum(w)))


def describe(rng, name: str, qty: int, species: int) -> str:
    if qty > 1:
        parts, big, small = GROUP, name or "These little ones", name or "these little ones"
    elif rng.random() < 0.15:
        return " ".join(MALAY).format(N=name or "Si comel ini")
    else:
        care = CARE[:4] if species == DOG else CARE[:3] + CARE[4:]
        parts, big, small = [FOUND, TEMPER, care, HOME], name or "This little one", name or "this little one"
    return " ".join(str(rng.choice(p)) for p in parts).format(N=big, n=small)


def main(n: int = 120, seed: int = 7) -> None:
    rng = np.random.default_rng(seed)
    names = list(rng.permutation(NAMES))
    pets = []
    for i in range(n):
        species = CAT if i % 2 else DOG
        qty = int(rng.choice([1, 1, 1, 1, 1, 2, 3, 4, 5]))
        age = int(rng.choice(AGES[:8] if qty > 2 else AGES))
        name = "" if rng.random() < 0.15 or not names else names.pop()
        if name and qty == 2 and names:
            name = f"{name} & {names.pop()}"
        elif name and qty > 2:
            name = f"{name} & friends"
        colours = list(rng.choice(np.arange(1, 8), size=int(rng.integers(1, 4)), replace=False))
        colours += [0] * (3 - len(colours))
        vacc, deworm = (int(rng.choice([1, 2, 3], p=p)) for p in ([.45, .45, .1], [.6, .3, .1]))
        listed = int(rng.integers(1, 76))
        gifts = int(rng.choice([0, 0, 1, 1, 2, 3, 4]))
        ledger = sorted(({"who": str(rng.choice(DONORS)), "amount": int(rng.choice([15, 30, 30, 50, 100])),
                          "days_ago": int(rng.integers(0, listed))} for _ in range(gifts)),
                        key=lambda g: g["days_ago"])
        pets.append({
            "PetID": f"demo-{i + 1:03d}", "Name": name, "Description": describe(rng, name, qty, species),
            "Type": species, "Breed1": pick(rng, BREEDS[species]), "Breed2": 0,
            "Gender": 3 if qty > 1 else int(rng.choice([1, 2])),
            "Color1": int(colours[0]), "Color2": int(colours[1]), "Color3": int(colours[2]),
            "MaturitySize": int(rng.choice([1, 2, 3], p=[.25, .6, .15])),
            "FurLength": int(rng.choice([1, 2, 3], p=[.6, .3, .1])),
            "Vaccinated": vacc, "Dewormed": deworm,
            "Sterilized": 1 if age >= 8 and rng.random() < 0.5 else 2,
            "Health": int(rng.choice([1, 2, 3], p=[.92, .07, .01])), "State": pick(rng, STATES),
            "Age": age, "Quantity": qty, "Fee": int(rng.choice([0, 0, 0, 50, 100, 150])),
            "VideoAmt": 0, "PhotoAmt": int(rng.integers(3, 9)),
            "appeal": round(float(np.clip(rng.normal(39, 9), 18, 70)), 1),
            "rescuer_listings": int(rng.choice([1, 1, 2, 4, 9, 20, 45])),
            "demo": {"listed_days_ago": listed, "impressions": int(rng.integers(0, 150)), "ledger": ledger},
        })
    for i, p in enumerate(pets):
        p["carer"] = "shelter" if p["rescuer_listings"] >= 20 else "individual"  # sets the prices used
        p["verified"] = i % 9 != 4  # most rescuers have passed the (simulated) identity check
    OUT.write_text(json.dumps({
        "source": "Invented for this demo by ml/build_demo_pets.py. No real listing, photo or rescuer is shown.",
        "pets": pets}, ensure_ascii=False))
    words = [len(p["Description"].split()) for p in pets]
    print(f"{n} invented pets; descriptions {min(words)}-{max(words)} words -> {OUT.name}")


if __name__ == "__main__":
    main()
