"""Write web/public/data/labels.json: breed, colour and state names for the listing form,
plus how common each breed is (so the form can list common breeds first)."""
import json

import pandas as pd

from features import RAW, ROOT, load_train

OUT = ROOT / "web" / "public" / "data" / "labels.json"


def main() -> None:
    df = load_train()
    breeds = pd.read_csv(RAW / "breed_labels.csv")
    counts = df["Breed1"].value_counts()
    breeds["n"] = breeds["BreedID"].map(counts).fillna(0).astype(int)
    out = {
        "breeds": {str(t): [{"id": int(r.BreedID), "name": r.BreedName, "n": int(r.n)}
                            for r in breeds[breeds.Type == t].sort_values("n", ascending=False).itertuples()]
                   for t in (1, 2)},
        "colors": [{"id": int(r.ColorID), "name": r.ColorName}
                   for r in pd.read_csv(RAW / "color_labels.csv").itertuples()],
        "states": [{"id": int(r.StateID), "name": r.StateName}
                   for r in pd.read_csv(RAW / "state_labels.csv").sort_values("StateName").itertuples()],
        "state_counts": {str(k): int(v) for k, v in df["State"].value_counts().items()},
        "mixed_breed_id": 307,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out))
    print(OUT, OUT.stat().st_size, "bytes;", {t: len(v) for t, v in out["breeds"].items()}, "breeds")


if __name__ == "__main__":
    main()
