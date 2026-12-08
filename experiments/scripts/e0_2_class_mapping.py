"""E0.2: mapping table from Fruits-360 classes (variety/variant) → Fruit-262 (species).

Rules (drafted, then reviewed manually):
  1. Merge every variety/variant of the same species (e.g. 'Apple Golden 1', 'Apple 10' → apple).
  2. Map by synonym when the species is certainly the same (Kaki→persimmon, Maracuja→passion fruit,
     Pitahaya→dragonfruit, Cactus fruit→prikly pear [Fruit-262 spelling], Physalis→cape gooseberry,
     Mangostan→mangosteen, Cocos→coconut, Granadilla→grenadilla, Limes→lime, Kumquats→kumquat, Dates→date,
     Pomelo Sweetie→pomelo, Mulberry→black mullberry [the F360 images are black mulberries; Fruit-262 spelling], Peanut shell→peanut, Pepper*→bell pepper, Blackberry→black berry).
  3. EXCLUDE classes that: have no corresponding species in Fruit-262; are ambiguous about the species; or differ clearly in
     appearance from the whole fruit (cut/peeled); see EXCLUDED with the reasons. 'Cherry Wax' images were inspected: they look like plums (cherry plum), not cherries → excluded.
Output: data/class-mapping.csv (every Fruits-360 class + decision) and experiments/outputs/e0/shared-classes.csv
The decision reasons below are written verbatim into the released data/class-mapping.csv (column rule_or_reason).
"""
from __future__ import annotations

import csv
import re
from collections import defaultdict
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parents[1]
ROOT = EXP_DIR.parent
OUT_DIR = EXP_DIR / "outputs" / "e0"

# Fruits-360 class-name prefix (case-insensitive, matched at the start of the string, longer prefixes first) → Fruit-262 species
CLASS_MAP = {
    "apple": "apple", "apricot": "apricot", "avocado": "avocado", "banana": "banana",
    "blackberry": "black berry", "blueberry": "blueberry",
    "cactus fruit": "prikly pear", "cantaloupe": "cantaloupe", "carambola": "carambola",
    "cherimoya": "cherimoya", "cherry": "cherry", "clementine": "clementine", "cocos": "coconut",
    "dates": "date", "eggplant": "eggplant", "fig": "fig", "gooseberry": "gooseberry",
    "granadilla": "grenadilla", "grape": "grape", "grapefruit": "grapefruit", "guava": "guava",
    "kaki": "persimmon", "kiwi": "kiwi", "kumquats": "kumquat", "lemon": "lemon", "limes": "lime",
    "lychee": "lychee", "mandarine": "mandarine", "mango": "mango", "mangostan": "mangosteen",
    "maracuja": "passion fruit", "mulberry": "black mullberry", "passion fruit": "passion fruit", "nectarine": "nectarine",
    "orange": "orange", "papaya": "papaya", "peanut shell": "peanut", "pear": "pear",
    "pepper": "bell pepper", "physalis": "cape gooseberry", "pineapple": "pineapple",
    "pitahaya": "dragonfruit", "pomegranate": "pomegranate", "pomelo": "pomelo", "quince": "quince",
    "rambutan": "rambutan", "raspberry": "raspberry", "redcurrant": "redcurrant", "salak": "salak",
    "strawberry": "strawberry", "tamarillo": "tamarillo", "tangelo": "tangelo", "tomato": "tomato",
    "watermelon": "watermelon", "zucchini": "zucchini",
}
# excluded prefixes with the reason (checked BEFORE CLASS_MAP, longer prefixes first)
EXCLUDED = {
    "cherry wax": "ambiguous: images inspected, they look like plums/round drupes, not clearly cherries",
    "orange peeled": "appearance differs from the whole fruit (peeled)",
    "strawberry wedge": "appearance differs from the whole fruit (cut)",
    "plum": "ambiguous: Fruit-262 has no generic 'plum' class (only yellow plum, damson, greengage…)",
    "melon piel de sapo": "ambiguous: Fruit-262 has muskmelon/galia melon/cantaloupe, unclear which one",
    "caju seed": "ambiguous: cashew nut vs the 'cashew' class (usually the cashew apple)",
    "corn": "ambiguous: whole/husked cob vs the 'corn kernel' class",
}
NO_MATCH = "no corresponding species in Fruit-262"


def decide(name: str) -> tuple[str, str, str]:
    t = re.sub(r"\s+\d+x?\s*\d*$", "", name.strip().lower())  # drop the variant number
    t = re.sub(r"\s+\d+$", "", t)
    for tt in sorted(EXCLUDED, key=len, reverse=True):
        if t.startswith(tt):
            return "", "exclude", EXCLUDED[tt]
    for tt in sorted(CLASS_MAP, key=len, reverse=True):
        if t == tt or t.startswith(tt + " "):
            species = CLASS_MAP[tt]
            if t != tt:
                rule = "merged variety/variant"
            else:
                rule = "direct" if tt == species else "synonym/spelling"
            return species, "keep", rule
    return "", "exclude", NO_MATCH


def main() -> None:
    cls360 = list(csv.DictReader(open(OUT_DIR / "f360_classes.csv", encoding="utf-8")))
    cls262 = {r["name"]: r for r in csv.DictReader(open(OUT_DIR / "f262_classes.csv", encoding="utf-8"))}
    rows, group = [], defaultdict(list)
    for r in cls360:
        species, dec, note = decide(r["class"])
        if dec == "keep" and species not in cls262:
            dec, note = "exclude", f"name '{species}' not found in Fruit-262 (check the spelling)"
            species = ""
        rows.append({"f360_class": r["class"], "n_train": r["n_train"], "n_test": r["n_test"],
                     "f262_class": species, "decision": dec, "rule_or_reason": note})
        if dec == "keep":
            group[species].append(r)
    (ROOT / "data").mkdir(exist_ok=True)
    with open(ROOT / "data" / "class-mapping.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(OUT_DIR / "shared-classes.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["species", "f262_id", "n_f360_classes", "n_train_f360", "n_test_f360", "n_f262"])
        for species, rs in sorted(group.items()):
            w.writerow([species, cls262[species]["id"], len(rs), sum(int(x["n_train"]) for x in rs),
                        sum(int(x["n_test"]) for x in rs), cls262[species]["n_images"]])
    keep = sum(d["decision"] == "keep" for d in rows)
    print(f"Fruits-360 classes kept: {keep}/{len(rows)}; number of shared species: {len(group)}")
    print("Fruits-360 images kept: train", sum(int(d['n_train']) for d in rows if d['decision'] == 'keep'),
          "test", sum(int(d['n_test']) for d in rows if d['decision'] == 'keep'))
    print("Fruit-262 images in shared classes:", sum(int(cls262[l]["n_images"]) for l in group))


if __name__ == "__main__":
    main()
