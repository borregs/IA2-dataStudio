import csv
import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
NAMES_CSV = BASE_DIR.parent /"pkmn" / "pokedex_repo" / "pokemon_names.csv"
ENTRIES_CSV = BASE_DIR.parent /"pkmn" /  "pokedex_repo" / "pokedex_entries.csv"
LABELS_JSON = BASE_DIR.parent  / "pkmn" / "prepared" / "labels.json"
OUT_JSON = BASE_DIR.parent / "pkmn" / "prepared" / "pokedex_meta.json"

PREFERRED_GAMES = [
    "Red",
    "Blue",
    "Yellow",
    "FireRed",
    "LeafGreen",
    "Let's Go Pikachu",
    "Let's Go Eevee",
    "Scarlet",
    "Violet",
]


def clean_text(val: str | None) -> str:
    if not val:
        return ""
    s = " ".join(val.strip().split())
    # Fix common UTF-8-as-Latin-1 mojibake like POKÃ‰MON or Ã©
    if any(ch in s for ch in ("Ã", "Â", "\ufffd")):
        try:
            fixed = s.encode("latin-1").decode("utf-8")
            if fixed.count("\ufffd") <= s.count("\ufffd"):
                s = " ".join(fixed.split())
        except UnicodeError:
            pass
    return s


def pick_best_entry(candidates: list[dict]) -> str:
    if not candidates:
        return ""
    for game in PREFERRED_GAMES:
        for row in candidates:
            if clean_text(row.get("game")) == game:
                txt = clean_text(row.get("text"))
                if txt:
                    return txt
    for row in candidates:
        txt = clean_text(row.get("text"))
        if txt:
            return txt
    return ""


def main() -> None:
    allowed_names: set[str] | None = None
    if LABELS_JSON.exists():
        print("Labels file found at %s",LABELS_JSON)
        raw_labels = json.loads(LABELS_JSON.read_text(encoding="utf-8"))
        if isinstance(raw_labels, list):
            allowed_names = {str(x) for x in raw_labels}
        elif isinstance(raw_labels, dict):
            allowed_names = {str(k) for k in raw_labels.keys() if not str(k).isdigit()} | {
                str(v) for k, v in raw_labels.items() if str(k).isdigit()
            }

    # 1. Load names & categories (genus) by national_number
    species_by_num: dict[str, dict] = {}
    name_to_num: dict[str, str] = {}

    with NAMES_CSV.open("r", encoding="utf-8", errors="replace", newline="") as f:
        for row in csv.DictReader(f):
            lang = clean_text(row.get("language")).lower()
            if lang not in {"en", "es", "es-419"}:
                print("namescsverr reading lang: %s",lang)
                continue
            nat_num = clean_text(row.get("national_number"))
            name = clean_text(row.get("name"))
            genus = clean_text(row.get("genus"))
            if not nat_num or not name:
                print("err discarding entry #%d \nname: %s lang: %s",nat_num,name,lang)
                continue

            entry = species_by_num.setdefault(
                nat_num,
                {
                    "dex_number": int(nat_num) if nat_num.isdigit() else nat_num,
                    "name_en": None,
                    "name_es": None,
                    "category_en": None,
                    "category_es": None,
                },
            )

            if lang == "en":
                entry["name_en"] = entry["name_en"] or name
                if genus:
                    entry["category_en"] = entry["category_en"] or genus
                name_to_num[name.lower()] = nat_num
            elif lang in {"es", "es-419"}:
                # Prefer 'es' over 'es-419' if both exist, otherwise fill whichever is available
                if lang == "es" or not entry["name_es"]:
                    entry["name_es"] = name
                if genus and (lang == "es" or not entry["category_es"]):
                    entry["category_es"] = genus
                name_to_num[name.lower()] = nat_num

    # 2. Collect candidate entries per national_number for en and es/es-419
    entries_en: dict[str, list[dict]] = {}
    entries_es: dict[str, list[dict]] = {}

    with ENTRIES_CSV.open("r", encoding="utf-8", errors="replace", newline="") as f:
        for row in csv.DictReader(f):
            lang = clean_text(row.get("language")).lower()
            if lang not in {"en", "es", "es-419"}:
                print("entrieserr reading lang: %s",lang)
                continue
            nat_num = clean_text(row.get("national_number"))
            if not nat_num:
                sp_name = clean_text(row.get("species")).lower()
                nat_num = name_to_num.get(sp_name, "")
            if not nat_num:
                continue

            if lang == "en":
                entries_en.setdefault(nat_num, []).append(row)
            else:
                entries_es.setdefault(nat_num, []).append(row)

    # 3. Assemble keyed by English name (and Spanish name if needed)
    meta_out: dict[str, dict] = {}
    for nat_num, info in species_by_num.items():
        key_name = info["name_en"] or info["name_es"]
        if not key_name:
            continue
        if allowed_names and key_name not in allowed_names:
            continue

        notes_en = pick_best_entry(entries_en.get(nat_num, []))
        notes_es = pick_best_entry(entries_es.get(nat_num, []))
        category_en = info["category_en"] or "Pokémon"
        category_es = info["category_es"] or category_en

        meta_out[key_name] = {
            "dex_number": info["dex_number"],
            "name_en": info["name_en"] or key_name,
            "name_es": info["name_es"] or key_name,
            "category": category_en,
            "category_en": category_en,
            "category_es": category_es,
            "notes": notes_en or notes_es,
            "notes_en": notes_en,
            "notes_es": notes_es,
        }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(meta_out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {len(meta_out)} entries to {OUT_JSON}")


if __name__ == "__main__":
    main()