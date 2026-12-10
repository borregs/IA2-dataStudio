import json
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
OUT_PATH = BASE_DIR.parent /"pkmn"/"prepared"/"pokedex_metaf.json" 


def clean_str(val) -> str:
    if pd.isna(val):
        return ""
    return " ".join(str(val).strip().split())


def build_meta_from_joined(df: pd.DataFrame, out_path: Path = OUT_PATH) -> dict:
    meta: dict[str, dict] = {}

    for _, row in df.iterrows():
        name = clean_str(row.get("name"))
        if not name:
            continue

        raw_num = row.get("national_number")
        try:
            dex_num: int | str = int(float(raw_num))
        except (TypeError, ValueError):
            dex_num = clean_str(raw_num)

        category = clean_str(row.get("genus")) or "Gen 1 Pokémon"
        notes = clean_str(row.get("text"))

        meta[name] = {
            "dex_number": dex_num,
            "category": category,
            "notes": notes,
        }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {len(meta)} entries to {out_path}")
    return meta

print("%s",OUT_PATH)
df=pd.read_json(BASE_DIR.parent /"pkmn"/"pokedex_repo"/"final.json")
print(df.head(7))
build_meta_from_joined(df)