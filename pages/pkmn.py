#run an integrity check on dataset
import hashlib
import json
from pathlib import Path
from PIL import Image, ImageOps
import pandas as pd
from sklearn.model_selection import train_test_split

RAW_DIR = Path("../pkmn/PokemonData/")
OUT_DIR = Path("../pkmn/prepared")
OUT_DIR.mkdir(parents=True, exist_ok=True)          

VALID_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
SEED = 42


def file_md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


records = []
issues = []

class_dirs = sorted([p for p in RAW_DIR.iterdir() if p.is_dir()])
label_names = [p.name for p in class_dirs]
label_to_idx = {name: idx for idx, name in enumerate(label_names)}

for class_dir in class_dirs:
    class_name = class_dir.name
    for img_path in sorted(class_dir.rglob("*")):
        if not img_path.is_file():
            continue
        if img_path.suffix.lower() not in VALID_EXTS:
            issues.append({"path": str(img_path), "class": class_name, "reason": "unsupported_ext"})
            continue
        if img_path.stat().st_size == 0:
            issues.append({"path": str(img_path), "class": class_name, "reason": "zero_bytes"})
            continue

        try:
            with Image.open(img_path) as im:
                im.verify()
            with Image.open(img_path) as im:
                im = ImageOps.exif_transpose(im)
                w, h = im.size
                mode = im.mode
                if w < 32 or h < 32:
                    issues.append({"path": str(img_path), "class": class_name, "reason": f"too_small_{w}x{h}"})
                    continue
                # Force load pixel data to catch truncated files
                _ = im.convert("RGB").tobytes()

            records.append({
                "path": str(img_path.resolve()),
                "label": class_name,
                "label_idx": label_to_idx[class_name],
                "width": w,
                "height": h,
                "mode": mode,
                "md5": file_md5(img_path),
            })
        except Exception as exc:
            issues.append({"path": str(img_path), "class": class_name, "reason": f"corrupt: {exc}"})

df = pd.DataFrame(records)
issues_df = pd.DataFrame(issues)

# Drop exact duplicate files (keep first occurrence)
dup_mask = df.duplicated(subset=["md5"], keep="first")
dups_df = df[dup_mask].copy()
df = df[~dup_mask].reset_index(drop=True)

# Stratified 70% train / 15% val / 15% test split
train_df, temp_df = train_test_split(
    df, test_size=0.30, random_state=SEED, stratify=df["label_idx"]
)
val_df, test_df = train_test_split(
    temp_df, test_size=0.50, random_state=SEED, stratify=temp_df["label_idx"]
)

train_df = train_df.assign(split="train")
val_df = val_df.assign(split="val")
test_df = test_df.assign(split="test")

manifest_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
manifest_df.to_csv(OUT_DIR / "splits.csv", index=False)

issues_df.to_csv(OUT_DIR / "quarantined_issues.csv", index=False)
dups_df.to_csv(OUT_DIR / "exact_duplicates.csv", index=False)

with (OUT_DIR / "labels.json").open("w", encoding="utf-8") as f:
    json.dump({"idx_to_label": {i: name for i, name in enumerate(label_names)},
               "label_to_idx": label_to_idx}, f, indent=2)

print(f"Valid unique images: {len(manifest_df)}")
print(f"Quarantined issues:  {len(issues_df)}")
print(f"Exact duplicates:    {len(dups_df)}")
print(manifest_df["split"].value_counts())
print("\n--- Sanity Checks ---")
print("Color modes (before RGB conversion at training time):")
print(manifest_df["mode"].value_counts())

val_counts = manifest_df[manifest_df["split"] == "val"]["label"].value_counts()
test_counts = manifest_df[manifest_df["split"] == "test"]["label"].value_counts()

print(f"\nVal per-class counts -> min: {val_counts.min()}, median: {val_counts.median()}, max: {val_counts.max()}")
print("Lowest 10 val counts:")
print(val_counts.nsmallest(10))

print(f"\nTest per-class counts -> min: {test_counts.min()}, median: {test_counts.median()}, max: {test_counts.max()}")
print("Lowest 10 test counts:")
print(test_counts.nsmallest(10))