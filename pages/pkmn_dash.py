import base64
import io
import json
from datetime import datetime
from pathlib import Path
import pandas as pd
import pillow_avif
from PIL import Image, ImageOps, UnidentifiedImageError
import streamlit as st
import sys

PAGES_DIR = Path(__file__).resolve().parent
if str(PAGES_DIR) not in sys.path:
    sys.path.insert(0, str(PAGES_DIR))

from inference_service import PokemonInferenceEngine

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR.parent / "artifacts" / "best_model.keras"
SPLITS_PATH = BASE_DIR.parent / "data" / "pkmn" / "prepared" / "splits.csv"
LABELS_PATH = BASE_DIR.parent / "data" / "pkmn" / "prepared" / "labels.json"
METRICS_PATH = BASE_DIR.parent / "artifacts" / "test_metrics.json"
HISTORY_PATH = BASE_DIR.parent / "artifacts" / "history.json"
POKEDEX_PATH = BASE_DIR.parent / "data" / "pkmn" / "prepared" / "pokedex_meta.json"
POKEDEX_ES_PATH = BASE_DIR.parent / "data" / "pkmn" / "prepared" / "pokedex_metaES.json"
EXAMPLES_DIR = BASE_DIR.parent / "data" / "pkmn" / "examples"

# Built-in fallback entries so the Pokédex card renders immediately before JSON files are populated
FALLBACK_POKEDEX_EN = {
    "Bulbasaur": {
        "dex_number": 1,
        "types": ["Grass", "Poison"],
        "category": "Seed Pokémon",
        "notes": "A strange seed was planted on its back at birth. The plant sprouts and grows with this Pokémon.",
    },
    "Charmander": {
        "dex_number": 4,
        "types": ["Fire"],
        "category": "Lizard Pokémon",
        "notes": "From the time it is born, a flame burns at the tip of its tail. Its life would end if the flame were to go out.",
    },
    "Squirtle": {
        "dex_number": 7,
        "types": ["Water"],
        "category": "Tiny Turtle Pokémon",
        "notes": "When it retracts its long neck into its shell, it squirts out water with vigorous force.",
    },
    "Pikachu": {
        "dex_number": 25,
        "types": ["Electric"],
        "category": "Mouse Pokémon",
        "notes": "Pikachu that can generate powerful electricity have cheek sacs that are extra soft and super stretchy.",
    },
    "Poliwag": {
        "dex_number": 60,
        "types": ["Water"],
        "category": "Tadpole Pokémon",
        "notes": "For Poliwag, swimming is easier than walking. The swirl pattern on its belly is actually part of its innards showing through.",
    },
    "Poliwhirl": {
        "dex_number": 61,
        "types": ["Water"],
        "category": "Tadpole Pokémon",
        "notes": "Its two legs are well developed. Even though it can live on the ground, it prefers living underwater.",
    },
    "Poliwrath": {
        "dex_number": 62,
        "types": ["Water", "Fighting"],
        "category": "Tadpole Pokémon",
        "notes": "Its body is solid muscle. When swimming through cold seas, Poliwrath uses its impressive arms to smash through drift ice.",
    },
    "Venusaur": {
        "dex_number": 3,
        "types": ["Grass", "Poison"],
        "category": "Seed Pokémon",
        "notes": "Its plant blooms when it is absorbing solar energy. It stays on the move to seek sunlight.",
    },
}

FALLBACK_POKEDEX_ES = {
    "Bulbasaur": {
        "dex_number": 1,
        "types": ["Planta", "Veneno"],
        "category": "Pokémon Semilla",
        "notes": "Una rara semilla fue plantada en su lomo al nacer. La planta brota y crece con este Pokémon.",
    },
    "Charmander": {
        "dex_number": 4,
        "types": ["Fuego"],
        "category": "Pokémon Lagarto",
        "notes": "Desde que nace, una llama arde en la punta de su cola. Su vida terminaría si la llama se apagara.",
    },
    "Squirtle": {
        "dex_number": 7,
        "types": ["Agua"],
        "category": "Pokémon Tortugita",
        "notes": "Cuando retrae su largo cuello dentro del caparazón, lanza agua con gran fuerza.",
    },
    "Pikachu": {
        "dex_number": 25,
        "types": ["Eléctrico"],
        "category": "Pokémon Ratón",
        "notes": "Los Pikachu que generan mucha electricidad tienen bolsas en las mejillas muy suaves y elásticas.",
    },
    "Poliwag": {
        "dex_number": 60,
        "types": ["Agua"],
        "category": "Pokémon Renacuajo",
        "notes": "Para Poliwag es más fácil nadar que caminar. El espiral de su vientre es parte de sus órganos visibles.",
    },
    "Poliwhirl": {
        "dex_number": 61,
        "types": ["Agua"],
        "category": "Pokémon Renacuajo",
        "notes": "Tiene dos patas bien desarrolladas. Aunque puede vivir en tierra, prefiere estar bajo el agua.",
    },
    "Poliwrath": {
        "dex_number": 62,
        "types": ["Agua", "Lucha"],
        "category": "Pokémon Renacuajo",
        "notes": "Su cuerpo es puro músculo. Al nadar por mares fríos, usa sus brazos para romper bloques de hielo.",
    },
    "Venusaur": {
        "dex_number": 3,
        "types": ["Planta", "Veneno"],
        "category": "Pokémon Semilla",
        "notes": "Su flor florece al absorber energía solar. Se mantiene en movimiento buscando la luz del sol.",
    },
}

st.set_page_config(
    page_title="Gen 1 Pokédex Classifier",
    page_icon="⚡",
    layout="wide",
)


def load_image_safely(raw_bytes: bytes, filename: str = "upload") -> tuple[Image.Image | None, str | None]:
    try:
        with Image.open(io.BytesIO(raw_bytes)) as im:
            im.load()
            return ImageOps.exif_transpose(im).convert("RGB").copy(), None
    except (UnidentifiedImageError, OSError, ValueError) as pil_err:
        return None, (
            f"Couldn't read **{filename}** ({pil_err}). "
            "It may be an unsupported format, HTML, or a corrupted file."
        )


def _image_to_data_uri(img: Image.Image, size: tuple[int, int] = (64, 64)) -> str:
    thumb = img.copy()
    thumb.thumbnail(size, Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    thumb.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _merge_fallback(base_fallback: dict, loaded: dict) -> dict:
    merged = dict(base_fallback)
    for label, entry in (loaded or {}).items():
        if isinstance(entry, dict):
            merged[label] = {**merged.get(label, {}), **entry}
    return merged


@st.cache_resource
def load_engine(
    model_file: str,
    labels_file: str,
    metrics_file: str,
    history_file: str,
    pokedex_file: str,
    pokedex_es_file: str,
) -> PokemonInferenceEngine:
    engine = PokemonInferenceEngine(
        model_path=model_file,
        labels_path=labels_file,
        metrics_path=metrics_file,
        history_path=history_file,
        pokedex_path=pokedex_file,
        pokedex_es_path=pokedex_es_file,
    )
    engine.pokedex_meta_en = _merge_fallback(FALLBACK_POKEDEX_EN, engine.pokedex_meta_en)
    engine.pokedex_meta_es = _merge_fallback(FALLBACK_POKEDEX_ES, engine.pokedex_meta_es)
    return engine


@st.cache_data(show_spinner=False)
def load_example_samples(splits_csv: str, examples_dir: str, count: int = 8) -> list[dict]:
    """Collect sample images from splits.csv (test/val) or an examples folder."""
    samples: list[dict] = []
    seen_paths: set[str] = set()

    ex_dir = Path(examples_dir)
    if ex_dir.exists() and ex_dir.is_dir():
        for p in sorted(ex_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".avif"}:
                resolved = str(p.resolve())
                if resolved not in seen_paths:
                    seen_paths.add(resolved)
                    samples.append({"name": p.name, "label": p.stem, "path": resolved})
            if len(samples) >= count:
                return samples

    splits_file = Path(splits_csv)
    if splits_file.exists():
        df = pd.read_csv(splits_file)
        if not df.empty and "path" in df.columns:
            preferred = df[df["split"] == "test"] if "split" in df.columns else df
            pool = preferred if len(preferred) >= count else df
            sampled = pool.sample(n=min(count, len(pool)), random_state=42)
            for _, row in sampled.iterrows():
                raw_path = Path(str(row["path"]))
                candidate = raw_path if raw_path.is_absolute() else (BASE_DIR.parent / raw_path)
                if not candidate.exists():
                    candidate = BASE_DIR / raw_path
                if candidate.exists():
                    resolved = str(candidate.resolve())
                    if resolved not in seen_paths:
                        seen_paths.add(resolved)
                        lbl = str(row["label"]) if "label" in row and pd.notna(row["label"]) else candidate.stem
                        samples.append({"name": candidate.name, "label": lbl, "path": resolved})
    return samples


def set_active_image(image: Image.Image, filename: str, source_type: str = "upload") -> None:
    st.session_state.active_image = image
    st.session_state.active_filename = filename
    st.session_state.active_source = source_type
    st.session_state.last_result = None


def init_session_state() -> None:
    if "inference_log" not in st.session_state:
        st.session_state.inference_log = []
    if "last_upload_signature" not in st.session_state:
        st.session_state.last_upload_signature = None

    hub_lang = str(st.session_state.get("lang", "es")).lower()
    default_dex_lang = "ES" if hub_lang.startswith("es") else "EN"

    if "dex_lang" not in st.session_state:
        st.session_state.dex_lang = default_dex_lang
    elif st.session_state.get("_last_hub_lang") != hub_lang:
        st.session_state.dex_lang = default_dex_lang

    st.session_state["_last_hub_lang"] = hub_lang


init_session_state()

# Sidebar telemetry & controls
with st.sidebar:
    st.header("Inference Controls")
    lang_choice = st.radio(
        "Pokédex Language",
        options=["EN", "ES"],
        horizontal=True,
        key="dex_lang",
    )
    lang_code = "es" if lang_choice == "ES" else "en"

    top_k = st.slider("Top-K Predictions", min_value=1, max_value=10, value=5)
    low_conf_threshold = st.slider(
        "Low-Confidence Warning Threshold",
        min_value=0.10,
        max_value=0.95,
        value=0.50,
        step=0.05,
    )

    st.divider()
    st.subheader("Session Telemetry")
    log_df = pd.DataFrame(st.session_state.inference_log)
    total_preds = len(log_df)
    avg_latency = round(log_df["latency_ms"].mean(), 2) if total_preds > 0 else 0.0
    m1, m2 = st.columns(2)
    m1.metric("Predictions", total_preds)
    m2.metric("Avg Latency", f"{avg_latency} ms")

    if st.button("Clear Session Log", use_container_width=True):
        st.session_state.inference_log = []
        st.rerun()

st.title("Gen 1 Pokédex Vision Dashboard")
st.caption("Local `EfficientNetB0` inference engine with top-k probabilities, telemetry, and model metrics.")

if not MODEL_PATH.exists():
    st.error(f"Missing trained model at `{MODEL_PATH}`. Run `train_pkmn.py` first.")
    st.stop()

engine = load_engine(
    str(MODEL_PATH),
    str(LABELS_PATH),
    str(METRICS_PATH),
    str(HISTORY_PATH),
    str(POKEDEX_PATH),
    str(POKEDEX_ES_PATH),
)
engine.pokedex_meta = engine.get_pokedex_meta(lang_code)

examples = load_example_samples(str(SPLITS_PATH), str(EXAMPLES_DIR), count=8)

tab_classify, tab_metrics, tab_log = st.tabs(["Classifier & Telemetry", "Model Metrics", "Session Log"])

with tab_classify:
    col_input, col_output = st.columns([1, 1.35], gap="large")

    with col_input:
        uploaded_file = st.file_uploader(
            "Upload a Pokémon image",
            type=["png", "jpg", "jpeg", "webp", "avif"],
        )

        upload_error: str | None = None
        if uploaded_file is not None:
            raw_bytes = uploaded_file.getvalue()
            sig = (uploaded_file.name, len(raw_bytes), hash(raw_bytes[:256]))
            if sig != st.session_state.last_upload_signature:
                st.session_state.last_upload_signature = sig
                parsed_img, load_err = load_image_safely(raw_bytes, uploaded_file.name)
                if load_err or parsed_img is None:
                    upload_error = load_err or f"Couldn't read **{uploaded_file.name}**."
                else:
                    set_active_image(parsed_img, uploaded_file.name, source_type="upload")

        # Single-row horizontally scrollable thumbnail strip + inline button strip
        st.caption("Upload an image or select an example (scroll horizontally if needed):")
        if examples:
            loaded_examples: list[tuple[dict, Image.Image]] = []
            for sample in examples:
                thumb, _ = load_image_safely(Path(sample["path"]).read_bytes(), sample["name"])
                if thumb is not None:
                    loaded_examples.append((sample, thumb))

            if loaded_examples:
                thumb_cards_html = "".join(
                    f'<div style="flex: 0 0 auto; width: 64px; text-align: center;">'
                    f'<img src="{_image_to_data_uri(thumb, (64, 64))}" '
                    f'style="width: 64px; height: 64px; object-fit: cover; border-radius: 6px; border: 1px solid rgba(128,128,128,0.35);" />'
                    f'</div>'
                    for _, thumb in loaded_examples
                )
                st.html(
                    f'<div style="display: flex; flex-direction: row; flex-wrap: nowrap; '
                    f'overflow-x: auto; gap: 8px; padding-bottom: 6px; align-items: center;">'
                    f'{thumb_cards_html}'
                    f'</div>'
                )

                btn_cols = st.columns(len(loaded_examples))
                for idx, (sample, thumb) in enumerate(loaded_examples):
                    with btn_cols[idx]:
                        if st.button(
                            sample["label"],
                            key=f"example_btn_{idx}",
                            use_container_width=True,
                        ):
                            st.session_state.last_upload_signature = None
                            set_active_image(thumb, sample["name"], source_type="example")
                            upload_error = None
        else:
            st.caption("No example images found in `splits.csv` or `data/pkmn/examples/`.")

        if upload_error:
            st.error(upload_error)

        active_image: Image.Image | None = st.session_state.get("active_image")
        active_filename: str = st.session_state.get("active_filename", "image")

        if active_image is not None:
            st.divider()
            st.image(active_image, caption=f"Selected: {active_filename}", use_container_width=True)

            run_btn = st.button("Run Inference", type="primary", use_container_width=True)
            if run_btn:
                result = engine.predict(
                    image=active_image,
                    top_k=top_k,
                    low_conf_threshold=low_conf_threshold,
                    lang=lang_code,
                )
                st.session_state.last_result = result
                st.session_state.last_filename = active_filename
                st.session_state.inference_log.insert(
                    0,
                    {
                        "timestamp": datetime.now().strftime("%H:%M:%S"),
                        "file": active_filename,
                        "top1": result["top1_label"],
                        "confidence": round(result["top1_confidence"], 4),
                        "latency_ms": result["latency_ms"],
                        "low_conf": result["is_low_confidence"],
                    },
                )
                st.rerun()

    with col_output:
        last_result = st.session_state.get("last_result")
        if not last_result:
            st.info("Upload an image or click an example, then click **Run Inference** to inspect predictions.")
        else:
            k1, k2, k3 = st.columns(3)
            k1.metric("Top-1 Prediction", last_result["top1_label"])
            k2.metric("Confidence", f"{last_result['top1_confidence'] * 100:.1f}%")
            k3.metric("Inference Time", f"{last_result['latency_ms']} ms")

            if last_result["is_low_confidence"]:
                st.warning(
                    f"Confidence is below {low_conf_threshold * 100:.0f}% — treat this prediction with caution."
                )

            top1_candidate = last_result["top_k"][0]
            top1_label = top1_candidate["label"]
            active_meta_dict = engine.get_pokedex_meta(lang_code)
            top1_meta = active_meta_dict.get(top1_label, {})
            meta_file_hint = "pokedex_metaES.json" if lang_code == "es" else "pokedex_meta.json"

            with st.container(border=True):
                raw_dex = top1_meta.get("dex_number")
                dex_str = (
                    f"#{int(raw_dex):03d}"
                    if isinstance(raw_dex, (int, float))
                    else (str(raw_dex) if raw_dex else "—")
                )
                types_list = top1_meta.get("types") or []
                types_str = " / ".join(types_list) if types_list else "—"
                category_str = top1_meta.get("category") or (
                    "Pokémon de Gen 1" if lang_code == "es" else "Gen 1 Pokémon"
                )
                notes_str = (
                    top1_meta.get("notes")
                    or f"Add entries in `{meta_file_hint}` to enrich Pokédex details."
                )
                type_label = "Tipo" if lang_code == "es" else "Type"
                class_label = "Clasificación" if lang_code == "es" else "Classification"

                st.markdown(f"### {top1_label} `{dex_str}`")
                st.markdown(f"**{type_label}:** {types_str} · **{class_label}:** {category_str}")
                st.write(notes_str)

            st.subheader(f"Top-{top_k} Probabilities")
            probs_df = pd.DataFrame(
                [
                    {
                        "Rank": item["rank"],
                        "Pokémon": item["label"],
                        "Confidence": item["confidence"],
                    }
                    for item in last_result["top_k"]
                ]
            )
            st.dataframe(
                probs_df,
                hide_index=True,
                use_container_width=True,
                column_config={
                    "Rank": st.column_config.NumberColumn("Rank", width="small"),
                    "Pokémon": st.column_config.TextColumn("Pokémon"),
                    "Confidence": st.column_config.ProgressColumn(
                        "Confidence",
                        min_value=0.0,
                        max_value=1.0,
                        format="percent",
                    ),
                },
            )

with tab_metrics:
    metrics = engine.test_metrics
    history = engine.history

    if not metrics:
        st.info("No `test_metrics.json` found in `artifacts/`.")
    else:
        m1, m2, m3 = st.columns(3)
        m1.metric("Test Top-1 Acc", f"{metrics.get('test_top1_acc', 0.0) * 100:.2f}%")
        m2.metric("Test Top-3 Acc", f"{metrics.get('test_top3_acc', 0.0) * 100:.2f}%")
        m3.metric("Test Loss", f"{metrics.get('test_loss', 0.0):.4f}")

        if history:
            st.subheader("Training vs. Validation Curves")
            acc_cols = {
                k: v
                for k, v in history.items()
                if k in ("acc", "val_acc", "top3_acc", "val_top3_acc")
            }
            loss_cols = {k: v for k, v in history.items() if k in ("loss", "val_loss")}
            c1, c2 = st.columns(2)
            if acc_cols:
                c1.caption("Accuracy")
                c1.line_chart(pd.DataFrame(acc_cols))
            if loss_cols:
                c2.caption("Loss")
                c2.line_chart(pd.DataFrame(loss_cols))

        confusions = metrics.get("top_confusions") or []
        if confusions:
            st.subheader("Top Confused Pairs (Test Set)")
            st.dataframe(pd.DataFrame(confusions), hide_index=True, use_container_width=True)

with tab_log:
    if not st.session_state.inference_log:
        st.info("No predictions run yet in this session.")
    else:
        log_display_df = pd.DataFrame(st.session_state.inference_log)
        st.dataframe(
            log_display_df,
            hide_index=True,
            use_container_width=True,
            column_config={
                "confidence": st.column_config.NumberColumn("Confidence", format="%.4f"),
                "latency_ms": st.column_config.NumberColumn("Latency (ms)", format="%.2f"),
            },
        )
        st.download_button(
            label="Export Session Log (JSON)",
            data=json.dumps(st.session_state.inference_log, indent=2),
            file_name="pkmn_session_log.json",
            mime="application/json",
        )