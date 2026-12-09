from pathlib import Path
import h5py
import numpy as np
import pandas as pd
import streamlit as st

H5_PATH = Path(__file__).resolve().parent.parent / "data" / "tumores.h5"


@st.cache_data(show_spinner=False)
def load_weights_summary(h5_path: Path) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    rows: list[dict] = []
    arrays: dict[str, np.ndarray] = {}

    with h5py.File(h5_path, "r") as f:
        def visitor(name: str, obj: h5py.HLObject) -> None:
            if not isinstance(obj, h5py.Dataset):
                return
            arr = obj[()]
            arrays[name] = arr
            parts = name.split("/")
            block = parts[1].split("_")[0] if len(parts) > 1 else "root"
            layer = parts[1] if len(parts) > 1 else name
            param_type = parts[-1]
            param_count = int(arr.size)

            rows.append(
                {
                    "dataset_path": name,
                    "block": block,
                    "layer": layer,
                    "param_type": param_type,
                    "shape": str(tuple(int(d) for d in arr.shape)),
                    "ndim": int(arr.ndim),
                    "dtype": str(arr.dtype),
                    "params": param_count,
                    "mean": float(np.mean(arr)),
                    "std": float(np.std(arr)),
                    "min": float(np.min(arr)),
                    "max": float(np.max(arr)),
                    "l2_norm": float(np.linalg.norm(arr)),
                }
            )

        f.visititems(visitor)

    df = pd.DataFrame(rows)
    return df, arrays


def main() -> None:
    is_es = st.session_state.get("lang", "es") == "es"

    st.title("🧠 Pesos del Modelo de Tumores (.h5)" if is_es else "🧠 Tumor Model Weights (.h5)")
    st.caption(
        "Inspección estructural y estadística de tensores en `data/tumores.h5` (arquitectura tipo EfficientNet)."
        if is_es
        else "Structural and statistical inspection of tensors inside `data/tumores.h5` (EfficientNet-style backbone)."
    )

    if not H5_PATH.exists():
        st.error(
            f"No se encontró el archivo en `{H5_PATH}`."
            if is_es
            else f"File not found at `{H5_PATH}`."
        )
        return

    df, arrays = load_weights_summary(H5_PATH)
    if df.empty:
        st.warning("No se encontraron datasets dentro del archivo `.h5`." if is_es else "No datasets found inside the `.h5` file.")
        return

    total_params = int(df["params"].sum())
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Tensores" if is_es else "Tensors", f"{len(df):,}")
    c2.metric("Parámetros" if is_es else "Parameters", f"{total_params:,}")
    c3.metric("Bloques" if is_es else "Blocks", str(df["block"].nunique()))
    c4.metric("Media Global" if is_es else "Global Mean", f"{df['mean'].mean():.5f}")

    st.divider()

    blocks = sorted(df["block"].unique().tolist())
    param_types = sorted(df["param_type"].unique().tolist())

    f1, f2 = st.columns(2)
    selected_blocks = f1.multiselect(
        "Filtrar por bloque" if is_es else "Filter by block",
        options=blocks,
        default=blocks,
    )
    selected_types = f2.multiselect(
        "Tipo de parámetro" if is_es else "Parameter type",
        options=param_types,
        default=param_types,
    )

    filtered = df[df["block"].isin(selected_blocks) & df["param_type"].isin(selected_types)].copy()

    st.subheader("Parámetros por bloque" if is_es else "Parameters by Block")
    by_block = filtered.groupby("block", as_index=True)["params"].sum()
    st.bar_chart(by_block)

    st.subheader("Tabla de tensores" if is_es else "Tensor Inventory")
    st.dataframe(filtered, use_container_width=True, hide_index=True)

    if not filtered.empty:
        st.subheader("Distribución de valores en un tensor" if is_es else "Tensor Value Distribution")
        chosen_path = st.selectbox(
            "Selecciona un dataset" if is_es else "Select a dataset",
            options=filtered["dataset_path"].tolist(),
        )
        sample_arr = arrays[chosen_path].ravel()
        hist_counts, bin_edges = np.histogram(sample_arr, bins=40)
        hist_df = pd.DataFrame(
            {"count": hist_counts},
            index=[f"{bin_edges[i]:.3f}" for i in range(len(hist_counts))],
        )
        st.bar_chart(hist_df)


main()