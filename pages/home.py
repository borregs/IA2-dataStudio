import streamlit as st

import streamlit as st

st.markdown(
    """
    <style>
    * {
      font-size: clamp(0.82rem, 0.25vw + 0.78rem, 0.96rem);
    }div[data-testid="stAppViewBlockContainer"],
     div[data-testid="stVerticalBlockBorderWrapper"] {
        padding-inline: clamp(0.75rem, 2.5vw, 2.5rem);
        padding-block: clamp(0.5rem, 1.5vw, 1.5rem);
    }code{
        font-size: 0.475rem;
         white-space: wrap;
    }
    div.ae-card {
  padding: clamp(0.75rem, 1.5vw, 1.5rem);
  border-radius: clamp(8px, 1vw, 16px);
  gap: clamp(0.5rem, 1vw, 1rem);
}
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🗺️ Data Studio — Index & Sitemap")
st.caption("Select a dashboard below or use the sidebar navigation.")

st.markdown("### Sitemap")

nav = st.session_state.get("nav_pages", {})

cards = [
    (
        nav.get("uber", "pages/ubeRides.py"),
        "🚘 Uber Trips",
        "Trip distance & duration telemetry, Z-score outliers, missingness audit, and same-day record linkage.",
        "Open Uber Trips →",
    ),
    (
        nav.get("cfpb", "pages/cfpb.py"),
        "⚖️ CFPB Complaints",
        "Complaint routing lag with Winsorizer, Great Expectations checks, relief drivers, and Splink deduplication.",
        "Open CFPB Complaints →",
    ),
    (
        nav.get("food", "pages/FoodInspect.py"),
        "🍽️ Food Inspections",
        "Chicago inspection outcomes, failure map, violation outliers, and Splink establishment alias resolution.",
        "Open Food Inspections →",
    ),
    (
        nav.get("taxi", "pages/yellowTaxiNYC.py"),
        "🚖 NYC Yellow Taxi Trips",
        "NYC yellow taxi trip metrics, outliers, missingness audit, and record linkage.",
        "Open NYC Yellow Taxi Trips →",
    ),
    (
        nav.get("tumores", "pages/tumores.py"),
        "🧠 Modelo Tumores (.h5)",
        "Inventario de tensores y pesos EfficientNet en `tumores.h5`, parámetros por bloque, normas y distribuciones de activación/pesos.",
        "Abrir Modelo Tumores →",
    ),
]

cols = st.columns(2)
for idx in range(0, len(cards), 2):
    pair = cards[idx : idx + 2]
    if len(pair) == 2:
        cols = st.columns(2)
        for col, (page_target, title, desc, btn_label) in zip(cols, pair):
            with col:
                with st.container(border=True):
                    st.subheader(title)
                    st.write(desc)
                    st.page_link(page_target, label=btn_label, use_container_width=True)
    else:
        page_target, title, desc, btn_label = pair[0]
        with st.container(border=True):
            st.subheader(title)
            st.write(desc)
            st.page_link(page_target, label=btn_label, use_container_width=True)

st.divider()
st.markdown("**Leéme.md:**")
st.markdown("""
    # IA2 Datasets con python

Centro interactivo de análisis de datos y telemetría armado con **Streamlit**, publicado en internet a través de **Cloudflare Tunnel** (`data-studio`) en `https://ia.afterestudio.com.mx`.

## Estructura del Proyecto

- **Archivo principal:** `app.py`
- **Páginas (`pages/`):**
  - `pages/home.py` — Índice y Mapa de dashboards interactivos
  - `pages/ubeRides.py` — Viajes Uber (`url_path="ubeRides"`)
  - `pages/cfpb.py` — Quejas CFPB (`url_path="cfpb-complaints"`)
  - `pages/FoodInspect.py` — Inspecciones Sanitarias (`url_path="food-inspections"`)
  - `pages/yellowTaxiNYC.py` — Taxis Amarillos NYC (`url_path="yellow-taxis_NYC"`)



"""
)