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
]

cols = st.columns(2)
for idx, (page_target, title, desc, btn_label) in enumerate(cards):
    with cols[idx % 2]:
        with st.container(border=True):
            st.subheader(title)
            st.write(desc)
            st.page_link(page_target, label=btn_label, use_container_width=True)

st.divider()
st.markdown("**Direct Routes (appended to your tunnel URL):**")
st.code(
    "/                 -> Index & Sitemap\n"
    "/ubeRides         -> Uber Trips Dashboard\n"
    "/cfpb-complaints  -> CFPB Complaints Dashboard\n"
    "/food-inspections -> Food Inspections Dashboard\n"
    "/yellow-taxis_NYC -> NYC Yellow Taxi Trips Dashboard",
    language="text",
)