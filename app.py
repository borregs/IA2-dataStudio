import streamlit as st

st.set_page_config(
    page_title="Data Studio Hub",
    page_icon="assets/favicon.png",
    layout="wide",
)

st.logo(
    "assets/logo.png",
    icon_image="assets/favicon.png",
    size="large",
)

sitemap_page = st.Page("pages/home.py", title="Index & Sitemap", icon="🗺️", url_path="", default=True)
uber_page = st.Page("pages/ubeRides.py", title="Uber Trips", icon="🚘", url_path="ubeRides")
cfpb_page = st.Page("pages/cfpb.py", title="CFPB Complaints", icon="⚖️", url_path="cfpb-complaints")
food_page = st.Page("pages/FoodInspect.py", title="Food Inspections", icon="🍽️", url_path="food-inspections")
yelo_taxi = st.Page("pages/yellowTaxiNYC.py", title="NYC Yellow Taxi Trips", icon="🚖", url_path="yellow-taxis_NYC")

st.session_state["nav_pages"] = {
    "uber": uber_page,
    "cfpb": cfpb_page,
    "food": food_page,
    "taxi": yelo_taxi,
}

pg = st.navigation(
    {
        "Overview": [sitemap_page],
        "Dashboards": [uber_page, cfpb_page, food_page, yelo_taxi],
    }
)

st.sidebar.caption("Data Studio • Local + Cloudflare Tunnel")
pg.run()