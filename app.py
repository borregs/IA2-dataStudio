import streamlit as st
from PIL import Image, ImageDraw
import base64
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BASE_DIR / "assets"

ASSET_FILES = {
    "logo_w": ("logo.png", "#0a0a0a"),
    "gh_w": ("gh_white.png", "#e2e8f0"),
    "logo_b": ("favicon.ico", "#0a0a0a"),
    "gh_b": ("gh_blk_round.png", "#e2e8f0"),
}


@st.cache_data(show_spinner=False)
def build_round_svg(filename: str, stroke: str, clip_id: str) -> str:
    b64 = base64.b64encode((ASSETS_DIR / filename).read_bytes()).decode()
    return f"""
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 120 120" width="120" height="120">
  <defs>
    <clipPath id="{clip_id}">
      <circle cx="60" cy="60" r="58"/>
    </clipPath>
  </defs>
  <image href="data:image/png;base64,{b64}" width="120" height="120"
         preserveAspectRatio="xMidYMid slice" clip-path="url(#{clip_id})"/>
  <circle cx="60" cy="60" r="58" fill="none" stroke="{stroke}" stroke-width="2"/>
</svg>
""".strip()


svgs = {
    key: build_round_svg(fname, stroke, f"clip_{key}")
    for key, (fname, stroke) in ASSET_FILES.items()
}

st.set_page_config(
    page_title="Data Studio Hub",
    page_icon=svgs["logo_b"],
    layout="centered",
)

st.logo(
    svgs["logo_w"],
    icon_image=svgs["logo_w"],
    size="large",
)

st.markdown(
    """
    <style>
    [data-testid="stSidebarHeader"] img,
    [data-testid="stLogo"] {
        height: 64px !important;
        width: 64px !important;
    }

    .ae-link-card {
        display: block;
        text-decoration: none;
        margin: 8px 0;
        bottom: 0;
    }

    .ae-outer-blue {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 8px;
        padding: 10px 12px;
        border-radius: 10px;
        background: linear-gradient(135deg, #1d4ed8 0%, #2563eb 100%);
        border: 1px solid #3b82f6;
        box-shadow: 0 2px 8px rgba(37, 99, 235, 0.25);
        transition: transform 0.15s ease, filter 0.15s ease;
        margin-top: 90%;
    }.ae-outer-cool{
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 8px;
        padding: 10px 10px;
        border-radius: 10px;
        background: linear-gradient(to right, #ed4264 0%, #ffedbc 51%, #ed4264 100%);
        border: 1px solid #ffedbc;
        transition: transform 0.15s ease, filter 0.15s ease;
        bottom: 0;
    }.ae-outer-blue:hover {
        transform: translateY(-1px);
        filter: brightness(1.08);
    }
    ae-outer-cool:hover {
        transform: translateY(-1px);
        filter: brightness(1.08);
    }
    .ae-inner-badge {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 4px 10px;
        border-radius: 999px;
        background: rgba(255, 255, 255, 0.18);
        color: #ffffff;
        font-size: 0.82rem;
        font-weight: 600;
        line-height: 1.2;
        white-space: nowrap;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def sidebar_badge_link(href: str, prefix: str, badge_text: str,color:str) -> None:
    st.sidebar.markdown(
        f"""


        <a class="ae-link-card" href="{href}" target="_blank" rel="noopener noreferrer">
          <div class="ae-outer-{color}">
            <div class="ae-inner-badge">{prefix}</div>
            <div class="ae-inner-badge">{badge_text}</div>
          </div>
        </a>
        """,
        unsafe_allow_html=True,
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

st.sidebar.space(size="large")

sidebar_badge_link("https://cv.borregs.qzz.io/", "Made by", "Borregs®","blue")
sidebar_badge_link("https://afterestudio.com.mx/", "Powered by", "After Design Studio®","cool")

st.sidebar.divider()

st.sidebar.caption("Data Studio • Local + Cloudflare Tunnel")
pg.run()