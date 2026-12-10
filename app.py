import streamlit as st
from PIL import Image, ImageDraw
import base64
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BASE_DIR / "assets"
REPO_URL = "https://github.com/borregs/IA2-dataStudio"

ASSET_FILES = {
    "logo_w": ("logo.png", "#0a0a0a"),
    "gh_w": ("gh_white.png", "#e2e8f0"),
    "logo_b": ("favicon.ico", "#0a0a0a"),
    "gh_b": ("gh_blk_round.png", "#e2e8f0"),
}


@st.cache_resource(show_spinner=False)
def inject_spanish_og_tags() -> bool:
    """Hardcodes Spanish Open Graph & Twitter Card meta tags into Streamlit's static index.html."""
    index_path = Path(st.__file__).resolve().parent / "static" / "index.html"
    marker = "<!-- AE_SPANISH_OG_TAGS -->"
    og_block = f"""
    {marker}
    <meta name="description" content="Portafolio interactivo de análisis de datos, telemetría y tableros ejecutivos por After Design Studio® y Borregs®." />
    <meta property="og:type" content="website" />
    <meta property="og:site_name" content="After Design Studio®" />
    <meta property="og:title" content="Data Studio Hub — Tableros de Datos e Inteligencia" />
    <meta property="og:description" content="Explora tableros interactivos de movilidad, auditoría de datos e inteligencia analítica desarrollados por Borregs®." />
    <meta property="og:url" content="https://ia.afterestudio.com.mx/" />
    <meta property="og:locale" content="es_MX" />
    <meta name="twitter:card" content="summary_large_image" />
    <meta name="twitter:title" content="Data Studio Hub — Tableros de Datos e Inteligencia" />
    <meta name="twitter:description" content="Explora tableros interactivos de movilidad, auditoría de datos e inteligencia analítica desarrollados por Borregs®." />
    """
    try:
        html = index_path.read_text(encoding="utf-8")
        if marker not in html and "</head>" in html:
            index_path.write_text(html.replace("</head>", f"{og_block}\n  </head>", 1), encoding="utf-8")
        return True
    except Exception:
        return False


inject_spanish_og_tags()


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

if "lang" not in st.session_state:
    st.session_state["lang"] = "es"

is_es = st.session_state["lang"] == "es"

st.set_page_config(
    page_title="Data Studio Hub — Tableros de Datos" if is_es else "Data Studio Hub",
    page_icon=svgs["logo_b"],
    layout="centered",
)

st.logo(
    svgs["logo_w"],
    icon_image=svgs["logo_w"],
    size="large",
    link="https://github.com/borregs/IA2-dataStudio",
)

st.markdown(
    f"""
    <style>
    [data-testid="stSidebarHeader"] img,
    [data-testid="stLogo"] {{
        height: 64px !important;
        width: 64px !important;
    }}

    .ae-repo-logo-link {{
        display: inline-flex;
        align-items: center;
        gap: 10px;
        text-decoration: none;
        padding: 6px 10px;
        border-radius: 12px;
        border: 1px solid rgba(255, 255, 255, 0.12);
        background: rgba(255, 255, 255, 0.04);
        margin-bottom: 10px;
        transition: transform 0.15s ease, border-color 0.15s ease, background 0.15s ease;
    }}

    .ae-repo-logo-link:hover {{
        transform: translateY(-1px);
        border-color: rgba(96, 165, 250, 0.65);
        background: rgba(255, 255, 255, 0.08);
    }}

    .ae-repo-logo-svg {{
        width: 36px;
        height: 36px;
        flex-shrink: 0;
        display: flex;
        align-items: center;
        justify-content: center;
    }}

    .ae-repo-logo-svg svg {{
        width: 36px;
        height: 36px;
        display: block;
    }}

    .ae-repo-logo-meta {{
        display: flex;
        flex-direction: column;
        line-height: 1.15;
    }}

    .ae-repo-logo-title {{
        color: #f8fafc;
        font-size: 0.85rem;
        font-weight: 700;
    }}

    .ae-repo-logo-sub {{
        color: #94a3b8;
        font-size: 0.72rem;
    }}

    .ae-link-card {{
        display: block;
        text-decoration: none;
        margin: 8px 0;
    }}

    .ae-outer-blue {{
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
    }}

    .ae-outer-cool {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 8px;
        padding: 10px 10px;
        border-radius: 10px;
        background: linear-gradient(to right, #ed4264 0%, #ffedbc 51%, #ed4264 100%);
        border: 1px solid #ffedbc;
        transition: transform 0.15s ease, filter 0.15s ease;
    }}

    .ae-outer-blue:hover,
    .ae-outer-cool:hover {{
        transform: translateY(-1px);
        filter: brightness(1.08);
    }}

    .ae-inner-badge {{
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
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


def sidebar_badge_link(href: str, prefix: str, badge_text: str, color: str) -> None:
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


sitemap_page = st.Page(
    "pages/home.py",
    title="Índice y Mapa del Sitio" if is_es else "Index & Sitemap",
    icon="🗺️",
    url_path="",
    default=True,
)
uber_page = st.Page(
    "pages/ubeRides.py",
    title="Viajes Uber" if is_es else "Uber Trips",
    icon="🚘",
    url_path="ubeRides",
)
cfpb_page = st.Page(
    "pages/cfpb.py",
    title="Quejas CFPB" if is_es else "CFPB Complaints",
    icon="⚖️",
    url_path="cfpb-complaints",
)
food_page = st.Page(
    "pages/FoodInspect.py",
    title="Inspecciones Sanitarias" if is_es else "Food Inspections",
    icon="🍽️",
    url_path="food-inspections",
)
yelo_taxi = st.Page(
    "pages/yellowTaxiNYC.py",
    title="Taxis Amarillos NYC" if is_es else "NYC Yellow Taxi Trips",
    icon="🚖",
    url_path="yellow-taxis_NYC",
)
tumor_page = st.Page(
    "pages/tumores.py",
    title="Modelo Tumores (.h5)" if is_es else "Tumor Model (.h5)",
    icon="🧠",
    url_path="tumores",
)
pokedex_page = st.Page(
    "pages/pkmn_dash.py",
    title="Pokédex Gen 1 (Vision)" if is_es else "Gen 1 Pokédex Vision",
    icon="⚡",
    url_path="pokedex",
)

st.session_state["nav_pages"] = {
    "uber": uber_page,
    "cfpb": cfpb_page,
    "food": food_page,
    "taxi": yelo_taxi,
    "tumors": tumor_page,
    "pokedex": pokedex_page,
}

pg = st.navigation(
    {
        ("General" if is_es else "Overview"): [sitemap_page],
        ("Tableros" if is_es else "Dashboards"): [
            uber_page,
            cfpb_page,
            food_page,
            yelo_taxi,
            tumor_page,
            pokedex_page,
        ],
    }
)

# Clickable logo emblem redirecting to the GitHub repository
st.sidebar.markdown(
    f"""
    <a class="ae-repo-logo-link" href="{REPO_URL}" target="_blank" rel="noopener noreferrer" title="IA2-dataStudio on GitHub">
      <div class="ae-repo-logo-svg">{svgs["logo_w"]}</div>
      <div class="ae-repo-logo-meta">
        <span class="ae-repo-logo-title">IA2-dataStudio</span>
        <span class="ae-repo-logo-sub">{"Ver repositorio en GitHub" if is_es else "View repository on GitHub"}</span>
      </div>
    </a>
    """,
    unsafe_allow_html=True,
)

# Toggle control defaulting to Spanish ("es")
es_enabled = st.sidebar.toggle(
    "Idioma GUI: Español 🇲🇽 " if is_es else "UI Language: English 🇺🇸 ",
    value=is_es,
    key="lang_toggle",
)
target_lang = "es" if es_enabled else "en"
if target_lang != st.session_state["lang"]:
    st.session_state["lang"] = target_lang
    st.rerun()

sidebar_badge_link(
    "https://cv.borregs.qzz.io/",
    "Hecho por" if is_es else "Made by",
    "Miguel Bravo",
    "blue",
)
sidebar_badge_link(
    "mailto:a21490264@itmexicali.edu.mx",
    "a21490264@itmexicali.edu.mx" if is_es else "a21490264@itmexicali.edu.mx",
    "After Design Studio®",
    "cool",
)

st.sidebar.divider()

st.sidebar.caption(
    "Data Studio • Live + Túnel Cloudflare"
    if is_es
    else "Data Studio • Local + Cloudflare Tunnel"
)
pg.run()