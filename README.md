# IA2-dataStudio (Data Studio Hub)

Interactive analytics and telemetry dashboard hub built with **Streamlit** for **After Design Studio®** and **Borregs®**, exposed publicly via **Cloudflare Tunnel** (`data-studio`) at `https://ia.afterestudio.com.mx` (with optional routing on `afterestudio.com.mx`).

## Overview

- **Entrypoint:** `app.py`
- **Pages (`pages/`):**
  - `pages/home.py` — Index & Sitemap (`url_path=""`, default)
  - `pages/ubeRides.py` — Uber Trips (`url_path="ubeRides"`)
  - `pages/cfpb.py` — CFPB Complaints (`url_path="cfpb-complaints"`)
  - `pages/FoodInspect.py` — Food Inspections (`url_path="food-inspections"`)
  - `pages/yellowTaxiNYC.py` — NYC Yellow Taxi Trips (`url_path="yellow-taxis_NYC"`)
- **Assets (`assets/`):**
  - `logo.png`
  - `gh_white.png`
  - `favicon.ico`
  - `gh_blk_round.png`

## Key Features in `app.py`

1. **Spanish Social Link Preview Meta Tags (`inject_spanish_og_tags`):**
   - Injects Open Graph (`og:title`, `og:description`, `og:type`, `og:site_name`, `og:url`, `og:locale`), `description`, and Twitter Card tags directly into Streamlit's `static/index.html` once at startup (idempotent via `<!-- AE_SPANISH_OG_TAGS -->`).
2. **Language Toggle (`st.session_state["lang"]`):**
   - Defaults to Spanish (`"es"`) via a sidebar `st.toggle` and switches between Spanish (`"es"`) and English (`"en"`).
3. **Clickable Repository Logo Emblem:**
   - Links directly to `https://github.com/borregs/IA2-dataStudio`.
4. **Navigation & Badges:**
   - Preserves `st.session_state["nav_pages"]` keys (`uber`, `cfpb`, `food`, `taxi`) and sidebar attribution cards for **Borregs®** and **After Design Studio®**.

## Local Run & Cloudflare Tunnel Setup

1. **Install dependencies and run Streamlit (port `8501`):**
   ```powershell
   streamlit run app.py --server.port 8501
