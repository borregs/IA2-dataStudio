# IA2-dataStudio (Data Studio Hub)

Centro interactivo de análisis de datos y telemetría armado con **Streamlit** para **After Design Studio®** y **Borregs®**, publicado en internet a través de **Cloudflare Tunnel** (`data-studio`) en `https://ia.afterestudio.com.mx`.

## Estructura del Proyecto

- **Archivo principal:** `app.py`
- **Páginas (`pages/`):**
  - `pages/home.py` — Índice y Mapa del Sitio (`url_path=""`, vista principal)
  - `pages/ubeRides.py` — Viajes Uber (`url_path="ubeRides"`)
  - `pages/cfpb.py` — Quejas CFPB (`url_path="cfpb-complaints"`)
  - `pages/FoodInspect.py` — Inspecciones Sanitarias (`url_path="food-inspections"`)
  - `pages/yellowTaxiNYC.py` — Taxis Amarillos NYC (`url_path="yellow-taxis_NYC"`)
- **Recursos gráficos (`assets/`):**
  - `logo.png`
  - `gh_white.png`
  - `favicon.ico`
  - `gh_blk_round.png`

## ¿Qué trae de nuevo `app.py`?

1. **Etiquetas Open Graph en español (`inject_spanish_og_tags`):**
   - Inyecta automáticamente al arrancar las etiquetas `<meta>` de Open Graph (`og:title`, `og:description`, `og:type`, `og:site_name`, `og:url`, `og:locale`), `description` y Twitter Card directo en el `static/index.html` de Streamlit (solo una vez gracias al marcador `<!-- AE_SPANISH_OG_TAGS -->`) para que WhatsApp, Discord, LinkedIn y X muestren la vista previa en español sin ocupar Workers de Cloudflare.
2. **Interruptor de idioma (`st.session_state["lang"]`):**
   - Arranca por defecto en español (`"es"`) mediante un `st.toggle` en la barra lateral para alternar entre español (`"es"`) e inglés (`"en"`).
3. **Emblema con enlace directo al repositorio:**
   - El logo del proyecto en la barra lateral redirige directo a `https://github.com/borregs/IA2-dataStudio`.
4. **Navegación y tarjetas intactas:**
   - Conserva exactamente las llaves de `st.session_state["nav_pages"]` (`uber`, `cfpb`, `food`, `taxi`) y las tarjetas de atribución para **Borregs®** y **After Design Studio®**.

## Cómo correrlo en local y con Cloudflare Tunnel

1. **Levantar Streamlit en el puerto `8501`:**
   ```powershell
   streamlit run app.py --server.port 8501
