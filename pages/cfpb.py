import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from pathlib import Path
from feature_engine.outliers import Winsorizer
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import recordlinkage
import missingno as msng
import great_expectations as gx
from splink import DuckDBAPI, Linker, SettingsCreator, block_on
import splink.comparison_library as cl

# --- Drop-in PyJanitor Helpers (works with any pandas version) ---
def clean_names(df: pd.DataFrame, remove_special: bool = True) -> pd.DataFrame:
    df = df.copy()
    cols = df.columns.astype(str).str.strip().str.lower()
    if remove_special:
        cols = cols.str.replace(r"[^a-z0-9_]", "_", regex=True)
    df.columns = cols.str.replace(r"_+", "_", regex=True).str.strip("_")
    return df

def remove_empty(df: pd.DataFrame) -> pd.DataFrame:
    return df.dropna(how="all", axis=0).dropna(how="all", axis=1)

def coalesce_cols(df: pd.DataFrame, target: str, fallback: str, new_col: str) -> pd.DataFrame:
    df = df.copy()
    df[new_col] = df[target].fillna(df[fallback]).fillna("Unspecified")
    return df


BASE_DIR = Path(__file__).resolve().parent.parent
CSV_PATH = str(BASE_DIR / "data" / "./complaints.csv")



# --- 1. Data Loading, PyJanitor Cleanup, Winsorizer & StandardScaler ---
@st.cache_data(show_spinner="Loading & preprocessing CFPB sample...")
def load_and_clean(path: str, sample_rows: int) -> tuple[pd.DataFrame, float]:
    # Read ZIP code as string to protect leading zeros (e.g., 00911)
    raw = pd.read_csv(path, nrows=sample_rows, dtype={"ZIP code": "string"}, low_memory=False)

    df = (
        raw.pipe(clean_names, remove_special=True)
        .pipe(remove_empty)
        .pipe(coalesce_cols, "sub_product", "product", "product_detail")
        .pipe(coalesce_cols, "sub_issue", "issue", "issue_detail")
    )

    # Parse dates safely
    df["date_received"] = pd.to_datetime(df["date_received"], errors="coerce")
    df["date_sent_to_company"] = pd.to_datetime(df["date_sent_to_company"], errors="coerce")
    df = df.dropna(subset=["date_received"]).copy()

    # Standardize ZIP codes (keep 5-char strings like '89131' or masked '902XX')
    df["zip_clean"] = df["zip_code"].astype("string").str.strip().str.zfill(5)

    # Feature engineering (NumPy + Datetime)
    df["solo_fecha"] = df["date_received"].dt.date
    df["routing_lag_days"] = (df["date_sent_to_company"] - df["date_received"]).dt.days
    df["routing_lag_days"] = np.where(df["routing_lag_days"] < 0, np.nan, df["routing_lag_days"])

    # Binary target for Question 1: Relief granted vs. Explanation only
    relief_labels = {"Closed with monetary relief", "Closed with non-monetary relief"}
    df["got_relief"] = df["company_response_to_consumer"].isin(relief_labels).astype(int)
    df["is_timely"] = df["timely_response"].astype(str).str.strip().str.lower().eq("yes")

    # Winsorizer (Feature-engine) on routing_lag_days
    # Gaussian (mean + 3σ) handles zero-inflated lags where >95% of complaints route same-day (0 days)
    df["routing_lag_winsor"] = df["routing_lag_days"].fillna(0.0)
    if df["routing_lag_winsor"].nunique() > 1:
        winsor = Winsorizer(
            capping_method="gaussian",
            tail="right",
            fold=3,
            variables=["routing_lag_winsor"],
            missing_values="ignore",
        )
        df["routing_lag_winsor"] = winsor.fit_transform(df[["routing_lag_winsor"]])["routing_lag_winsor"]
        cap_val = float(winsor.right_tail_caps_["routing_lag_winsor"])
    else:
        cap_val = float(df["routing_lag_winsor"].max())

    # StandardScaler (escaleno) on raw routing lag for Z-score outlier flagging
    escaleno = StandardScaler()
    lag_for_scale = df[["routing_lag_days"]].fillna(0.0)
    df["lag_zscore"] = escaleno.fit_transform(lag_for_scale)

    return df, cap_val


# --- 2. Great Expectations Validation Suite (GX 1.x Ephemeral Context) ---
@st.cache_data(show_spinner="Running Great Expectations quality suite...")
def run_gx_checks(df: pd.DataFrame) -> pd.DataFrame:
    context = gx.get_context(mode="ephemeral")
    ds = context.data_sources.add_pandas(name="cfpb_pandas")
    asset = ds.add_dataframe_asset(name="cfpb_asset")
    batch_def = asset.add_batch_definition_whole_dataframe("cfpb_batch")
    batch = batch_def.get_batch(batch_parameters={"dataframe": df})

    suite = gx.ExpectationSuite(name="cfpb_quality_suite")
    expectations = [
        gx.expectations.ExpectColumnValuesToBeUnique(column="complaint_id"),
        gx.expectations.ExpectColumnValuesToNotBeNull(column="company"),
        gx.expectations.ExpectColumnValuesToNotBeNull(column="product"),
        gx.expectations.ExpectColumnValuesToBeInSet(column="timely_response", value_set=["Yes", "No"]),
        gx.expectations.ExpectColumnValuesToBeBetween(column="routing_lag_days", min_value=0, mostly=0.99),
    ]
    for exp in expectations:
        suite.add_expectation(exp)

    res = batch.validate(suite)
    rows = []
    for r in res.results:
        cfg = r.expectation_config
        rows.append({
            "Rule": cfg.type,
            "Column": cfg.kwargs.get("column", "-"),
            "Passed": "✅ Pass" if r.success else "❌ Fail",
            "Unexpected %": round(r.result.get("unexpected_percent", 0.0) or 0.0, 2),
        })
    return pd.DataFrame(rows)


# --- 3. Scikit-Learn Pipeline (Question 1: Drivers of Relief Outcomes) ---
@st.cache_data(show_spinner="Fitting scikit-learn relief driver model...")
def fit_relief_drivers(df: pd.DataFrame) -> pd.DataFrame:
    cat_cols = ["product", "submitted_via", "tags"]
    num_cols = ["routing_lag_winsor"]
    model_df = df[cat_cols + num_cols + ["got_relief"]].copy()

    if model_df["got_relief"].nunique() < 2 or len(model_df) < 30:
        return pd.DataFrame()

    pre = ColumnTransformer([
        ("num", Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
        ]), num_cols),
        ("cat", Pipeline([
            ("imp", SimpleImputer(strategy="constant", fill_value="None")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", min_frequency=0.01)),
        ]), cat_cols),
    ])

    pipe = Pipeline([
        ("prep", pre),
        ("clf", LogisticRegression(max_iter=500, class_weight="balanced")),
    ])
    pipe.fit(model_df[cat_cols + num_cols], model_df["got_relief"])

    feat_names = pipe.named_steps["prep"].get_feature_names_out()
    coefs = pipe.named_steps["clf"].coef_[0]
    out = pd.DataFrame({"Feature": feat_names, "Log-Odds Impact": coefs})
    out["Feature"] = out["Feature"].str.replace(r"^(num|cat)__", "", regex=True)
    return out.reindex(out["Log-Odds Impact"].abs().sort_values(ascending=False).index).head(12)

# --- 4. Splink Probabilistic Deduplication on DuckDB ---
@st.cache_data(show_spinner="Running Splink (DuckDB) probabilistic linkage...")
def run_splink_dedupe(df: pd.DataFrame, prob_threshold: float) -> pd.DataFrame:
    dedupe_df = (
        df[["complaint_id", "company", "state", "zip_clean", "product", "issue", "solo_fecha"]]
        .assign(
            unique_id=lambda d: d["complaint_id"].astype(str),
            company=lambda d: d["company"].fillna("").astype(str),
            state=lambda d: d["state"].fillna("").astype(str),
            zip_clean=lambda d: d["zip_clean"].fillna("").astype(str),
            product=lambda d: d["product"].fillna("").astype(str),
            issue=lambda d: d["issue"].fillna("").astype(str),
            solo_fecha=lambda d: d["solo_fecha"].astype(str),
        )
        .drop(columns=["complaint_id"])
        .head(5000)
    )

    settings = SettingsCreator(
        link_type="dedupe_only",
        blocking_rules_to_generate_predictions=[
            block_on("solo_fecha", "state"),
            block_on("company", "zip_clean"),
        ],
        comparisons=[
            cl.JaroWinklerAtThresholds("company", [0.92, 0.80]),
            cl.ExactMatch("zip_clean"),
            cl.ExactMatch("product"),
            cl.JaroWinklerAtThresholds("issue", [0.90]),
        ],
    )

    db_api = DuckDBAPI()
    splink_input = db_api.register(dedupe_df, dataset_display_name="cfpb_complaints")
    linker = Linker(splink_input, settings)

    linker.training.estimate_u_using_random_sampling(max_pairs=2e5)
    try:
        linker.training.estimate_parameters_using_expectation_maximisation(
            block_on("solo_fecha", "state")
        )
    except Exception:
        pass  # Falls back cleanly to default m-probabilities on sparse slices

    predictions = linker.inference.predict(threshold_match_probability=prob_threshold)
    return predictions.as_pandas_dataframe(limit=200)


# --- Sidebar Controls ---
st.sidebar.header("Pipeline Controls")
sample_rows = st.sidebar.select_slider(
    "Sample Size (from 18.8M-row CSV)",
    options=[2000, 5000, 10000, 25000, 50000],
    value=5000,
)

df_base, winsor_cap = load_and_clean(CSV_PATH, sample_rows)

top_products = df_base["product"].value_counts().head(8).index.tolist()
selected_products = st.sidebar.multiselect(
    "Product",
    options=df_base["product"].dropna().unique().tolist(),
    default=top_products,
)
z_thresh = st.sidebar.slider("Routing Lag Z-Score Outlier Threshold", 0.5, 5.0, 2.0, 0.25)
splink_thresh = st.sidebar.slider("Splink Match Probability Threshold", 0.50, 0.99, 0.85, 0.05)

df_filtered = df_base[df_base["product"].isin(selected_products)].copy()
df_filtered["is_outlier"] = df_filtered["lag_zscore"] >= z_thresh

#WITH SIDEBAR 4

st.sidebar.caption("We value your feedback!")

star_mapping = ["one", "two", "three", "four", "five"]
sselected = st.sidebar.feedback("stars")
if sselected is not None:
    st.sidebar.markdown(f"You selected {star_mapping[sselected]} star(s).")

sentiment_mapping = [":material/thumb_down:", ":material/thumb_up:"]
selected = st.sidebar.feedback("thumbs")
if selected is not None:
    st.sidebar.markdown(f"You selected: {sentiment_mapping[selected]} \n")    

# --- RecordLinkage Blocking on ['solo_fecha', 'state'] (capped for UI speed) ---
rl_slice = df_filtered.head(3000).reset_index(drop=True)
indexador_fechas = recordlinkage.Index()
indexador_fechas.block(["solo_fecha", "state"])
candidatos_fechas = indexador_fechas.index(rl_slice)

cubero = recordlinkage.Compare()
cubero.exact("company", "company", label="same_company")
cubero.exact("zip_clean", "zip_clean", label="same_zip")
cubero.string("issue", "issue", method="jarowinkler", threshold=0.85, label="issue_sim")
features = cubero.compute(candidatos_fechas, rl_slice)
strong_matches = features[features.sum(axis=1) >= 2]


# --- Header & KPI Cards ---
st.title("⚖️ CFPB Complaints Cleanup, Quality & Record Linkage Explorer")
#st.markdown("""<img src='./assets/cfpb.png'></img>""", unsafe_allow_html=True)
st.write("---")
with st.container(horizontal=True, vertical_alignment="top", horizontal_alignment="center") :
    
    st.image("./assets/cfpb.png", width="content")
    

st.caption("Powered by PyJanitor • Winsorizer • StandardScaler • scikit-learn • Great Expectations • Missingno • RecordLinkage • Splink (DuckDB)")

k1, k2, k3, k4 = st.columns(4)
k1.metric("Clean Complaints", f"{len(df_filtered):,}", f"{len(df_base) - len(df_filtered):,} filtered out")
k2.metric(
    "Avg Routing Lag (Winsorized)",
    f"{df_filtered['routing_lag_winsor'].mean():.2f} d",
    f"3σ cap: {winsor_cap:.1f} d (raw max {df_filtered['routing_lag_days'].max():.0f} d)",
)
k3.metric("Relief Granted Rate", f"{df_filtered['got_relief'].mean() * 100:.1f}%", f"{df_filtered['is_outlier'].sum():,} lag outliers ≥ {z_thresh}σ")
k4.metric("Same-Day Linked Pairs", f"{len(strong_matches):,}", f"From {len(candidatos_fechas):,} date+state pairs")

st.divider()

# --- Tabs for Visual Exploration ---
tab1, tab2, tab3, tab4 = st.tabs([
    "📈 Trends & Relief Drivers",
    "🔍 Missingno & Great Expectations",
    "🔗 RecordLinkage Inspector",
    "🦆 Splink (DuckDB) Deduplication",
])

with tab1:
    col_left, col_right = st.columns([3, 2])

    with col_left:
        st.subheader("Daily Complaint Volume (Grouped by `solo_fecha`)")
        daily = (
            df_filtered.groupby("solo_fecha", as_index=False)
            .agg(complaints=("complaint_id", "count"), avg_lag=("routing_lag_winsor", "mean"))
            .set_index("solo_fecha")
        )
        st.area_chart(daily["complaints"], color="#38bdf8", height=300)

    with col_right:
        st.subheader("Top 10 Companies by Complaint Volume")
        company_counts = df_filtered["company"].value_counts().head(10).sort_values(ascending=True)
        st.bar_chart(company_counts, horizontal=True, color="#10b981", height=300)

    st.subheader("What Drives Relief Outcomes? (`scikit-learn` LogisticRegression Pipeline)")
    drivers = fit_relief_drivers(df_filtered)
    if not drivers.empty:
        st.bar_chart(drivers.set_index("Feature")["Log-Odds Impact"], horizontal=True, color="#f59e0b", height=340)
    else:
        st.info("Select more products or increase sample size so both Relief and Explanation outcomes appear.")

with tab2:
    st.subheader("Great Expectations Data Quality Scorecard")
    gx_report = run_gx_checks(df_filtered)
    st.dataframe(gx_report, use_container_width=True, hide_index=True)

    st.subheader("Missing Value Matrix (`missingno` before imputation)")
    audit_cols = [
        "date_received", "product", "sub_product", "issue", "sub_issue",
        "company_public_response", "company", "state", "zip_code", "tags", "date_sent_to_company",
    ]
    fig, ax = plt.subplots(figsize=(11, 3.8))
    fig.patch.set_facecolor("#0f172a")
    msng.matrix(df_filtered[audit_cols].head(1000), ax=ax, sparkline=False, color=(0.22, 0.74, 0.97))
    ax.tick_params(colors="#e2e8f0")
    st.pyplot(fig)

with tab3:
    st.subheader("Same-Day + Same-State Candidate Pairs (`indexador_fechas` + `cubero`)")
    st.write(
        f"Blocking on `['solo_fecha', 'state']` across the first {len(rl_slice):,} filtered rows produced "
        f"**{len(candidatos_fechas):,}** candidate pairs and **{len(strong_matches):,}** multi-attribute matches:"
    )
    if not strong_matches.empty:
        idx_1 = strong_matches.index.get_level_values(0)
        idx_2 = strong_matches.index.get_level_values(1)
        linked_view = pd.DataFrame({
            "Date": rl_slice.loc[idx_1, "solo_fecha"].values,
            "State": rl_slice.loc[idx_1, "state"].values,
            "Company A": rl_slice.loc[idx_1, "company"].values,
            "Company B": rl_slice.loc[idx_2, "company"].values,
            "ZIP A": rl_slice.loc[idx_1, "zip_clean"].values,
            "Issue A": rl_slice.loc[idx_1, "issue"].values,
            "Issue B": rl_slice.loc[idx_2, "issue"].values,
            "Match Score": strong_matches.sum(axis=1).values,
        })
        st.dataframe(linked_view.head(200), use_container_width=True, hide_index=True)
    else:
        st.info("No multi-attribute matches found in this slice. Try increasing the sample size.")

with tab4:
    st.subheader("Unsupervised Fellegi-Sunter Linkage (`splink` + DuckDB)")
    st.write(
        "Scores fuzzy `company` names + `zip_clean` + `product` + `issue` without labeled training data. "
        "Click below to run on the current filtered slice (or point DuckDB directly at the full 18.8M-row CSV offline)."
    )
    if st.button("Run Splink Deduplication", type="primary"):
        splink_df = run_splink_dedupe(df_filtered.head(5000), splink_thresh)
        if not splink_df.empty:
            cols_to_show = [
                "match_probability", "company_l", "company_r",
                "zip_clean_l", "zip_clean_r", "issue_l", "issue_r", "solo_fecha_l",
            ]
            st.dataframe(
                splink_df[[c for c in cols_to_show if c in splink_df.columns]].sort_values(
                    "match_probability", ascending=False
                ),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("No probable duplicate pairs exceeded the current threshold—try lowering the Splink slider.")
