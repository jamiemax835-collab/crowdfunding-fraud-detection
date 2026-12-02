import json
import os
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import StandardScaler
from sqlalchemy import create_engine, text

# ---------------------------------------------------------
# PAGE SETUP
# ---------------------------------------------------------
st.set_page_config(
    page_title="Crowdfunding Fraud Detection",
    page_icon="🛡️",
    layout="wide"
)

st.title("🛡️ Crowdfunding Donation Fraud Detection")
st.caption("Anomaly detection dashboard for reviewing crowdfunding donations.")
st.warning(
    "Academic prototype only. A flagged donation is unusual, not proven fraud. "
    "Always investigate before taking action."
)

# ---------------------------------------------------------
# CONFIGURATION
# Set these in Streamlit: App -> Settings -> Secrets
#
# ADMIN_USERNAME = "your-admin-name"
# ADMIN_PASSWORD = "a-long-unique-password"
# DATABASE_URL = "postgresql+psycopg2://USER:PASSWORD@HOST/DB?sslmode=require"
#
# If DATABASE_URL is omitted, a local SQLite database is used.
# SQLite on Streamlit Community Cloud may not survive app restarts/redeploys.
# Use PostgreSQL for persistent cloud history.
# ---------------------------------------------------------
def get_setting(name, default=""):
    try:
        return st.secrets.get(name, os.environ.get(name, default))
    except Exception:
        return os.environ.get(name, default)


ADMIN_USERNAME = get_setting("ADMIN_USERNAME", "")
ADMIN_PASSWORD = get_setting("ADMIN_PASSWORD", "")
DATABASE_URL = get_setting("DATABASE_URL", "sqlite:///crowdfunding_history.db")

@st.cache_resource
def get_engine():
    return create_engine(DATABASE_URL, pool_pre_ping=True)

def initialise_database():
    engine = get_engine()
    id_definition = "BIGSERIAL PRIMARY KEY" if DATABASE_URL.startswith("postgresql") else "INTEGER PRIMARY KEY AUTOINCREMENT"
    with engine.begin() as connection:
        connection.execute(text(f"""
            CREATE TABLE IF NOT EXISTS analysis_history (
                id {id_definition},
                created_at VARCHAR(40) NOT NULL,
                filename VARCHAR(255),
                algorithm VARCHAR(80),
                total_records INTEGER,
                flagged_records INTEGER,
                results_json TEXT
            )
        """))
    return engine

try:
    engine = initialise_database()
    database_ready = True
    database_error = ""
except Exception as exc:
    engine = None
    database_ready = False
    database_error = str(exc)

# ---------------------------------------------------------
# ADMIN LOGIN
# ---------------------------------------------------------
def admin_login():
    st.sidebar.subheader("🔐 Administrator")
    if "admin_logged_in" not in st.session_state:
        st.session_state.admin_logged_in = False

    if st.session_state.admin_logged_in:
        st.sidebar.success("Administrator logged in")
        if st.sidebar.button("Log out"):
            st.session_state.admin_logged_in = False
            st.rerun()
        return True

    if not ADMIN_USERNAME or not ADMIN_PASSWORD:
        st.sidebar.info(
            "Admin login is not configured. Add ADMIN_USERNAME and "
            "ADMIN_PASSWORD in Streamlit Secrets."
        )
        return False

    with st.sidebar.form("admin_login_form"):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Log in")

    if submitted:
        if username == ADMIN_USERNAME and password == ADMIN_PASSWORD:
            st.session_state.admin_logged_in = True
            st.rerun()
        else:
            st.sidebar.error("Incorrect username or password.")
    return st.session_state.admin_logged_in

is_admin = admin_login()

# ---------------------------------------------------------
# SAMPLE DATA
# ---------------------------------------------------------
def make_demo_data():
    rng = np.random.default_rng(42)
    n = 250
    data = pd.DataFrame({
        "donation_id": [f"DON-{i+1:04d}" for i in range(n)],
        "amount": np.round(rng.lognormal(7.0, 0.65, n), 2),
        "donor_age_days": rng.integers(1, 1500, n),
        "donations_last_hour": rng.poisson(1.5, n),
        "minutes_since_previous": np.round(rng.exponential(120, n) + 1, 1),
        "campaign_donation_ratio": np.round(rng.lognormal(-0.1, 0.5, n), 2)
    })
    unusual = rng.choice(n, 12, replace=False)
    data.loc[unusual, "amount"] = rng.integers(70000, 150000, len(unusual))
    data.loc[unusual, "donor_age_days"] = 1
    data.loc[unusual, "donations_last_hour"] = 15
    data.loc[unusual, "minutes_since_previous"] = 0.5
    data.loc[unusual, "campaign_donation_ratio"] = 10
    return data

# ---------------------------------------------------------
# INPUTS
# ---------------------------------------------------------
st.sidebar.subheader("📂 Donation data")
uploaded = st.sidebar.file_uploader("Upload donation data (CSV)", type=["csv"])
if uploaded is not None:
    try:
        original_df = pd.read_csv(uploaded)
        source_name = uploaded.name
    except Exception as exc:
        st.error(f"Could not read this CSV file: {exc}")
        st.stop()
else:
    original_df = make_demo_data()
    source_name = "Built-in demonstration data"
    st.sidebar.caption("Using demonstration data. Upload your own CSV to analyse real records.")

if original_df.empty:
    st.error("The uploaded file contains no records.")
    st.stop()

st.sidebar.subheader("⚙️ Detection settings")
algorithm = st.sidebar.selectbox(
    "Machine-learning algorithm",
    ["Isolation Forest", "Local Outlier Factor", "One-Class SVM"]
)
contamination = st.sidebar.slider(
    "Expected unusual-record proportion",
    min_value=0.01, max_value=0.30, value=0.05, step=0.01
)

# Identify likely ID and label columns.
id_candidates = ["donation_id", "transaction_id", "id", "donationid"]
id_column = next((c for c in original_df.columns if c.lower() in id_candidates), None)
label_column = next(
    (c for c in original_df.columns if c.lower() in ["known_fraud", "is_fraud", "fraud_label"]),
    None
)

# Convert numeric-looking columns, then select usable model features.
working_df = original_df.copy()
for column in working_df.columns:
    if column != id_column:
        working_df[column] = pd.to_numeric(working_df[column], errors="ignore")

numeric_columns = working_df.select_dtypes(include=[np.number]).columns.tolist()
excluded = {label_column} if label_column else set()
feature_columns = [
    c for c in numeric_columns
    if c not in excluded and c.lower() not in ["id", "donation_id", "transaction_id"]
]

if not feature_columns:
    st.error(
        "No numeric donation fields were found. Your CSV needs at least one numeric "
        "column, such as amount or donor_age_days."
    )
    st.info("Example columns: donation_id, amount, donor_age_days, donations_last_hour.")
    st.stop()

# Prepare features safely.
X_df = working_df[feature_columns].replace([np.inf, -np.inf], np.nan)
for column in feature_columns:
    X_df[column] = pd.to_numeric(X_df[column], errors="coerce")
X_df = X_df.fillna(X_df.median(numeric_only=True)).fillna(0)

if len(X_df) < 10:
    st.error("Please upload at least 10 valid donation records for anomaly detection.")
    st.stop()

if len(feature_columns) == 1:
    st.sidebar.caption(f"Model feature: {feature_columns[0]}")
else:
    st.sidebar.caption("Model features: " + ", ".join(feature_columns))

# ---------------------------------------------------------
# MACHINE-LEARNING DETECTION
# ---------------------------------------------------------
scaled = StandardScaler().fit_transform(X_df.astype(float))

try:
    if algorithm == "Isolation Forest":
        model = IsolationForest(
            contamination=contamination,
            random_state=42,
            n_estimators=200
        )
        predictions = model.fit_predict(scaled)
        anomaly_scores = -model.decision_function(scaled)

    elif algorithm == "Local Outlier Factor":
        neighbours = min(20, len(X_df) - 1)
        model = LocalOutlierFactor(
            n_neighbors=neighbours,
            contamination=contamination
        )
        predictions = model.fit_predict(scaled)
        anomaly_scores = -model.negative_outlier_factor_

    else:
        model = OneClassSVM(
            kernel="rbf",
            nu=contamination,
            gamma="scale"
        )
        predictions = model.fit_predict(scaled)
        anomaly_scores = -model.decision_function(scaled)

except Exception as exc:
    st.error(f"The selected algorithm could not analyse this file: {exc}")
    st.stop()

results = original_df.copy()
results["anomaly_score"] = np.round(anomaly_scores, 4)
results["status"] = np.where(predictions == -1, "Flag for review", "Normal pattern")

# ---------------------------------------------------------
# EXPLAIN WHY A RECORD WAS FLAGGED
# These are transparent indicators, not proof of fraud.
# ---------------------------------------------------------
def explain_row(row):
    reasons = []
    for column in feature_columns:
        values = pd.to_numeric(X_df[column], errors="coerce").dropna()
        if values.empty:
            continue
        median = values.median()
        q1, q3 = values.quantile([0.25, 0.75])
        iqr = q3 - q1
        value = pd.to_numeric(pd.Series([row[column]]), errors="coerce").iloc[0]
        if pd.isna(value):
            continue

        if iqr > 0 and (value > q3 + 3 * iqr or value < q1 - 3 * iqr):
            direction = "unusually high" if value > q3 else "unusually low"
            reasons.append(f"{column} is {direction} compared with this dataset")
        elif median != 0 and abs(value) > abs(median) * 5:
            direction = "much higher" if abs(value) > abs(median) else "different"
            reasons.append(f"{column} is {direction} than the typical value")

    if not reasons:
        reasons.append("The combination of donation features differs from common patterns")
    return "; ".join(reasons[:3])

results["review_reason"] = [
    explain_row(X_df.iloc[i]) if predictions[i] == -1 else "No unusual pattern detected"
    for i in range(len(results))
]
results = results.sort_values("anomaly_score", ascending=False).reset_index(drop=True)

flagged_df = results[results["status"] == "Flag for review"].copy()
normal_count = int((results["status"] == "Normal pattern").sum())
flagged_count = len(flagged_df)
total_count = len(results)

# ---------------------------------------------------------
# DASHBOARD
# ---------------------------------------------------------
st.subheader("📊 Donation overview")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Donations analysed", f"{total_count:,}")
m2.metric("Flagged for review", f"{flagged_count:,}")
m3.metric("Normal donations", f"{normal_count:,}")
m4.metric("Flag rate", f"{flagged_count / total_count * 100:.1f}%")

amount_column = next(
    (c for c in original_df.columns if c.lower() in ["amount", "donation_amount", "donationamount"]),
    None
)
if amount_column:
    amount_total = pd.to_numeric(original_df[amount_column], errors="coerce").sum()
    st.metric("Total donation amount", f"{amount_total:,.2f}")

if flagged_count:
    st.error(
        f"🚨 {flagged_count} donation(s) have unusual patterns and need human review."
    )
else:
    st.success("No donations were flagged by the selected model.")

left, right = st.columns(2)
with left:
    st.subheader("Normal vs flagged donations")
    st.bar_chart(results["status"].value_counts())
with right:
    st.subheader("Highest anomaly scores")
    chart_df = results.head(15).copy()
    if id_column and id_column in chart_df.columns:
        chart_df = chart_df.set_index(id_column)
        st.bar_chart(chart_df["anomaly_score"])
    else:
        st.bar_chart(chart_df["anomaly_score"])

st.subheader("🔎 Donation analysis results")
status_filter = st.selectbox(
    "Filter donation status",
    ["All", "Flag for review", "Normal pattern"]
)
view_df = results.copy()
if status_filter != "All":
    view_df = view_df[view_df["status"] == status_filter]

preferred_columns = []
if id_column:
    preferred_columns.append(id_column)
preferred_columns += feature_columns + ["anomaly_score", "status", "review_reason"]
if label_column and label_column in results.columns:
    preferred_columns.append(label_column)
preferred_columns = list(dict.fromkeys(c for c in preferred_columns if c in view_df.columns))
st.dataframe(view_df[preferred_columns], use_container_width=True, hide_index=True)

st.subheader("🚨 Suspicious donations requiring review")
if flagged_count:
    st.dataframe(
        flagged_df[preferred_columns],
        use_container_width=True,
        hide_index=True
    )
else:
    st.info("No donations are currently flagged.")

# ---------------------------------------------------------
# SAVE ANALYSIS HISTORY
# ---------------------------------------------------------
st.subheader("💾 Save this analysis")
if st.button("Save analysis to history", disabled=not database_ready):
    try:
        history_json = results.to_json(orient="records", date_format="iso")
        with engine.begin() as connection:
            connection.execute(
                text("""
                    INSERT INTO analysis_history
                    (created_at, filename, algorithm, total_records, flagged_records, results_json)
                    VALUES (:created_at, :filename, :algorithm, :total_records, :flagged_records, :results_json)
                """),
                {
                    "created_at": datetime.now(timezone.utc).isoformat(),
                    "filename": source_name,
                    "algorithm": algorithm,
                    "total_records": int(total_count),
                    "flagged_records": int(flagged_count),
                    "results_json": history_json
                }
            )
        st.success("Analysis saved successfully.")
    except Exception as exc:
        st.error(f"Could not save analysis: {exc}")

if not database_ready:
    st.warning(f"Database is not available: {database_error}")

# ---------------------------------------------------------
# HISTORY (ADMIN ONLY)
# ---------------------------------------------------------
with st.expander("📚 Previous analysis history"):
    if not is_admin:
        st.info("Log in as an administrator from the sidebar to view saved history.")
    elif not database_ready:
        st.error("History is unavailable because the database connection failed.")
    else:
        try:
            with engine.connect() as connection:
                history = pd.read_sql(
                    text("""
                        SELECT id, created_at, filename, algorithm,
                               total_records, flagged_records
                        FROM analysis_history
                        ORDER BY id DESC
                        LIMIT 100
                    """),
                    connection
                )
            if history.empty:
                st.info("No saved analyses yet. Run an analysis and select Save analysis to history.")
            else:
                st.dataframe(history, use_container_width=True, hide_index=True)
                selected_id = st.number_input(
                    "Enter an analysis ID to view its saved results",
                    min_value=1,
                    step=1
                )
                if st.button("Load saved analysis"):
                    with engine.connect() as connection:
                        saved = connection.execute(
                            text("SELECT results_json FROM analysis_history WHERE id = :id"),
                            {"id": int(selected_id)}
                        ).fetchone()
                    if saved:
                        st.dataframe(pd.read_json(saved[0]), use_container_width=True)
                    else:
                        st.warning("That analysis ID was not found.")
        except Exception as exc:
            st.error(f"Could not load history: {exc}")

# ---------------------------------------------------------
# DOWNLOAD REPORT
# ---------------------------------------------------------
st.subheader("📥 Download report")
csv_data = results.to_csv(index=False).encode("utf-8")
st.download_button(
    "Download complete analysis as CSV",
    data=csv_data,
    file_name="crowdfunding_fraud_analysis.csv",
    mime="text/csv"
)

# ---------------------------------------------------------
# MODEL NOTES / DEFENCE EXPLANATION
# ---------------------------------------------------------
with st.expander("ℹ️ How the system works"):
    st.markdown("""
    1. The user uploads donation records in CSV format, or uses demonstration data.
    2. The system identifies numeric donation features and prepares the data.
    3. The selected unsupervised machine-learning algorithm looks for unusual patterns.
    4. Donations identified as unusual are flagged for human review.
    5. The system displays anomaly scores, review explanations, charts and downloadable results.
    6. An administrator can save and inspect previous analyses.

    **Important limitations:** An anomaly is not proof of fraud. The explanation panel
    highlights unusual values and patterns; it does not establish criminal intent.
    Results should be validated with representative, correctly labelled real-world data.
    """)
