import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import shap
import streamlit as st
from cryptography.fernet import Fernet
from sklearn.metrics import (confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)

from src.config import DATA_FILE, MODELS_DIR, TARGET
from src.explain import importance, partial_dependence
from src.features import add_features
from src.preprocessing import load_split

ENC_FILE = ROOT / "data.enc"
REPORTS = ROOT / "reports"
COLORS = {"Retained": "#2563EB", "Churned": "#EA580C"}
GEO = {"France": ("FRA", 2.3, 46.6), "Germany": ("DEU", 10.3, 51.0),
       "Spain": ("ESP", -3.7, 40.1)}
COUNTRIES = list(GEO)
GENDERS = ["Female", "Male"]
FEATURES = ["CreditScore", "Geography", "Gender", "Age", "Tenure", "Balance",
            "NumOfProducts", "HasCrCard", "IsActiveMember", "EstimatedSalary"]

st.set_page_config(page_title="Bank churn risk", page_icon="🏦", layout="wide")


@st.cache_resource
def load_model():
    return joblib.load(MODELS_DIR / "best_model.pkl")


BUNDLE = load_model()
MODEL, THRESHOLD = BUNDLE["model"], BUNDLE["threshold"]


@st.cache_resource
def explainer():
    return shap.TreeExplainer(MODEL.named_steps["model"])


def score(df):
    return MODEL.predict_proba(add_features(df[FEATURES]))[:, 1]


def band(p):
    return np.select([p >= 0.6, p >= THRESHOLD], ["High", "Medium"], "Low")


@st.cache_data
def load_data():
    df = pd.read_csv(DATA_FILE)
    df["Probability"] = score(df)
    df["Risk"] = band(df["Probability"])
    df["Status"] = df[TARGET].map({0: "Retained", 1: "Churned"})
    return df


@st.cache_data
def test_scores():
    _, X_test, _, y_test = load_split()
    return X_test, y_test, MODEL.predict_proba(X_test)[:, 1]


@st.cache_data
def feature_importance():
    X, y, _ = test_scores()
    imp = importance(MODEL, X, y).rename_axis("feature")
    return imp.reset_index(name="auc_drop").sort_values("auc_drop")


def country_map(values, fmt="{:.1f}%"):
    names = list(values.index)
    fig = go.Figure(go.Choropleth(
        locations=[GEO[n][0] for n in names], z=values.values,
        locationmode="ISO-3", showscale=False, marker_line_color="#374151",
        colorscale=[[0, "#FFF1E6"], [0.5, "#FDBA8C"], [1, "#F08A5D"]],
        hoverinfo="skip"))
    fig.add_scattergeo(
        lon=[GEO[n][1] for n in names], lat=[GEO[n][2] for n in names],
        mode="text", hoverinfo="skip", showlegend=False,
        text=[f"<b>{n}</b><br>{fmt.format(values[n])}" for n in names],
        textfont={"size": 16, "color": "#111827"})
    fig.update_geos(
        projection_type="mercator", resolution=50,
        lonaxis_range=[-11, 18], lataxis_range=[35, 56],
        showcountries=True, countrycolor="#9CA3AF",
        showland=True, landcolor="#F3F4F6",
        showocean=True, oceancolor="#E0EEF8")
    fig.update_layout(height=480, margin={"l": 0, "r": 0, "t": 10, "b": 0})
    return fig


def profile():
    with st.sidebar.expander("Customer profile", expanded=True):
        return {
            "CreditScore": st.slider("Credit score", 350, 850, 650),
            "Geography": st.selectbox("Country", COUNTRIES),
            "Gender": st.selectbox("Gender", GENDERS),
            "Age": st.slider("Age", 18, 92, 40),
            "Tenure": st.slider("Tenure (years)", 0, 10, 5),
            "Balance": st.number_input("Balance", 0.0, 260000.0, 75000.0, 1000.0),
            "NumOfProducts": st.slider("Products", 1, 4, 1),
            "HasCrCard": int(st.toggle("Has credit card", True)),
            "IsActiveMember": int(st.toggle("Active member", True)),
            "EstimatedSalary": st.number_input(
                "Estimated salary", 1000.0, 200000.0, 100000.0, 1000.0),
        }


def map_section(d):
    st.subheader("Churn by country")
    c1, c2 = st.columns(2)
    options = {"Churn rate": ("Churn", "{:.1f}%"),
               "Average risk score": ("Risk", "{:.1f}%"),
               "At-risk customers": ("AtRisk", "{:,.0f}"),
               "Balance at risk (M)": ("Balance", "{:,.1f}M")}
    column, fmt = options[c1.selectbox("Map shows", list(options))]
    products = c2.selectbox("Number of products", ["All", 1, 2, 3, 4])
    m = d if products == "All" else d[d.NumOfProducts == products]
    if m.empty:
        st.info("No customers match. Pick another product count.")
        return
    flag = (m.Probability >= THRESHOLD) & (m[TARGET] == 0)
    table = m.assign(Flag=flag, FlagBalance=m.Balance.where(flag, 0))
    table = table.groupby("Geography").agg(
        Customers=("Age", "size"), Churn=(TARGET, "mean"),
        Risk=("Probability", "mean"), AtRisk=("Flag", "sum"),
        Balance=("FlagBalance", "sum"))
    table[["Churn", "Risk"]] *= 100
    table["Balance"] /= 1e6
    left, right = st.columns([3, 2])
    left.plotly_chart(country_map(table[column], fmt))
    right.dataframe(table.round(1), column_config={
        "Churn": "Churn %", "Risk": "Avg risk %",
        "AtRisk": "At risk", "Balance": "Balance at risk (M)"})


def overview():
    st.title("Churn overview")
    df = load_data()
    c1, c2, c3 = st.columns(3)
    geo = c1.multiselect("Country", COUNTRIES, COUNTRIES)
    gender = c2.multiselect("Gender", GENDERS, GENDERS)
    age = c3.slider("Age range", 18, 92, (18, 92))
    d = df[df.Geography.isin(geo) & df.Gender.isin(gender) & df.Age.between(*age)]
    if d.empty:
        st.warning("No customers match. Widen the filters.")
        return

    risky = d[(d.Probability >= THRESHOLD) & (d[TARGET] == 0)]
    k = st.columns(5)
    k[0].metric("Customers", f"{len(d):,}", border=True)
    k[1].metric("Churn rate", f"{d[TARGET].mean():.1%}",
                f"{(d[TARGET].mean() - df[TARGET].mean()) * 100:+.1f} pts vs all",
                delta_color="inverse", border=True)
    k[2].metric("Active members", f"{d.IsActiveMember.mean():.1%}", border=True)
    k[3].metric("At risk, still here", f"{len(risky):,}", border=True)
    k[4].metric("Their balance", f"{risky.Balance.sum() / 1e6:,.1f}M", border=True)

    map_section(d)

    left, right = st.columns(2)
    col = left.selectbox("Compare churn by", ["Gender", "NumOfProducts",
                         "IsActiveMember", "HasCrCard", "Tenure"])
    g = d.groupby(col)[TARGET].agg(["mean", "count"]).reset_index()
    g["mean"] *= 100
    left.plotly_chart(px.bar(g, x=col, y="mean", hover_data=["count"],
                             text_auto=".1f", labels={"mean": "Churn %"},
                             color_discrete_sequence=[COLORS["Churned"]]))
    num = right.selectbox("Distribution of", ["Age", "Balance", "CreditScore",
                                              "EstimatedSalary"])
    right.plotly_chart(px.histogram(d, x=num, color="Status", barmode="overlay",
                                    color_discrete_map=COLORS))
    st.caption("Risk figures include customers used in training.")


def customer_risk():
    st.title("Customer risk")
    p = float(score(pd.DataFrame([customer]))[0])
    left, right = st.columns([3, 2])
    gauge = go.Figure(go.Indicator(
        mode="gauge+number", value=p * 100,
        number={"suffix": "%", "valueformat": ".1f"},
        gauge={"axis": {"range": [0, 100]},
               "bar": {"color": "#111827", "thickness": 0.25},
               "steps": [
                   {"range": [0, THRESHOLD * 100], "color": "#BFE3EE"},
                   {"range": [THRESHOLD * 100, 60], "color": "#FBDFA6"},
                   {"range": [60, 100], "color": "#F4A9AE"}]}))
    left.plotly_chart(gauge)
    right.metric("Risk band", str(band(p)))
    right.metric("Scores higher than",
                 f"{(load_data().Probability < p).mean():.0%} of customers")
    right.caption(f"Low: under {THRESHOLD:.0%}. Medium: up to 60%. High: 60% and above.")

    st.subheader("What drives this score")
    pre = MODEL.named_steps["pre"]
    X = pre.transform(add_features(pd.DataFrame([customer])))
    names = [n.split("__")[1] for n in pre.get_feature_names_out()]
    s = pd.Series(np.asarray(explainer().shap_values(X))[0], index=names)
    s = s.reindex(s.abs().sort_values(ascending=False).index).head(8)
    effect = np.where(s > 0, "Raises risk", "Lowers risk")
    st.plotly_chart(px.bar(
        x=s.values, y=s.index, orientation="h", color=effect,
        category_orders={"y": list(s.index)},
        labels={"x": "SHAP value", "y": "", "color": ""},
        color_discrete_map={"Raises risk": "#C2410C", "Lowers risk": "#0F766E"}))

    st.subheader("Same customer in each country")
    rows = [{**customer, "Geography": c} for c in COUNTRIES]
    st.plotly_chart(country_map(
        pd.Series(score(pd.DataFrame(rows)) * 100, index=COUNTRIES)))


@st.fragment
def simulator():
    c = st.columns(4)
    products = c[0].select_slider("New product count", [1, 2, 3, 4],
                                  customer["NumOfProducts"])
    active = c[1].toggle("Stays active", bool(customer["IsActiveMember"]))
    card = c[2].toggle("Keeps a card", bool(customer["HasCrCard"]))
    balance = c[3].number_input("New balance", 0.0, 260000.0,
                                customer["Balance"], 5000.0)
    new = {**customer, "NumOfProducts": products, "IsActiveMember": int(active),
           "HasCrCard": int(card), "Balance": balance}
    before, after = score(pd.DataFrame([customer, new]))
    a, b = st.columns(2)
    a.metric("Current probability", f"{before:.1%}", border=True)
    b.metric("New probability", f"{after:.1%}",
             f"{(after - before) * 100:+.1f} points",
             delta_color="inverse", border=True)

    st.subheader("Every product and activity combination")
    grid = [{**customer, "NumOfProducts": n, "IsActiveMember": a}
            for a in (0, 1) for n in (1, 2, 3, 4)]
    table = score(pd.DataFrame(grid)).reshape(2, 4) * 100
    st.plotly_chart(px.imshow(
        table, x=["1", "2", "3", "4"], y=["Inactive", "Active"],
        text_auto=".0f", aspect="auto", color_continuous_scale="OrRd",
        labels={"x": "Products", "color": "Risk %"}))

    feature = st.selectbox("See how risk changes with", ["Age", "Balance",
                           "CreditScore", "Tenure", "EstimatedSalary"])
    df = load_data()
    values = np.linspace(df[feature].min(), df[feature].max(), 40)
    curve = score(pd.DataFrame([{**new, feature: v} for v in values])) * 100
    st.plotly_chart(px.line(x=values, y=curve,
                            labels={"x": feature, "y": "Risk %"}))
    st.caption("This is how the model responds, not proof that a change will work.")


def what_if():
    st.title("What-if simulator")
    simulator()


def at_risk():
    st.title("At-risk customers")
    file = st.file_uploader("Score a new CSV with the same columns", type="csv")
    if file:
        d = pd.read_csv(file)
        missing = set(FEATURES) - set(d.columns)
        if missing:
            st.error(f"Add these columns: {', '.join(sorted(missing))}")
            return
        d["Probability"] = score(d)
        d["Risk"] = band(d["Probability"])
    else:
        d = load_data()
        d = d[d[TARGET] == 0]

    c1, c2, c3 = st.columns(3)
    low = c1.slider("Minimum probability", 0.0, 1.0, float(round(THRESHOLD, 2)))
    geo = c2.multiselect("Country", COUNTRIES, COUNTRIES)
    rows = c3.number_input("Rows to show", 10, 5000, 100, 10)
    view = d[(d.Probability >= low) & d.Geography.isin(geo)]
    view = view.sort_values("Probability", ascending=False)
    view = view.assign(BalanceAtRisk=view.Probability * view.Balance)
    cols = [c for c in ["CustomerId", "Geography", "Age", "NumOfProducts",
                        "IsActiveMember", "Balance", "Probability", "Risk",
                        "BalanceAtRisk"] if c in view]
    a, b = st.columns(2)
    a.metric("Matching customers", f"{len(view):,}", border=True)
    b.metric("Expected balance at risk",
             f"{view.BalanceAtRisk.sum() / 1e6:,.1f}M", border=True)
    st.dataframe(view[cols].head(rows), hide_index=True, column_config={
        "Probability": st.column_config.ProgressColumn(
            min_value=0.0, max_value=1.0, format="%.2f"),
        "Balance": st.column_config.NumberColumn(format="%.0f"),
        "BalanceAtRisk": st.column_config.NumberColumn(
            "Balance at risk", format="%.0f")})
    st.download_button("Download list", view[cols].to_csv(index=False),
                       "at_risk_customers.csv", "text/csv")


def drivers():
    st.title("Churn drivers")
    t1, t2, t3 = st.tabs(["Importance", "SHAP", "Partial dependence"])
    t1.plotly_chart(px.bar(
        feature_importance(), x="auc_drop", y="feature", orientation="h",
        labels={"auc_drop": "Drop in ROC-AUC", "feature": ""}))

    pre = MODEL.named_steps["pre"]
    names = [n.split("__")[1] for n in pre.get_feature_names_out()]
    X_enc = pd.DataFrame(pre.transform(test_scores()[0]), columns=names)
    plt.figure()
    shap.summary_plot(explainer().shap_values(X_enc), X_enc, show=False)
    t2.pyplot(plt.gcf())
    plt.close("all")

    grids = {"Age": np.arange(18, 81, 2), "NumOfProducts": [1, 2, 3, 4],
             "Balance": np.linspace(0, 200000, 21), "IsActiveMember": [0, 1],
             "Geography": COUNTRIES, "Gender": GENDERS,
             "CreditScore": np.arange(350, 851, 25), "Tenure": np.arange(11)}
    feature = t3.selectbox("Feature", list(grids))
    means = partial_dependence(MODEL, test_scores()[0], feature, grids[feature])
    if feature == "Geography":
        t3.plotly_chart(country_map(
            pd.Series(np.array(means) * 100, index=COUNTRIES)))
    else:
        t3.plotly_chart(px.line(
            x=grids[feature], y=means, markers=True,
            labels={"x": feature, "y": "Average churn probability"}))


@st.fragment
def threshold_explorer():
    _, y, proba = test_scores()
    st.subheader("Try a threshold on the test set")
    t = st.slider("Threshold", 0.05, 0.95, float(round(THRESHOLD, 2)), 0.01)
    pred = (proba >= t).astype(int)
    m = st.columns(3)
    m[0].metric("Precision", f"{precision_score(y, pred, zero_division=0):.1%}")
    m[1].metric("Recall", f"{recall_score(y, pred):.1%}")
    m[2].metric("F1", f"{f1_score(y, pred):.3f}")
    cm = confusion_matrix(y, pred)
    a, b = st.columns(2)
    a.plotly_chart(px.imshow(
        cm, text_auto=True, x=["Stays", "Churns"], y=["Stayed", "Churned"],
        labels={"x": "Predicted", "y": "Actual"},
        color_continuous_scale="Blues"))
    fpr, tpr, _ = roc_curve(y, proba)
    fig = px.line(x=fpr, y=tpr, title=f"ROC, AUC {roc_auc_score(y, proba):.3f}",
                  labels={"x": "False positive rate", "y": "Recall"})
    fig.add_scatter(x=[cm[0, 1] / cm[0].sum()], y=[cm[1, 1] / cm[1].sum()],
                    mode="markers", marker={"size": 12}, name="Your threshold")
    b.plotly_chart(fig)
    st.caption("For exploring only. The saved threshold came from training data.")


def performance():
    st.title("Model performance")
    st.write(f"Model in use: {BUNDLE['name']}")
    for title, name in [("Cross-validation", "cv_results.csv"),
                        ("Test set", "test_results.csv")]:
        if (REPORTS / name).exists():
            st.subheader(title)
            st.dataframe(pd.read_csv(REPORTS / name).round(3), hide_index=True)
    threshold_explorer()


def ensure_data():
    if DATA_FILE.exists():
        return
    try:
        key = st.secrets["DATA_KEY"]
    except (KeyError, FileNotFoundError):
        st.error("DATA_KEY is missing. Add it in the app's Secrets.")
        st.stop()
    DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
    DATA_FILE.write_bytes(Fernet(key).decrypt(ENC_FILE.read_bytes()))


ensure_data()
customer = profile()
st.navigation([
    st.Page(overview, title="Overview"),
    st.Page(customer_risk, title="Customer risk"),
    st.Page(what_if, title="What-if simulator"),
    st.Page(at_risk, title="At-risk customers"),
    st.Page(drivers, title="Churn drivers"),
    st.Page(performance, title="Model performance"),
]).run()