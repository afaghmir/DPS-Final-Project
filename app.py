import altair as alt
import joblib
import pandas as pd
import streamlit as st

from src.data import LABELS, clean_text

MODELS = {
    "Logistic Regression": "models/logistic_regression.joblib",
    "Naive Bayes": "models/naive_bayes.joblib",
}


@st.cache_resource
def load_model(path):
    return joblib.load(path)


st.title("Toxic Comment Detection")
st.write("Type a comment to see which of the six toxicity labels apply.")

name = st.selectbox("Model", list(MODELS))
threshold = st.slider("Threshold", 0.1, 0.9, 0.5, 0.05)
comment = st.text_area("Comment", height=120)

if st.button("Check comment") and comment.strip():
    model = load_model(MODELS[name])
    probs = model.predict_proba([clean_text(comment)])[0]
    table = pd.DataFrame({"label": LABELS, "probability": probs.round(3)})
    table["flagged"] = table["probability"] >= threshold

    flagged = table.loc[table["flagged"], "label"].tolist()
    if flagged:
        st.error("Flagged: " + ", ".join(flagged))
    else:
        st.success("No toxicity detected")

    # keep the axis from 0 to 1 so small values do not look big
    chart = alt.Chart(table).mark_bar().encode(
        x=alt.X("label", sort=LABELS),
        y=alt.Y("probability", scale=alt.Scale(domain=[0, 1])),
        color=alt.condition(alt.datum.flagged, alt.value("#c0392b"), alt.value("#888888")),
    )
    st.altair_chart(chart, use_container_width=True)
    st.dataframe(table, hide_index=True)
