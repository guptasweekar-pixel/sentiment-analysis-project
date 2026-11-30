"""Interactive Streamlit app for the saved customer-review sentiment model."""
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st
import preprocessing  # noqa: F401: required to load the custom pipeline cleaner

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "sentiment_pipeline.joblib"
DEFAULT_SAMPLE = "Choose an example review"
SAMPLE_REVIEWS = {
    "Positive example": "This product exceeded my expectations in several ways. It has been a good experience so far.",
    "Negative example": "The item is uncomfortable to use and poorly designed. I would not buy it again.",
    "Neutral example": "The product comes with a charging adapter and a short cable.",
}

st.set_page_config(page_title="ReviewSense | Sentiment Analyzer", page_icon="💬", layout="wide")
st.markdown("""
<style>
.block-container {max-width: 1120px; padding-top: 2rem; padding-bottom: 3rem;}
.hero {padding: 1.55rem 1.8rem; border-radius: 18px; color: white;
       background: linear-gradient(115deg, #16324f 0%, #315c82 58%, #4c7b78 100%);
       margin-bottom: 1rem;}
.hero h1 {color: white; margin: 0; font-size: 2.15rem;}
.hero p {color: #e7f0f7; margin: .45rem 0 0; font-size: 1rem;}
.section-label {color: #52728d; font-size: .78rem; font-weight: 700;
                letter-spacing: .12em; text-transform: uppercase;}
.result-card {padding: 1rem 1.15rem; border-radius: 14px; margin: .35rem 0 .8rem;
              border: 1px solid #d9e2ec; background: #f8fafc;}
.result-card.Positive {border-left: 6px solid #2e8b57;}
.result-card.Negative {border-left: 6px solid #c44949;}
.result-card.Neutral {border-left: 6px solid #d09a25;}
.result-label {font-size: .85rem; color: #526579; margin: 0;}
.result-value {font-size: 1.6rem; font-weight: 750; margin: .15rem 0 0; color: #1c2e40;}
.footer-note {color: #64748b; font-size: .83rem;}
</style>
<div class="hero">
  <h1>💬 ReviewSense</h1>
  <p>Explore how a machine-learning model reads customer reviews and estimates sentiment.</p>
</div>
""", unsafe_allow_html=True)
st.caption("Classify one review or compare two reviews side by side.")

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)


def clear_single():
    st.session_state["single_review"] = ""
    st.session_state["single_sample"] = DEFAULT_SAMPLE
    st.session_state["single_result"] = None


def load_sample():
    selected = st.session_state.get("single_sample", DEFAULT_SAMPLE)
    st.session_state["single_review"] = SAMPLE_REVIEWS.get(selected, "")
    st.session_state["single_result"] = None


def clear_single_result():
    st.session_state["single_result"] = None


def clear_comparison():
    st.session_state["compare_review_a"] = ""
    st.session_state["compare_review_b"] = ""
    st.session_state["compare_result"] = None


def clear_comparison_result():
    st.session_state["compare_result"] = None


def predict(review, model):
    values = model.predict_proba([review])[0]
    labels = model.named_steps["classifier"].classes_
    best = int(values.argmax())
    return {
        "prediction": str(labels[best]),
        "confidence": float(values[best]),
        "classes": [str(label) for label in labels],
        "probabilities": [float(value) for value in values],
    }


def show_result(result, title=None):
    if title:
        st.markdown(f'<div class="section-label">{title}</div>', unsafe_allow_html=True)
    label = result["prediction"]
    st.markdown(
        f'<div class="result-card {label}"><p class="result-label">Predicted sentiment</p>'
        f'<p class="result-value">{label}</p></div>',
        unsafe_allow_html=True,
    )
    confidence = result["confidence"]
    st.metric("Highest class probability", f"{confidence:.1%}")
    probability_table = pd.DataFrame({
        "Sentiment": result["classes"],
        "Estimated probability": result["probabilities"],
    }).sort_values("Estimated probability", ascending=False)
    st.bar_chart(probability_table.set_index("Sentiment"))
    st.dataframe(
        probability_table.style.format({"Estimated probability": "{:.1%}"}),
        use_container_width=True,
        hide_index=True,
    )


model = load_model()
if model is None:
    st.error("Trained model not found. Run `python train.py` in the project folder, then refresh this page.")
else:
    st.session_state.setdefault("analysis_mode", "Single review")
    st.session_state.setdefault("single_review", "")
    st.session_state.setdefault("single_sample", DEFAULT_SAMPLE)
    st.session_state.setdefault("single_result", None)
    st.session_state.setdefault("compare_review_a", "")
    st.session_state.setdefault("compare_review_b", "")
    st.session_state.setdefault("compare_result", None)

    st.sidebar.header("About this project")
    st.sidebar.write("**Model:** TF-IDF + Logistic Regression")
    st.sidebar.write("**Labels:** Positive · Neutral · Negative")
    st.sidebar.info(
        "The training file has 10,000 rows but only 300 unique review texts. "
        "Predictions on unfamiliar wording can be wrong."
    )
    with st.sidebar.expander("What do the percentages mean?"):
        st.write("They are the model's estimated probabilities for each class, not guarantees of correctness.")

    mode = st.radio(
        "Choose an analysis mode",
        ["Single review", "Compare two reviews"],
        horizontal=True,
        key="analysis_mode",
    )

    if mode == "Single review":
        left, right = st.columns([1.15, 0.85], gap="large")
        with left:
            st.markdown('<div class="section-label">Your review</div>', unsafe_allow_html=True)
            st.selectbox(
                "Load a sample review",
                [DEFAULT_SAMPLE, *SAMPLE_REVIEWS.keys()],
                key="single_sample",
                on_change=load_sample,
                help="Choose an example, then edit it or analyze it as-is.",
            )
            review = st.text_area(
                "Customer review",
                height=180,
                placeholder="Type or paste a customer review here...",
                key="single_review",
                on_change=clear_single_result,
            )
            words = len(review.split()) if review.strip() else 0
            st.caption(f"{len(review)} characters · {words} words")
            analyze_col, clear_col = st.columns([1, 1])
            with analyze_col:
                analyze = st.button("Analyze review", type="primary", use_container_width=True)
            with clear_col:
                st.button("Clear", on_click=clear_single, use_container_width=True)
            if analyze:
                if review.strip():
                    st.session_state["single_result"] = predict(review.strip(), model)
                else:
                    st.warning("Type a review or choose a sample first.")
        with right:
            st.markdown('<div class="section-label">Prediction</div>', unsafe_allow_html=True)
            result = st.session_state.get("single_result")
            if result:
                show_result(result)
            else:
                st.info("Your prediction and class probabilities will appear here.")

    else:
        st.markdown('<div class="section-label">Compare two customer reviews</div>', unsafe_allow_html=True)
        col_a, col_b = st.columns(2, gap="large")
        with col_a:
            review_a = st.text_area(
                "Review A", height=155, key="compare_review_a",
                placeholder="Enter the first review...", on_change=clear_comparison_result,
            )
        with col_b:
            review_b = st.text_area(
                "Review B", height=155, key="compare_review_b",
                placeholder="Enter the second review...", on_change=clear_comparison_result,
            )
        button_col, clear_col = st.columns([1, 1])
        with button_col:
            compare = st.button("Compare reviews", type="primary", use_container_width=True)
        with clear_col:
            st.button("Clear both", on_click=clear_comparison, use_container_width=True)
        if compare:
            if review_a.strip() and review_b.strip():
                st.session_state["compare_result"] = [
                    predict(review_a.strip(), model), predict(review_b.strip(), model)
                ]
            else:
                st.warning("Enter text in both review boxes before comparing.")
        results = st.session_state.get("compare_result")
        if results:
            out_a, out_b = st.columns(2, gap="large")
            with out_a:
                show_result(results[0], "Review A")
            with out_b:
                show_result(results[1], "Review B")

    with st.expander("How does this app work?"):
        st.write(
            "The saved pipeline cleans the review, converts its words into TF-IDF features, "
            "and estimates sentiment with Logistic Regression. It does not retrain when the app starts."
        )
        st.write(
            "The model was evaluated on 60 unique held-out reviews. The dataset is small and repetitive, "
            "so a high test score does not guarantee correct predictions on new wording."
        )

st.markdown(
    '<p class="footer-note">Built for learning classical NLP. Model probabilities are estimates, not guarantees.</p>',
    unsafe_allow_html=True,
)
