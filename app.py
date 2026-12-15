from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).parent / "banknote_model.joblib"

# Column order must match train.py. Ranges are the min/max seen in the dataset.
FEATURES = {
    "variance": ("Variance of the wavelet-transformed image", -7.0421, 6.8248),
    "skewness": ("Skewness of the wavelet-transformed image", -13.7731, 12.9516),
    "curtosis": ("Curtosis of the wavelet-transformed image", -5.2861, 17.9274),
    "entropy": ("Entropy of the image", -8.5482, 2.4495),
}
# Assumption: class 0 = authentic, class 1 = inauthentic (state this in the report)
LABELS = {0: "Authentic", 1: "Inauthentic (forged)"}

EXAMPLES = {
    "Authentic-like example": [3.6216, 8.6661, -2.8073, -0.44699],
    "Inauthentic-like example": [-2.5419, -0.65804, 2.6842, 1.1952],
}

st.set_page_config(page_title="Banknote Authenticator", page_icon="💵")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


def fill_example(values):
    for key, value in zip(FEATURES, values):
        st.session_state[key] = value


def clear_inputs():
    for key in FEATURES:
        st.session_state[key] = None


st.title("💵 Banknote Authentication System")
st.write(
    "Enter the four numerical features extracted from a banknote image. "
    "A trained neural network (MLP) predicts whether the note is authentic. "
    "This app does not scan images."
)

if not MODEL_PATH.exists():
    st.error("Model file 'banknote_model.joblib' not found. Put it in the same folder as app.py.")
    st.stop()
model = load_model()

with st.sidebar:
    st.header("Quick examples")
    st.caption("Click to fill the form with sample values.")
    for name, values in EXAMPLES.items():
        st.button(name, on_click=fill_example, args=(values,), use_container_width=True)
    st.button("Clear all inputs", on_click=clear_inputs, use_container_width=True)

st.subheader("Input features")
inputs = {}
col1, col2 = st.columns(2)
for i, (key, (desc, low, high)) in enumerate(FEATURES.items()):
    with (col1 if i % 2 == 0 else col2):
        inputs[key] = st.number_input(
            key.capitalize(), value=None, format="%.5f", key=key,
            placeholder=f"{low} to {high}", help=f"{desc}. Training data range: {low} to {high}.")

if st.button("Predict", type="primary"):
    # Validation
    errors = []
    for key, (_, low, high) in FEATURES.items():
        value = inputs[key]
        if value is None:
            errors.append(f"**{key.capitalize()}** is missing.")
        elif not low <= value <= high:
            errors.append(f"**{key.capitalize()}** = {value} is outside the range the model "
                          f"was trained on ({low} to {high}).")
    if errors:
        st.error("Please fix the following:")
        for e in errors:
            st.write("- " + e)
    else:
        row = pd.DataFrame([[inputs[k] for k in FEATURES]], columns=list(FEATURES))
        predicted = int(model.predict(row)[0])
        probs = model.predict_proba(row)[0]
        classes = [int(c) for c in model.classes_]

        st.subheader("Result")
        if predicted == 0:
            st.success(f"Prediction: **{LABELS[predicted]}**")
        else:
            st.error(f"Prediction: **{LABELS[predicted]}**")
        st.metric("Confidence", f"{probs.max() * 100:.2f}%")

        st.write("Probability for each class")
        prob_df = pd.DataFrame({
            "Class": [LABELS[c] for c in classes],
            "Probability": [round(float(p), 4) for p in probs],
        })
        st.bar_chart(prob_df, x="Class", y="Probability")
        st.dataframe(prob_df, hide_index=True)

st.caption("Model: MLP classifier trained on the UCI Banknote Authentication dataset.")
