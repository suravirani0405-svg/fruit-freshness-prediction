from pathlib import Path
import sys
import tempfile

import streamlit as st

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from src.predict import predict_freshness

st.set_page_config(
    page_title="Fruit Freshness",
    page_icon="🍎",
    layout="wide",
)

st.title("🍎 Fruit Freshness Analyzer")
st.write("Upload a fruit photo to estimate its visual freshness.")
st.caption("Random Forest · 22 image features · 3 freshness classes")
st.divider()

uploaded = st.file_uploader(
    "Choose a fruit image",
    type=["jpg", "jpeg", "png"],
    help="For best results, use a clear photo of one fruit.",
)

# Clear the old result when the uploaded image changes.
image_key = (
    (uploaded.name, uploaded.getvalue()) if uploaded else None
)
if st.session_state.get("image_key") != image_key:
    st.session_state.image_key = image_key
    st.session_state.pop("result", None)

if uploaded is None:
    st.info("Upload an image to start the analysis.")
else:
    left, right = st.columns(2, gap="large")

    with left:
        st.subheader("Image preview")
        st.image(uploaded, use_container_width=True)

        from PIL import Image

        uploaded.seek(0)
        with Image.open(uploaded) as img:
            width, height = img.size

        st.caption(f"Resolution: {width} × {height} pixels")

        if min(width, height) < 256:
            st.warning(
                "This image is small. Try a higher-resolution photo "
                "for a clearer view of the fruit."
            )

        uploaded.seek(0)
    with right:
        st.subheader("Freshness analysis")

        if st.button("Analyze image", type="primary"):
            st.session_state.pop("result", None)
            try:
                with st.spinner("Extracting features and predicting..."):
                    with tempfile.TemporaryDirectory() as temp_dir:
                        suffix = Path(uploaded.name).suffix.lower()
                        image_path = Path(temp_dir) / f"fruit{suffix}"
                        image_path.write_bytes(uploaded.getvalue())
                        st.session_state.result = predict_freshness(
                            image_path
                        )
            except Exception as e:
                st.error(f"Could not analyze this image: {e}")

        if "result" in st.session_state:
            result = st.session_state.result
            prediction = result["prediction"]
            probabilities = result["probabilities"]

            if prediction == "Fresh":
                ranked = sorted(
                    probabilities.items(),
                    key=lambda item: item[1],
                    reverse=True,
                )

                top_probability = float(ranked[0][1])
                margin = top_probability - float(ranked[1][1])

                st.metric("Predicted freshness", prediction)
                

                
            elif prediction == "Semi-Fresh":
                st.warning("Predicted: Semi-Fresh")
            else:
                st.error(f"Predicted: {prediction}")

            st.metric(
                "Highest model probability",
                f"{max(probabilities.values()):.1%}",
            )

            st.write("**Probability by class**")
            for label, probability in sorted(
                probabilities.items(),
                key=lambda item: item[1],
                reverse=True,
            ):
                st.progress(
                    float(probability),
                    text=f"{label} · {probability:.1%}",
                )
        else:
            st.caption("Click Analyze image to see the result.")

st.divider()
st.caption(
    "This is a visual estimate, not a food-safety test. "
    "Lighting, background, and fruit type can affect predictions."
)