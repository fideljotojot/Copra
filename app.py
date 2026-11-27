"""Local Copra Lens interface. Run with: streamlit run app.py."""

from pathlib import Path

import streamlit as st

from copra.images import open_image


ARTIFACTS = Path(__file__).resolve().parent / "artifacts"
st.set_page_config(page_title="Copra Lens", page_icon="🌴", layout="centered")
st.markdown(
    """
    <style>
    .stApp { background: #f8f5ed; color: #233c31; }
    .block-container { max-width: 960px; padding-top: 2.6rem; padding-bottom: 3rem; }
    h1, h2, h3 { color: #183f30; font-family: Georgia, 'Times New Roman', serif; }
    h1 { font-size: clamp(2.8rem, 7vw, 4.4rem) !important; letter-spacing: -.055em;
         line-height: 1.05 !important; margin-bottom: .4rem; }
    h2 { font-size: 1.8rem !important; }
    p, label, li { color: #304c3e; }
    .eyebrow { font: 700 .75rem/1.4 sans-serif; letter-spacing: .16em;
                text-transform: uppercase; color: #526b50; margin-bottom: 1rem; }
    .intro { max-width: 620px; font-size: 1.1rem; line-height: 1.65; }
    .stButton > button[kind="primary"] { background: #204c36; color: #fff;
        border: 1px solid #204c36; border-radius: 6px; min-height: 3rem; }
    .stButton > button[kind="primary"]:hover { background: #153b28; border-color: #153b28; }
    .stButton > button:focus-visible { outline: 3px solid #b07830; outline-offset: 3px; }
    [data-testid="stFileUploader"] { border: 1px solid #d7ddce; border-radius: 6px; }
    [data-testid="stMetricValue"] { color: #204c36; font-family: Georgia, serif; }
    hr { border-color: #d5dacb; }
    @media (max-width: 640px) { .block-container { padding-top: 1.5rem; } }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def get_predictor(artifact_directory: str, artifact_signature: tuple):
    """Invalidate the cached model when the artifact files change."""
    from copra.inference import load_predictor

    return load_predictor(Path(artifact_directory))


def artifact_signature() -> tuple:
    if not ARTIFACTS.is_dir():
        return ()
    return tuple(
        (p.name, p.stat().st_mtime_ns, p.stat().st_size)
        for p in sorted(ARTIFACTS.iterdir())
        if p.is_file()
    )


st.markdown('<div class="eyebrow">Copra Lens / Visual dryness research</div>', unsafe_allow_html=True)
st.title("A closer look at copra.")
st.markdown(
    '<p class="intro">Take or upload a clear photo to classify copra as '
    '<strong>very dry</strong>, <strong>semi-dry</strong>, or <strong>wet</strong>.</p>',
    unsafe_allow_html=True,
)
st.caption("LOCAL PROTOTYPE · One photo at a time · No account required")
st.divider()

st.subheader("01 / Add a photo")
source = st.radio("Choose image source", ["Upload a photo", "Use camera"], horizontal=True)
if source == "Upload a photo":
    uploaded = st.file_uploader("Choose a copra image", type=["jpg", "jpeg", "png", "webp"])
else:
    st.caption("Allow camera access when prompted. Camera availability depends on your browser and device.")
    uploaded = st.camera_input("Capture a copra photo")

with st.expander("Tips for a useful photo", expanded=False):
    st.markdown(
        "- Use even, natural light and avoid strong shadows or filters.\n"
        "- Fill the frame with copra and keep the image in focus.\n"
        "- Show one dryness category at a time; avoid mixed batches.\n"
        "- Use photos similar to those in your training dataset."
    )

image = None
if uploaded is not None:
    try:
        image = open_image(uploaded.getvalue())
        st.image(image, caption="Check that the copra is clear and in focus.", use_container_width=True)
    except Exception as exc:
        st.error(f"This image could not be opened. Choose a valid JPG, PNG, or WEBP image. Details: {exc}")

analyze = st.button("Analyze dryness", type="primary", disabled=image is None, use_container_width=True)
if image is None and uploaded is None:
    st.caption("Your photo preview and classification will appear here.")

if analyze and image is not None:
    try:
        with st.spinner("Loading the model and analyzing your photo…"):
            from copra.inference import predict_image

            predictor = get_predictor(str(ARTIFACTS), artifact_signature())
            scores = predict_image(predictor, image)
            # Preserve the backend's display labels and model class mapping.
            ordered = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        st.divider()
        st.subheader("02 / Classification")
        st.metric("Predicted visual class", ordered[0][0])
        st.write("Model scores")
        for label, score in ordered:
            st.progress(float(score), text=f"{label} · {score:.1%}")
        st.info(
            "These are model scores, not calibrated certainty or measured moisture percentages. "
            "The model learns visually assigned labels; results may be unreliable for unfamiliar "
            "lighting, unrelated images, or mixed-dryness samples."
        )
    except FileNotFoundError:
        st.error("No trained model is available yet. Train the model with your labeled images first.")
        st.code("python -m copra.prepare\npython -m copra.train", language="bash")
        st.caption("See README.md for dataset preparation, training, and evaluation commands.")
    except Exception as exc:
        st.error(f"The photo could not be classified. Check the model artifacts and try again. Details: {exc}")

st.divider()
st.caption(
    "Research use · Predictions describe visual dryness categories and do not replace moisture measurements. "
    "This application does not save inspection history."
)
