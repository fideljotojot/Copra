"""Local Copra Lens interface. Run with: streamlit run app.py."""

from base64 import b64encode
from datetime import datetime, timedelta, timezone
from io import BytesIO
from pathlib import Path

import streamlit as st

from copra.images import open_image
from copra.history import append_history, delete_history, load_history
from copra.ui_state import change_source, clear_photo, initialize_state, sync_photo


ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
HISTORY_DB = ROOT / "data" / "assessment_history.sqlite3"
BRAND_ICON = ROOT / "assets" / "favicon.png"
BRAND_ICON_URI = "data:image/png;base64," + b64encode(BRAND_ICON.read_bytes()).decode("ascii")
st.set_page_config(page_title="Copra Lens", page_icon=str(BRAND_ICON), layout="wide")
initialize_state(st.session_state)
st.session_state.setdefault("dark_mode", True)
st.session_state.setdefault("copra_busy", False)
st.session_state.setdefault("copra_history", [])
try:
    st.session_state["copra_history"] = load_history(HISTORY_DB)
    st.session_state["history_storage_error"] = None
except Exception:
    st.session_state["history_storage_error"] = "Saved history could not be loaded. Check that the local data folder is accessible."
st.markdown(
    "<style>" + (ROOT / "assets" / "styles.css").read_text(encoding="utf-8") + "</style>",
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def get_predictor(artifact_directory: str, signature: tuple):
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


def reset_sample():
    clear_photo(st.session_state)
    st.session_state.pop("copra_replacement", None)
    st.session_state["copra_busy"] = False


def replace_sample(widget_key):
    replacement = st.session_state.get(widget_key)
    if replacement is not None:
        reset_sample()
        st.session_state["copra_replacement"] = replacement
        st.session_state["copra_source_widget"] = "Upload"


def request_analysis():
    st.session_state["copra_scores"] = None
    st.session_state["copra_error"] = None
    st.session_state["copra_busy"] = True


def toggle_theme():
    st.session_state["dark_mode"] = not st.session_state["dark_mode"]


def clear_history():
    try:
        delete_history(HISTORY_DB)
    except Exception:
        st.session_state["history_clear_error"] = "History could not be cleared from disk. Please try again."
    else:
        st.session_state["copra_history"] = []
        st.session_state["history_clear_error"] = None
        st.session_state["history_save_error"] = None


def technical_details(details: str, missing_model: bool = False):
    with st.expander("Technical details"):
        if missing_model:
            st.write("Prepare your labeled dataset and train a model before analyzing photos.")
            st.code("python -m copra.prepare\npython -m copra.train", language="bash")
            st.caption("See README.md for preparation, training and evaluation instructions.")
        st.code(details, language="text")


def render_assessment():
    with st.container(key="page-intro"):
        st.markdown('<p class="page-eyebrow">FROM PHOTO TO INSIGHT</p>', unsafe_allow_html=True)
        st.title("A closer look at your copra.")
        st.markdown(
            '<p class="intro">Assess visual dryness with a single photo. A little clarity goes a long way.</p>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<ol class="workflow" aria-label="Assessment workflow">'
            '<li><span>01</span><strong>Add a photo</strong></li>'
            '<li><span>02</span><strong>Review your sample</strong></li>'
            '<li><span>03</span><strong>Assess dryness</strong></li></ol>',
            unsafe_allow_html=True,
        )

    # Review occupies the capture area's position once a valid photo is ready.
    review_slot = st.container()
    capture_column, guidance_column = st.columns([1.7, 1], gap="medium")
    with guidance_column:
        st.markdown(
            '<aside class="capture-guide"><p class="guide-label">PHOTO CHECKLIST</p>'
            '<h2>Good photos.<br>Better assessments.</h2>'
            '<div class="guide-item"><span>01</span><div><strong>Even, natural light</strong>'
            '<p>Avoid strong shadows and filters.</p></div></div>'
            '<div class="guide-item"><span>02</span><div><strong>One dryness category</strong>'
            '<p>Keep mixed batches out of the frame.</p></div></div>'
            '<div class="guide-item"><span>03</span><div><strong>Close and in focus</strong>'
            '<p>Fill the photo with copra, with details clearly visible.</p></div></div></aside>',
            unsafe_allow_html=True,
        )

    with capture_column, st.container(key="capture-area"):
        st.markdown('<p class="section-eyebrow">YOUR SAMPLE</p>', unsafe_allow_html=True)
        st.subheader("Add a sample photo")
        source = st.radio(
            "Photo source", ["Upload", "Camera"], horizontal=True, key="copra_source_widget",
            disabled=st.session_state["copra_busy"],
        )
        if change_source(st.session_state, source):
            st.session_state["copra_busy"] = False
        capture_key = f"copra_capture_{st.session_state['copra_capture_generation']}_{source}"
        if source == "Upload":
            uploaded = st.file_uploader(
                "Choose a copra photo", type=["jpg", "jpeg", "png", "webp"],
                key=capture_key, label_visibility="collapsed", disabled=st.session_state["copra_busy"],
            )
            st.caption("JPG, PNG or WEBP · Maximum 20 MB")
        else:
            st.caption("Allow camera access in your browser, then capture a clear photo of the sample.")
            uploaded = st.camera_input("Capture a copra photo", key=capture_key, disabled=st.session_state["copra_busy"])

        if uploaded is not None:
            st.session_state.pop("copra_replacement", None)
        elif source == "Upload":
            uploaded = st.session_state.get("copra_replacement")
        else:
            st.session_state.pop("copra_replacement", None)
        data = uploaded.getvalue() if uploaded is not None else None
        if sync_photo(st.session_state, source, data):
            st.session_state["copra_busy"] = False
        image = None
        if data is not None:
            try:
                image = open_image(data)
            except Exception as exc:
                st.error("We couldn't read this photo. Try another JPG, PNG or WEBP image under 20 MB.")
                technical_details(str(exc))

    if image is not None:
        busy = st.session_state["copra_busy"]
        scores = st.session_state["copra_scores"]
        error = st.session_state["copra_error"]
        complete = bool(scores) and not busy and not error
        with review_slot, st.container(key="review-workspace"):
            preview, actions = st.columns([1.2, 1] if complete else [1.4, 1], gap="medium")
            with preview:
                if complete:
                    preview_buffer = BytesIO()
                    image.save(preview_buffer, format="PNG")
                    preview_uri = "data:image/png;base64," + b64encode(preview_buffer.getvalue()).decode("ascii")
                    st.markdown(
                        '<section class="assessed-preview"><h3>Assessed sample</h3>'
                        '<div class="assessed-photo">'
                        f'<img src="{preview_uri}" alt="Assessed copra sample"></div>'
                        '<p>The photo used for this visual assessment.</p></section>',
                        unsafe_allow_html=True,
                    )
                else:
                    st.subheader("Review your sample")
                    st.image(image, caption="Check the focus, lighting and sample before analyzing.",
                             use_container_width=True)
            with actions:
                if complete:
                    from html import escape

                    ordered = sorted(scores.items(), key=lambda item: item[1], reverse=True)
                    predicted_class, top_score = ordered[0]
                    category = str(predicted_class).lower().replace("_", " ").replace("-", " ")
                    descriptions = {
                        "very dry": "This sample most closely matches the model's very dry visual category.",
                        "semi dry": "This sample most closely matches the model's semi-dry visual category.",
                        "wet": "This sample most closely matches the model's wet visual category.",
                    }
                    description = descriptions.get(category, "The model selected this visual category for your sample.")
                    st.markdown(
                        '<section class="assessment-result" aria-label="Visual assessment result">'
                        '<p class="result-eyebrow">VISUAL ASSESSMENT</p>'
                        '<p class="result-complete" role="status">Assessment complete</p>'
                        f'<h2>{escape(str(predicted_class))}</h2>'
                        f'<p class="result-description">{escape(description)}</p>'
                        '<div class="result-score"><span>Model score</span>'
                        f'<strong>{float(top_score):.1%}</strong></div></section>',
                        unsafe_allow_html=True,
                    )
                    with st.popover("View full details", icon=":material/info:", use_container_width=True):
                        st.markdown('<h3 class="score-details-title">Score breakdown</h3>'
                                    '<p class="score-details-intro">How the sample compares across visual categories</p>',
                                    unsafe_allow_html=True)
                        for label, score in ordered:
                            st.progress(float(score), text=f"{label} · {score:.1%}")
                        st.caption("Visual categories only. Model scores are not measured moisture percentages or calibrated certainty.")
                    with st.container(key="scan-another-picker"):
                        replacement_key = f"replacement_{st.session_state['copra_capture_generation']}"
                        st.file_uploader(
                            "Scan another sample", type=["jpg", "jpeg", "png", "webp"],
                            key=replacement_key, label_visibility="collapsed",
                            on_change=replace_sample, args=(replacement_key,),
                        )
                    st.button("Analyze again", key="analyze", on_click=request_analysis, use_container_width=True)
                else:
                    status = "Analyzing sample" if busy else "Analysis unsuccessful" if error else "Ready to analyze"
                    status_class = " status-processing" if busy else " status-error" if error else ""
                    st.markdown(f'<p class="sample-status{status_class}" role="status">{status}</p>', unsafe_allow_html=True)
                    st.subheader("Try another assessment" if error else "Assess visual dryness")
                    if error:
                        st.error(error["message"])
                        technical_details(error["details"], error["kind"] == "missing_model")
                    else:
                        st.write("Make sure the photo shows one clear sample with even lighting.")
                    st.button(
                        "Analyzing…" if busy else "Try again" if error else "Analyze dryness",
                        type="primary", key="analyze", on_click=request_analysis,
                        disabled=busy, use_container_width=True,
                    )
                    st.button("Choose another sample" if error else "Clear photo",
                              on_click=reset_sample, disabled=busy, use_container_width=True)
                    if not error:
                        st.caption("Clear this photo to upload or capture a different sample.")

                if busy:
                    with st.spinner("Analyzing your sample. This may take a moment…"):
                        try:
                            from copra.inference import predict_image

                            predictor = get_predictor(str(ARTIFACTS), artifact_signature())
                            st.session_state["copra_scores"] = predict_image(predictor, image)
                        except FileNotFoundError as exc:
                            st.session_state["copra_error"] = {
                                "kind": "missing_model",
                                "message": "A trained model isn't available yet. Set up the model, then try again.",
                                "details": str(exc),
                            }
                        except Exception as exc:
                            st.session_state["copra_error"] = {
                                "kind": "analysis",
                                "message": "We couldn't analyze this sample. Try again or choose another photo.",
                                "details": str(exc),
                            }
                        finally:
                            history_scores = st.session_state["copra_scores"]
                            history_error = st.session_state["copra_error"]
                            history_entry = {
                                "time": datetime.now(timezone(timedelta(hours=8))).strftime("%b %d, %Y · %I:%M:%S %p"),
                                "sample": getattr(uploaded, "name", "Camera sample") if source == "Upload" else "Camera sample",
                                "source": source,
                                "scores": {label: float(score) for label, score in history_scores.items()} if history_scores else None,
                                "error": history_error["message"] if history_error else None,
                            }
                            st.session_state["copra_history"].insert(0, history_entry)
                            del st.session_state["copra_history"][50:]
                            try:
                                append_history(HISTORY_DB, history_entry)
                                st.session_state["history_save_error"] = None
                            except Exception:
                                st.session_state["history_save_error"] = "The last assessment could not be saved to disk. Its result is available in this session only."
                            st.session_state["copra_busy"] = False
                    st.rerun()

    with st.container(key="assessment-help"):
        with st.expander("How to interpret an assessment"):
            st.write("The model assigns a visual class: very dry, semi-dry or wet. These are visually labeled categories, not moisture measurements.")
            st.write("Use photos similar to the training dataset. Unfamiliar lighting, unrelated objects and mixed samples may give unreliable results.")



def render_logs():
    def label_text(value):
        """Keep filenames as plain text in Streamlit's Markdown expander labels."""
        text = str(value).replace("\n", " ").replace("\r", " ")
        return text.translate({ord(char): "\\" + char for char in "\\`*_{}[]()<>!|#"})

    history = st.session_state["copra_history"]
    successful = sum(bool(entry["scores"]) for entry in history)
    with st.container(key="logs-page"):
        with st.container(key="logs-intro"):
            st.markdown('<p class="page-eyebrow">SESSION ACTIVITY</p>', unsafe_allow_html=True)
            st.title("Assessment logs")
            st.markdown('<p class="intro">Your samples, results, and progress in one place.</p>', unsafe_allow_html=True)
        st.markdown(
            '<div class="logs-summary" aria-label="Assessment summary">'
            f'<div><span>Total attempts</span><strong>{len(history):02d}</strong></div>'
            f'<div><span>Successful</span><strong>{successful:02d}</strong></div>'
            f'<div><span>Unsuccessful</span><strong>{len(history) - successful:02d}</strong></div>'
            '</div>', unsafe_allow_html=True,
        )
        with st.container(key="assessment-history"):
            with st.container(key="history-toolbar"):
                heading, action = st.columns([3, 1], gap="small")
                with heading:
                    st.markdown('<h2 class="history-heading">Recent assessments</h2>'
                                '<p class="history-note">Latest 50 attempts · Saved on this computer · Manila time</p>',
                                unsafe_allow_html=True)
                with action:
                    st.button("Clear history", icon=":material/delete_history:", on_click=clear_history,
                              disabled=st.session_state["copra_busy"] or not history, use_container_width=True)
            if history:
                for entry in history:
                    result = max(entry["scores"], key=entry["scores"].get) if entry["scores"] else "Unsuccessful"
                    sample = str(entry["sample"])
                    short_sample = sample if len(sample) <= 55 else sample[:52] + "…"
                    title = f'{label_text(result)} · {label_text(short_sample)} · {label_text(entry["time"])}'
                    with st.expander(title, icon=":material/check_circle:" if entry["scores"] else ":material/error_outline:"):
                        st.text(sample)
                        st.caption(f'Source: {entry["source"]}')
                        if entry["scores"]:
                            for label, score in sorted(entry["scores"].items(), key=lambda item: item[1], reverse=True):
                                st.progress(float(score), text=f"{label} · {score:.1%}")
                            st.caption("Model scores are not measured moisture percentages or calibrated certainty.")
                        elif entry["error"]:
                            st.write(entry["error"])
            else:
                st.markdown(
                    '<div class="logs-empty"><span class="empty-count" aria-hidden="true">00</span>'
                    '<h3>A fresh start for your samples.</h3>'
                    '<p>Analyze a photo from Scan to see your first assessment here.</p></div>',
                    unsafe_allow_html=True,
                )


assessment_page = st.Page(render_assessment, title="Assessment", icon=":material/add_a_photo:", default=True)
logs_page = st.Page(render_logs, title="Logs", icon=":material/history:", url_path="logs")
navigation = st.navigation([assessment_page, logs_page], position="hidden")

with st.container(key="brand-header"):
    brand, appearance, scan, logs = st.columns([4, 0.2, 0.6, 0.6], gap="small")
    with brand:
        st.markdown(
            '<div class="wordmark">'
            f'<img class="copra-mark" src="{BRAND_ICON_URI}" alt="">'
            '<div><strong>Copra Lens</strong><span>Visual dryness assessment</span></div></div>',
            unsafe_allow_html=True,
        )
    with appearance:
        theme_action = "Switch to light mode" if st.session_state["dark_mode"] else "Switch to dark mode"
        st.button(
            theme_action, key="theme-toggle", on_click=toggle_theme,
            icon=":material/light_mode:" if st.session_state["dark_mode"] else ":material/dark_mode:",
            help=theme_action, disabled=st.session_state["copra_busy"],
        )

    with scan:
        st.page_link(assessment_page, label="Scan", icon=":material/add_a_photo:", disabled=st.session_state["copra_busy"])
    with logs:
        st.page_link(logs_page, label="Logs", icon=":material/history:", disabled=st.session_state["copra_busy"])

st.markdown(
    '<span class="copra-theme-dark" hidden></span>' if st.session_state["dark_mode"]
    else '<span class="copra-theme-light" hidden></span>',
    unsafe_allow_html=True,
)
navigation.run()
if st.session_state.get("history_storage_error"):
    st.error(st.session_state["history_storage_error"])
if st.session_state.get("history_clear_error"):
    st.error(st.session_state["history_clear_error"])
if st.session_state.get("history_save_error"):
    st.warning(st.session_state["history_save_error"])

st.markdown(
    '<footer class="footer"><p><strong>Research use</strong> · Visual categories do not replace moisture measurements.</p>'
    '<p>Assessment logs are saved on this computer and shared across its app sessions. '
    'Photos are not saved. Clear history removes the saved logs.</p></footer>',
    unsafe_allow_html=True,
)
