"""Local Copra Lens interface. Run with: streamlit run app.py."""

from base64 import b64encode
from datetime import datetime, timedelta, timezone
from html import escape
from io import BytesIO
from pathlib import Path

import streamlit as st

from copra.images import open_image
from copra.history import append_history, delete_history, load_history
from copra.ui_state import change_source, clear_photo, initialize_state, sync_photo


ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts-run2"
HISTORY_DB = ROOT / "data" / "assessment_history.sqlite3"
HISTORY_PAGE_SIZE_OPTIONS = (10, 20, 50)
DEFAULT_HISTORY_PAGE_SIZE = 10
BRAND_ICON = ROOT / "assets" / "favicon.png"
BRAND_ICON_URI = "data:image/png;base64," + b64encode(BRAND_ICON.read_bytes()).decode("ascii")
st.set_page_config(page_title="Copra Lens", page_icon=str(BRAND_ICON), layout="wide")
initialize_state(st.session_state)
st.session_state.setdefault("dark_mode", True)
st.session_state.setdefault("copra_busy", False)
st.session_state.setdefault("copra_history", [])
st.session_state.setdefault("history_page_size", DEFAULT_HISTORY_PAGE_SIZE)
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
        st.session_state["assessment_history_page"] = 0
        st.session_state["history_clear_error"] = None
        st.session_state["history_save_error"] = None


def set_history_page(page: int):
    st.session_state["assessment_history_page"] = page


def reset_history_page():
    st.session_state["assessment_history_page"] = 0


def technical_details(details: str, missing_model: bool = False):
    with st.expander("Technical details"):
        if missing_model:
            st.write("Prepare your labeled dataset and train a model before analyzing photos.")
            st.code("python -m copra.prepare\npython -m copra.train", language="bash")
            st.caption("See README.md for preparation, training and evaluation instructions.")
        st.code(details, language="text")


def display_category(label: str) -> str:
    return str(label).replace("_", " ").title()


def render_assessment():
    with st.container(key="page-intro"):
        eyebrow_column, guide_column = st.columns([12, 1], gap="small")
        with eyebrow_column:
            st.markdown('<p class="page-eyebrow">FROM PHOTO TO INSIGHT</p>', unsafe_allow_html=True)
        with guide_column:
            with st.popover(
                "Assessment guide",
                icon=":material/info:",
            ):
                st.markdown(
                    '<section class="assessment-guide-card">'
                    '<p class="assessment-guide-eyebrow">RESULT GUIDE</p>'
                    '<h3 class="assessment-guide-title">About this assessment</h3>'
                    '<p class="assessment-guide-copy">Results show visual categories, not measured moisture.</p>'
                    '<div class="assessment-guide-categories" aria-label="Visual categories">'
                    '<span>Very Dry</span><span>Semi-Dry</span><span>Wet</span></div>'
                    '<div class="assessment-guide-tip"><strong>For a clearer result</strong>'
                    '<p>Photograph one category in lighting similar to the training images. Mixed samples may be less reliable.</p>'
                    '</div></section>',
                    unsafe_allow_html=True,
                )
        st.title("A closer look at your copra.")
        st.markdown(
            '<p class="intro">Assess visual dryness with a single photo. A little clarity goes a long way.</p>',
            unsafe_allow_html=True,
        )
        workflow_slot = st.empty()

    # Review occupies the capture area's position once a valid photo is ready.
    review_slot = st.empty()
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
        st.markdown('<p class="section-eyebrow">YOUR PHOTO</p>', unsafe_allow_html=True)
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

    active_step = 1 if image is None else 3 if (
        st.session_state["copra_busy"] or st.session_state["copra_scores"] or st.session_state["copra_error"]
    ) else 2
    finished = bool(st.session_state["copra_scores"])
    workflow_items = []
    for number, label in enumerate(("Add a photo", "Review your photo", "Assess dryness"), start=1):
        done = number < active_step or (number == 3 and finished)
        state_class = "step-done" if done else "step-active" if number == active_step else "step-pending"
        current = ' aria-current="step"' if number == active_step else ""
        marker = "✓" if done else f"{number:02d}"
        workflow_items.append(f'<li class="{state_class}"{current}><span>{marker}</span><strong>{label}</strong></li>')
    workflow_slot.markdown('<ol class="workflow" aria-label="Assessment workflow">'
                           + "".join(workflow_items) + '</ol>', unsafe_allow_html=True)

    if image is not None:
        busy = st.session_state["copra_busy"]
        scores = st.session_state["copra_scores"]
        error = st.session_state["copra_error"]
        complete = bool(scores) and not busy and not error
        # Replace the previous panel before blocking on model inference.
        review_slot.empty()
        with review_slot.container(), st.container(key="review-workspace"):
            sample_heading = "Dryness result" if complete else "Review your photo"
            sample_eyebrow = "ASSESSMENT" if complete else "YOUR PHOTO"
            st.markdown(
                f'<div class="sample-heading"><p class="section-eyebrow">{sample_eyebrow}</p>'
                f'<h2>{sample_heading}</h2></div>', unsafe_allow_html=True,
            )
            preview, actions = st.columns([1.2, 1] if complete else [1.4, 1], gap="medium")
            with preview:
                if complete:
                    preview_buffer = BytesIO()
                    image.save(preview_buffer, format="PNG")
                    preview_uri = "data:image/png;base64," + b64encode(preview_buffer.getvalue()).decode("ascii")
                    st.markdown(
                        '<section class="assessed-preview">'
                        '<div class="assessed-photo">'
                        f'<img src="{preview_uri}" alt="Assessed copra sample"></div>'
                        '<p>The photo used for this visual assessment.</p></section>',
                        unsafe_allow_html=True,
                    )
                else:
                    st.image(image, caption="Check the focus, lighting and sample before analyzing.",
                             use_container_width=True)
            with actions:
                if complete:
                    ordered = sorted(scores.items(), key=lambda item: item[1], reverse=True)
                    predicted_class, top_score = ordered[0]
                    category = str(predicted_class).lower().replace("_", " ").replace("-", " ")
                    descriptions = {
                        "very dry": "This sample most closely matches the model's Very Dry visual category.",
                        "semi dry": "This sample most closely matches the model's Semi-Dry visual category.",
                        "wet": "This sample most closely matches the model's Wet visual category.",
                    }
                    description = descriptions.get(category, "The model selected this visual category for your sample.")
                    st.markdown(
                        '<section class="assessment-result" aria-label="Visual assessment result">'
                        '<p class="result-eyebrow">VISUAL ASSESSMENT</p>'
                        '<p class="result-complete" role="status">Assessment complete</p>'
                        f'<h2>{escape(display_category(predicted_class))}</h2>'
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
                            st.progress(float(score), text=f"{display_category(label)} · {score:.1%}")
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
                    review_title = "Try another assessment" if error else "Assess visual dryness"
                    if error:
                        review_description = error["message"]
                        technical_details(error["details"], error["kind"] == "missing_model")
                    else:
                        review_description = "Make sure the photo shows one clear sample with even lighting."
                    st.markdown(
                        '<section class="review-action-card">'
                        f'<p class="review-status{status_class}" role="status">{status}</p>'
                        f'<h2>{review_title}</h2>'
                        f'<p class="review-description">{escape(review_description)}</p>'
                        '</section>',
                        unsafe_allow_html=True,
                    )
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
                            st.session_state["assessment_history_page"] = 0
                            try:
                                append_history(HISTORY_DB, history_entry)
                                st.session_state["history_save_error"] = None
                            except Exception:
                                st.session_state["history_save_error"] = "The last assessment could not be saved to disk. Its result is available in this session only."
                            st.session_state["copra_busy"] = False
                    st.rerun()

def render_logs():
    def label_text(value):
        """Keep filenames as plain text in Streamlit's Markdown expander labels."""
        text = str(value).replace("\n", " ").replace("\r", " ")
        return text.translate({ord(char): "\\" + char for char in "\\`*_{}[]()<>!|#"})

    history = st.session_state["copra_history"]
    successful = sum(bool(entry["scores"]) for entry in history)
    page_size = st.session_state["history_page_size"]
    page_count = (len(history) + page_size - 1) // page_size
    current_page = min(
        st.session_state.get("assessment_history_page", 0),
        max(page_count - 1, 0),
    )
    st.session_state["assessment_history_page"] = current_page
    page_start = current_page * page_size
    page_entries = history[page_start:page_start + page_size]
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
                for entry in page_entries:
                    result = display_category(max(entry["scores"], key=entry["scores"].get)) if entry["scores"] else "Unsuccessful"
                    sample = str(entry["sample"])
                    short_sample = sample if len(sample) <= 55 else sample[:52] + "…"
                    title = f'{label_text(result)} · {label_text(short_sample)} · {label_text(entry["time"])}'
                    with st.expander(title, icon=":material/check_circle:" if entry["scores"] else ":material/error_outline:"):
                        st.text(sample)
                        st.caption(f'Source: {entry["source"]}')
                        if entry["scores"]:
                            for label, score in sorted(entry["scores"].items(), key=lambda item: item[1], reverse=True):
                                st.progress(float(score), text=f"{display_category(label)} · {score:.1%}")
                            st.caption("Model scores are not measured moisture percentages or calibrated certainty.")
                        elif entry["error"]:
                            st.write(entry["error"])
                with st.container(key="history-pagination"):
                    with st.container(key="history-pagination-meta"):
                        page_size_control, indicator, page_controls_column = st.columns([2, 3, 2], gap="small")
                        with page_size_control:
                            st.selectbox(
                                "Items per page",
                                options=HISTORY_PAGE_SIZE_OPTIONS,
                                format_func=lambda size: f"{size} items",
                                key="history_page_size",
                                on_change=reset_history_page,
                            )
                        with indicator:
                            first_item = page_start + 1
                            last_item = page_start + len(page_entries)
                            st.markdown(
                                f'<p class="history-page-indicator"><span>Showing {first_item}-{last_item} '
                                f'of {len(history)}</span><span class="history-page-divider" aria-hidden="true">·</span>'
                                f'<span>Page {current_page + 1} of {page_count}</span></p>',
                                unsafe_allow_html=True,
                            )
                        if page_count > 1:
                            with page_controls_column:
                                with st.container(key="history-page-controls"):
                                    page_controls = st.columns([1] + [0.4] * page_count + [1], gap="small")
                                    with page_controls[0]:
                                        st.button(
                                            "Previous",
                                            key="history-previous",
                                            icon=":material/chevron_left:",
                                            disabled=current_page == 0,
                                            on_click=set_history_page,
                                            args=(current_page - 1,),
                                            use_container_width=False,
                                        )
                                    for page_index in range(page_count):
                                        with page_controls[page_index + 1]:
                                            st.button(
                                                str(page_index + 1),
                                                key=f"history-page-{page_index + 1}",
                                                type="primary" if page_index == current_page else "secondary",
                                                help=f"Go to page {page_index + 1}",
                                                on_click=set_history_page,
                                                args=(page_index,),
                                                use_container_width=False,
                                            )
                                    with page_controls[-1]:
                                        st.button(
                                            "Next",
                                            key="history-next",
                                            icon=":material/chevron_right:",
                                            disabled=current_page == page_count - 1,
                                            on_click=set_history_page,
                                            args=(current_page + 1,),
                                            use_container_width=False,
                                        )
            else:
                st.markdown(
                    '<div class="logs-empty"><span class="empty-count" aria-hidden="true">00</span>'
                    '<h3>A fresh start for your samples.</h3>'
                    '<p>Analyze a photo from Scan to see your first assessment here.</p></div>',
                    unsafe_allow_html=True,
                )


def render_analytics():
    history = st.session_state["copra_history"]
    successful_entries = [entry for entry in history if entry.get("scores")]
    unsuccessful_count = len(history) - len(successful_entries)
    success_rate = len(successful_entries) / len(history) if history else 0

    category_counts = {}
    for entry in successful_entries:
        category = display_category(max(entry["scores"], key=entry["scores"].get))
        category_counts[category] = category_counts.get(category, 0) + 1

    source_counts = {}
    for entry in history:
        source = str(entry.get("source") or "Unknown")
        source_counts[source] = source_counts.get(source, 0) + 1

    today = datetime.now(timezone(timedelta(hours=8))).date()
    activity_days = [today - timedelta(days=offset) for offset in range(13, -1, -1)]
    activity_counts = {day: 0 for day in activity_days}
    unrecognized_timestamps = 0
    for entry in history:
        try:
            assessment_day = datetime.strptime(
                entry["time"], "%b %d, %Y · %I:%M:%S %p"
            ).date()
        except (KeyError, TypeError, ValueError):
            unrecognized_timestamps += 1
            continue
        if assessment_day in activity_counts:
            activity_counts[assessment_day] += 1

    def horizontal_bar_rows(items):
        scale = max((count for _, count in items), default=1)
        return "".join(
            '<div class="analytics-bar-row" role="listitem">'
            f'<span class="analytics-bar-label">{escape(label)}</span>'
            f'<span class="analytics-bar-track" aria-hidden="true">'
            f'<span style="width:{count / scale * 100:.1f}%"></span></span>'
            f'<strong class="analytics-bar-count">{count}</strong></div>'
            for label, count in items
        )

    max_daily_activity = max(activity_counts.values(), default=0)
    if max_daily_activity <= 5:
        chart_max = max(1, max_daily_activity)
    else:
        chart_max = ((max_daily_activity + 4) // 5) * 5

    chart_points = []
    point_marks = []
    date_labels = []
    activity_values = []
    for index, day in enumerate(activity_days):
        count = activity_counts[day]
        x = index / 13 * 100
        y = 100 - count / chart_max * 100
        chart_points.append(f"{x:.3f},{y:.3f}")
        point_class = "analytics-activity-point is-zero" if count == 0 else "analytics-activity-point"
        point_marks.append(
            f'<span class="{point_class}" style="left:{x:.3f}%;top:{y:.3f}%">'
            f'<span class="analytics-activity-count" aria-hidden="true">'
            f'{count if count else ""}</span></span>'
        )
        date_class = (
            "is-first" if index == 0
            else "is-middle" if index == 6
            else "is-last" if index == 13
            else ""
        )
        date_labels.append(
            f'<span class="{date_class}" style="left:{x:.3f}%">{day.strftime("%b %d")}</span>'
        )
        activity_values.append(f'{day.strftime("%b %d")}: {count}')

    with st.container(key="analytics-page"):
        with st.container(key="analytics-intro"):
            st.markdown('<p class="page-eyebrow">INSIGHTS</p>', unsafe_allow_html=True)
            st.title("Assessment analytics")
            st.markdown(
                '<p class="intro">Explore patterns across your latest saved assessments.</p>',
                unsafe_allow_html=True,
            )
        st.markdown(
            '<div class="analytics-summary" aria-label="Assessment overview">'
            f'<div><span>Attempts tracked</span><strong>{len(history)}</strong><small>Latest 50 saved</small></div>'
            f'<div><span>Successful</span><strong>{len(successful_entries)}</strong><small>Classified samples</small></div>'
            f'<div><span>Unsuccessful</span><strong>{unsuccessful_count}</strong><small>Could not be classified</small></div>'
            f'<div><span>Success rate</span><strong>{success_rate:.0%}</strong><small>Of tracked attempts</small></div>'
            '</div>',
            unsafe_allow_html=True,
        )

        with st.container(key="analytics-distributions"):
            category_column, source_column = st.columns([1.2, 1], gap="medium")
            with category_column:
                with st.container(key="analytics-category-card"):
                    st.markdown(
                        '<h2 class="analytics-card-title">Category distribution</h2>'
                        '<p class="analytics-card-note">Highest-scoring class for successful assessments.</p>',
                        unsafe_allow_html=True,
                    )
                    if category_counts:
                        categories = sorted(category_counts.items(), key=lambda item: item[1], reverse=True)
                        st.markdown(
                            '<div class="analytics-horizontal-bars" role="list" aria-label="Category counts">'
                            f'{horizontal_bar_rows(categories)}</div>',
                            unsafe_allow_html=True,
                        )
                    else:
                        st.caption("Completed assessments will appear here.")

            with source_column:
                with st.container(key="analytics-source-card"):
                    st.markdown(
                        '<h2 class="analytics-card-title">Assessment source</h2>'
                        '<p class="analytics-card-note">How samples were added.</p>',
                        unsafe_allow_html=True,
                    )
                    if source_counts:
                        sources = sorted(source_counts.items(), key=lambda item: item[1], reverse=True)
                        st.markdown(
                            '<div class="analytics-horizontal-bars" role="list" aria-label="Assessment source counts">'
                            f'{horizontal_bar_rows(sources)}</div>',
                            unsafe_allow_html=True,
                        )
                    else:
                        st.caption("Assessment sources will appear here.")

        with st.container(key="analytics-activity-card"):
            st.markdown(
                '<h2 class="analytics-card-title">Daily activity</h2>'
                f'<p class="analytics-card-note">Assessments per day · '
                f'{activity_days[0].strftime("%b %d")}–{activity_days[-1].strftime("%b %d")} · Manila time.</p>',
                unsafe_allow_html=True,
            )
            if history:
                st.markdown(
                    '<div class="analytics-activity-chart" role="img" '
                    f'aria-label="{escape(", ".join(activity_values))}">'
                    '<div class="analytics-activity-y-axis" aria-hidden="true">'
                    f'<span>{chart_max}</span><span>{chart_max / 2:g}</span><span>0</span></div>'
                    '<div class="analytics-activity-body">'
                    '<div class="analytics-activity-plot" aria-hidden="true">'
                    '<div class="analytics-activity-grid"></div>'
                    '<svg class="analytics-activity-line" viewBox="0 0 100 100" preserveAspectRatio="none">'
                    f'<polyline points="{ " ".join(chart_points) }"></polyline></svg>'
                    f'{"".join(point_marks)}</div>'
                    f'<div class="analytics-activity-dates" aria-hidden="true">{"".join(date_labels)}</div>'
                    '</div></div>',
                    unsafe_allow_html=True,
                )
            else:
                st.caption("Assessments will appear here once they are saved.")
            if unrecognized_timestamps:
                st.caption(
                    f"{unrecognized_timestamps} record(s) with unrecognized timestamps are excluded from this chart."
                )


assessment_page = st.Page(render_assessment, title="Assessment", icon=":material/add_a_photo:", default=True)
logs_page = st.Page(render_logs, title="Logs", icon=":material/history:", url_path="logs")
analytics_page = st.Page(render_analytics, title="Analytics", icon=":material/analytics:", url_path="analytics")
navigation = st.navigation([assessment_page, logs_page, analytics_page], position="hidden")

with st.container(key="brand-header"):
    brand, appearance, scan, analytics, logs = st.columns([4, 0.2, 0.6, 0.8, 0.6], gap="small")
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
        scan_nav_key = (
            "nav-scan-current"
            if navigation.url_path == assessment_page.url_path
            else "nav-scan-link"
        )
        with st.container(key=scan_nav_key):
            st.page_link(
                assessment_page, label="Scan", icon=":material/add_a_photo:",
                disabled=st.session_state["copra_busy"],
            )
    with analytics:
        analytics_nav_key = (
            "nav-analytics-current"
            if navigation.url_path == analytics_page.url_path
            else "nav-analytics-link"
        )
        with st.container(key=analytics_nav_key):
            st.page_link(
                analytics_page, label="Analytics", icon=":material/analytics:",
                disabled=st.session_state["copra_busy"],
            )
    with logs:
        logs_nav_key = (
            "nav-logs-current"
            if navigation.url_path == logs_page.url_path
            else "nav-logs-link"
        )
        with st.container(key=logs_nav_key):
            st.page_link(
                logs_page, label="Logs", icon=":material/history:",
                disabled=st.session_state["copra_busy"],
            )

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
    '<footer class="footer" aria-label="Assessment and data information">'
    '<div class="footer-item"><span class="footer-label">RESEARCH USE</span>'
    '<p>Visual categories support review; they are not moisture measurements.</p></div>'
    '<div class="footer-item"><span class="footer-label">LOCAL DATA</span>'
    '<p>Assessment history stays on this computer and is shared between app sessions. '
    'Photos are not saved. Clear history to remove saved logs.</p></div>'
    '</footer>',
    unsafe_allow_html=True,
)
