"""Session-only assessment state, independent of Streamlit and image decoding."""

from collections.abc import MutableMapping
from hashlib import sha256
from typing import Any


def initialize_state(state: MutableMapping[str, Any]) -> None:
    """Add assessment defaults without replacing an existing session."""
    state.setdefault("copra_source", None)
    state.setdefault("copra_capture_generation", 0)
    state.setdefault("copra_photo_identity", None)
    state.setdefault("copra_scores", None)
    state.setdefault("copra_error", None)


def clear_photo(state: MutableMapping[str, Any]) -> None:
    """Reset assessment and rotate the capture widget key; retain preferences."""
    initialize_state(state)
    state["copra_capture_generation"] += 1
    state["copra_photo_identity"] = None
    state["copra_scores"] = None
    state["copra_error"] = None


def change_source(state: MutableMapping[str, Any], source: str) -> bool:
    """Forget the previous capture when switching between upload and camera."""
    initialize_state(state)
    if source == state["copra_source"]:
        return False
    clear_photo(state)
    state["copra_source"] = source
    return True


def sync_photo(
    state: MutableMapping[str, Any], source: str, data: bytes | None
) -> bool:
    """Invalidate stale results before decoding newly supplied photo bytes.

    The identity uses content rather than filenames. Unrelated reruns, including
    theme changes, preserve scores and errors for the same source and photo.
    Removing the capture (``None``) clears its assessment as well.
    """
    source_changed = change_source(state, source)
    identity = None if data is None else (source, sha256(data).hexdigest())
    if identity == state["copra_photo_identity"]:
        return source_changed
    state["copra_photo_identity"] = identity
    state["copra_scores"] = None
    state["copra_error"] = None
    return True
