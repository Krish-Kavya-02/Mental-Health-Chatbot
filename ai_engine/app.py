from __future__ import annotations

import html as html_lib
import os
import socket
import sys
import time
import webbrowser
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import streamlit as st
from dotenv import load_dotenv

# Ensure the repository root is importable whether Streamlit is launched from
# the repository root or directly from the ai_engine folder.
APP_DIR = Path(__file__).resolve().parent
REPO_ROOT = APP_DIR.parent
for path in (REPO_ROOT, APP_DIR):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from ai_engine import rag_pipeline as _rag  # noqa: E402
from ai_engine import ui_theme as _mm_ui  # noqa: E402
from ai_engine.chat.consent import ConsentStore  # noqa: E402
from ai_engine.icons import icon as lucide_icon  # noqa: E402
from ai_engine.llm.oauth import ChatGPTOAuthClient, OAuthError  # noqa: E402
from ai_engine.llm.config import LLMConfig  # noqa: E402
from ai_engine.video_chat import (  # noqa: E402
    ConsentState,
    VideoChatService,
)
from ai_engine.video_chat.streamlit_ui import (  # noqa: E402
    STREAMLIT_WEBRTC_AVAILABLE,
    latest_visual,
    render_media_stream,
    transcribe_latest_audio,
)
from ai_engine.life_map import LifeMapService  # noqa: E402
from ai_engine.personalization.safety import is_crisis_message  # noqa: E402
from ai_engine.life_map.ui import render_life_map_page  # noqa: E402
from ai_engine.chat_page import render_chat_page, render_chat_settings, _oauth_client, _new_conversation as reset_chat_session  # noqa: E402
from ai_engine.settings_page import render_settings_workspace  # noqa: E402
from ai_engine.chat.groq_settings import render_groq_settings  # noqa: E402
from ai_engine.home_page import render_home_page  # noqa: E402
from ai_engine.twin_page import render_twin_page  # noqa: E402
from ai_engine.insights_page import render_insights_page  # noqa: E402
from ai_engine.journal_page import render_journal_page  # noqa: E402
from ai_engine.personalization.runtime import open_local_engine  # noqa: E402
from ai_engine.navigation import PRIMARY_NAVIGATION  # noqa: E402

create_rag_pipeline = _rag.create_rag_pipeline


def _fallback_casual_opener(text: Any) -> bool:
    blob = str(text or "").strip().lower().strip(" !?.,")
    return blob in {
        "hi", "hii", "hello", "hey", "hey there", "hi there",
        "good morning", "good afternoon", "good evening",
        "thanks", "thank you", "ok", "okay", "bye",
    }


is_casual_opener = getattr(_rag, "is_casual_opener", _fallback_casual_opener)

inject_css = _mm_ui.inject_css
emit_html = getattr(_mm_ui, "emit_html", lambda m: st.markdown(m, unsafe_allow_html=True))
render_empty_chat = _mm_ui.render_empty_chat
render_sidebar_brand = getattr(_mm_ui, "render_sidebar_brand", _mm_ui.render_hero)
render_navbar = getattr(_mm_ui, "render_navbar", None)
render_privacy_badge = getattr(_mm_ui, "render_privacy_badge", lambda: None)
render_center_header = getattr(_mm_ui, "render_center_header", _mm_ui.render_hero)
render_thread = getattr(_mm_ui, "render_thread", None)
message_html = getattr(_mm_ui, "message_html", None)
grounding_card_html = getattr(_mm_ui, "grounding_card_html", lambda: "")
clock_label = getattr(_mm_ui, "clock_label", lambda: "")

load_dotenv(APP_DIR / ".env")

_CONSENT_STORE = ConsentStore(APP_DIR / "data" / "consent.json")

ChatTurn = Tuple[str, str]
AskFn = Callable[..., Dict[str, Any]]

try:
    from ai_engine.personalization.engine import AdaptiveInterventionEngine
    from ai_engine.personalization.mood import estimate_mood
    from ai_engine.personalization.twin_ui import (
        render_journey_page,
        render_resources_page,
        render_settings_page,
        render_twin_panel,
        render_working_page,
    )

    PERSONALIZATION_AVAILABLE = True
except Exception:  # pragma: no cover
    AdaptiveInterventionEngine = None  # type: ignore[assignment,misc]
    render_twin_panel = None  # type: ignore[assignment]
    render_journey_page = None  # type: ignore[assignment]
    render_resources_page = None  # type: ignore[assignment]
    render_settings_page = None  # type: ignore[assignment]
    render_working_page = None  # type: ignore[assignment]
    PERSONALIZATION_AVAILABLE = False

    def estimate_mood(text: str) -> float:  # type: ignore[misc]
        return 0.0

NAV_OPTIONS = [label for label, _slug, _icon in PRIMARY_NAVIGATION]
NAV_SLUGS = {
    **{label: slug for label, slug, _icon in PRIMARY_NAVIGATION},
    # Compatibility slugs retained for existing bookmarked routes.
    "What's Working For You?": "working",
    "Your Journey": "journey",
    "Resources": "resources",
    "Life Map": "life-map",
}


def _nav_label_from_slug(slug: Optional[str]) -> Optional[str]:
    if slug is None:
        return None
    raw = str(slug).strip()
    if raw in NAV_SLUGS:
        return {"What's Working For You?": "Insights", "Life Map": "Journal"}.get(raw, raw)
    key = raw.lower()
    for label, value in NAV_SLUGS.items():
        if value == key:
            return {"What's Working For You?": "Insights", "Life Map": "Journal"}.get(label, label)
    return None


def _query_nav_slug() -> Optional[str]:
    try:
        val = st.query_params.get("nav")
    except Exception:
        return None
    if isinstance(val, (list, tuple)):
        val = val[0] if val else None
    if val is None:
        return None
    text = str(val).strip()
    return text or None


def _sync_nav() -> str:
    next_nav = st.session_state.pop("nav_next", None)
    if next_nav in NAV_SLUGS:
        next_nav = _nav_label_from_slug(next_nav) or next_nav
        st.session_state.nav = next_nav
        slug = NAV_SLUGS[next_nav]
        try:
            if _query_nav_slug() != slug:
                st.query_params["nav"] = slug
        except Exception:
            pass
    else:
        qp_label = _nav_label_from_slug(_query_nav_slug())
        if qp_label:
            st.session_state.nav = qp_label
    if st.session_state.get("nav") not in NAV_SLUGS:
        st.session_state.nav = "Chat"
    return str(st.session_state.nav)


def _history_pairs(history: Sequence[Any]) -> List[ChatTurn]:
    pairs: List[ChatTurn] = []
    for entry in history:
        if isinstance(entry, (tuple, list)) and len(entry) == 2:
            pairs.append((str(entry[0]), str(entry[1])))
    return pairs


def _call_rag(
    ask_fn: AskFn,
    question: str,
    history: Sequence[ChatTurn],
    strategy_instruction: Optional[str],
    retrieval_bundle: Any = None,
    life_context: Optional[Dict[str, Any]] = None,
    cloud_consent: bool = False,
) -> Dict[str, Any]:
    """Call RAG; ignore unknown kwargs so an older pipeline still works."""
    try:
        return ask_fn(
            question,
            history,
            strategy_instruction=strategy_instruction,
            retrieval_bundle=retrieval_bundle,
            life_context=life_context,
            cloud_consent=cloud_consent,
        )
    except TypeError:
        try:
            return ask_fn(
                question,
                history,
                strategy_instruction=strategy_instruction,
                life_context=life_context,
                cloud_consent=cloud_consent,
            )
        except TypeError:
            return ask_fn(question, history)


def _stamp() -> str:
    try:
        return str(clock_label())
    except Exception:
        return ""


def _clear_conversation(engine) -> None:
    # Settings must clear the current Chat, not only the retired chat_history.
    reset_chat_session()
    st.session_state.chat_history = []
    st.session_state.response_explanations = []
    st.session_state.mood_log = []
    st.session_state.feedback = {}
    st.session_state.chat_times = []
    st.session_state.show_grounding = False
    st.session_state.video_turns = []
    st.session_state.video_session_active = False
    st.session_state.video_caption_input = ""
    st.session_state.video_feelings_input = ""
    st.session_state.pop("nav_next", None)
    video_service = st.session_state.get("video_service")
    if video_service is not None:
        try:
            video_service.stop()
            video_service.session.consent.revoke()
        except Exception:
            pass
    if engine is not None:
        try:
            engine.abandon_pending()
        except Exception:
            pass


_PAGE_ICON = APP_DIR / "assets" / "leaf.svg"
st.set_page_config(
    page_title="MindMate",
    page_icon=str(_PAGE_ICON) if _PAGE_ICON.exists() else None,
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_css()
video_boot = None
if str(st.query_params.get("nav") or "").lower() == "video-chat":
    video_boot = st.empty()
    video_boot.markdown('<div class="mm-video-boot"><strong>MindMate</strong><p>Opening your private Video Chat…</p><small>Camera and microphone stay off until you choose to start.</small></div>', unsafe_allow_html=True)

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "response_explanations" not in st.session_state:
    st.session_state.response_explanations = []
if "mood_log" not in st.session_state:
    st.session_state.mood_log = []
if "feedback" not in st.session_state:
    st.session_state.feedback = {}
if "chat_times" not in st.session_state:
    st.session_state.chat_times = []
if "nav" not in st.session_state:
    st.session_state.nav = "Chat"
if "show_grounding" not in st.session_state:
    st.session_state.show_grounding = False
if "video_session_active" not in st.session_state:
    st.session_state.video_session_active = False
if "video_consent" not in st.session_state:
    st.session_state.video_consent = False
if "video_camera_enabled" not in st.session_state:
    st.session_state.video_camera_enabled = True
if "video_muted" not in st.session_state:
    st.session_state.video_muted = False
if "video_tts_enabled" not in st.session_state:
    st.session_state.video_tts_enabled = False
if "video_turns" not in st.session_state:
    st.session_state.video_turns = []
if "video_caption_input" not in st.session_state:
    st.session_state.video_caption_input = ""
if "cloud_ai_consent" not in st.session_state:
    try:
        st.session_state.cloud_ai_consent = bool(_CONSENT_STORE.get("local").cloud_ai)
    except Exception:
        st.session_state.cloud_ai_consent = False
if "cloud_ai_consent_saved" not in st.session_state:
    st.session_state.cloud_ai_consent_saved = bool(st.session_state.cloud_ai_consent)
nav = _sync_nav()


@st.cache_resource(show_spinner="Mira is getting ready…")
def get_chain() -> AskFn:
    return create_rag_pipeline()


@st.cache_resource(show_spinner=False)
def get_engine():
    if not PERSONALIZATION_AVAILABLE:
        return None
    try:
        return open_local_engine(async_updates=True)
    except Exception:
        return None


@st.cache_resource(show_spinner=False)
def get_life_map():
    try:
        # Keep Life Map in its own SQLite file so a legacy/corrupt
        # personalization database cannot prevent the existing chat/Twin from
        # starting or make memory consent fail closed.
        return LifeMapService(str(APP_DIR / "data" / "life_map.db"), user_id="local")
    except Exception:
        return None


def get_llm_oauth():
    # The chat Connect dialog and Settings must share the same pending OAuth
    # transaction, credential backend, and current session client.
    return _oauth_client(create=True)


def _cloud_ai_enabled() -> bool:
    return bool(st.session_state.get("cloud_ai_consent", False))


def _persist_cloud_ai_consent(enabled: bool) -> None:
    value = bool(enabled)
    if bool(st.session_state.get("cloud_ai_consent_saved", False)) == value:
        return
    try:
        _CONSENT_STORE.update("local", cloud_ai=value)
    except Exception:
        pass
    st.session_state.cloud_ai_consent_saved = value


def _free_loopback_port() -> int:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])
    finally:
        sock.close()


def _connect_chatgpt() -> None:
    oauth = get_llm_oauth()
    if oauth is None:
        st.error("ChatGPT connection storage is unavailable on this device.")
        return
    try:
        attempt = oauth.begin_authorization(callback_port=_free_loopback_port())
        oauth.start_callback_listener(attempt)
        webbrowser.open(attempt.authorization_url, new=2)
        st.session_state.cloud_ai_consent = True
        st.session_state.cloud_ai_consent_saved = False
        _persist_cloud_ai_consent(True)
        st.session_state.llm_connect_started = True
        st.info("A browser window opened for ChatGPT sign-in. Return here after you finish.")
    except Exception as exc:
        # Do not expose the authorization URL, token, or transport payload.
        st.error(f"MindMate could not start ChatGPT sign-in: {type(exc).__name__}.")


def _disconnect_chatgpt() -> None:
    oauth = get_llm_oauth()
    if oauth is None:
        return
    try:
        result = oauth.disconnect()
        st.session_state.cloud_ai_consent = False
        st.session_state.cloud_ai_consent_saved = False
        _persist_cloud_ai_consent(False)
        if result.get("revocation_confirmed", False):
            st.success("ChatGPT is disconnected from MindMate.")
        else:
            st.warning("MindMate cleared the local ChatGPT session; remote revocation was not confirmed.")
    except Exception:
        st.error("MindMate could not complete the disconnect request.")


def _render_ai_provider_panel(*, compact: bool = False, slot: str = "main", as_expander: bool = True) -> None:
    oauth = get_llm_oauth()
    status: Dict[str, Any] = {}
    if oauth is not None:
        try:
            status = oauth.status()
        except Exception:
            status = {}
    connected = bool(status.get("connected"))
    plan_access = bool(status.get("plan_access"))
    title = "AI Provider" if compact else "AI Provider settings"
    from contextlib import nullcontext
    frame = st.expander(title, expanded=not compact) if as_expander else nullcontext()
    with frame:
        reply_prefs = LLMConfig.from_env().provider_settings("chatgpt_oauth")
        st.caption(f"Chat model preference: {reply_prefs.model or 'account auto-selection'} · reasoning effort: {reply_prefs.reasoning_effort or 'provider default'}")
        consent_key = f"cloud_ai_consent_{slot}"
        current = st.checkbox(
            "Use a cloud AI provider for replies",
            value=_cloud_ai_enabled(),
            key=consent_key,
            help="When enabled, minimized conversation text is sent to the selected provider. Crisis turns never use a cloud model.",
        )
        st.session_state.cloud_ai_consent = bool(current)
        _persist_cloud_ai_consent(current)
        st.session_state.mm_consent_state = _CONSENT_STORE.get("local")
        st.caption(
            "MindMate sends only the current message, a short rolling summary, small retrieved snippets, "
            "and minimal personalization when cloud replies are enabled. Raw audio, video, Twin logs, and local IDs stay on this device."
        )
        if connected and plan_access:
            st.success("Using ChatGPT plan")
            account = status.get("account") or {}
            label = account.get("email") or account.get("name") or "Connected ChatGPT account"
            st.caption(str(label))
            st.link_button("Manage usage", "https://chatgpt.com/settings/usage")
            if st.button("Disconnect ChatGPT", key=f"llm_disconnect_{slot}"):
                _disconnect_chatgpt()
                st.rerun()
        else:
            if connected and not plan_access:
                st.warning("ChatGPT is signed in, but plan use was not granted. Connect again with plan use enabled or choose an API-key provider.")
            if st.button("Continue with ChatGPT", type="primary", key=f"llm_connect_{slot}"):
                _connect_chatgpt()
        st.markdown("**Fallback order**  ")
        st.caption("ChatGPT plan → configured OpenAI-compatible provider → calm offline response")
        st.caption("Provider API keys are accepted only by this local backend and are never returned to browser code or logs.")
        api_key = st.text_input(
            "OpenAI-compatible API key (optional)",
            type="password",
            key=f"openai_key_{slot}",
            help="For Groq, OpenAI, OpenRouter, or another compatible endpoint. Stored server-side only.",
        )
        base_url = st.text_input(
            "OpenAI-compatible base URL",
            value=os.getenv("LLM_OPENAI_COMPATIBLE_BASE_URL", "https://api.openai.com/v1"),
            key=f"openai_base_{slot}",
        )
        if st.button("Save API-key provider", key=f"llm_save_key_{slot}"):
            if oauth is None:
                st.error("Provider storage is unavailable.")
            else:
                try:
                    oauth.storage.set_provider_secret("openai_compatible", api_key.strip() or None)
                    os.environ["LLM_OPENAI_COMPATIBLE_BASE_URL"] = base_url.strip()
                    st.success("The API-key provider was saved on this device.")
                except Exception:
                    st.error("The API-key provider could not be saved.")


def _pipeline_error_message(exc: BaseException) -> str:
    """Turn startup failures into an actionable, non-technical UI message."""
    detail = str(exc).strip()
    lowered = detail.lower()
    if (
        "connection refused" in lowered
        or "no working" in lowered
        or "invalid argument" in lowered
        or "winerror" in lowered
        or "socket" in lowered
    ):
        return (
            "MindMate is ready, but its connected response provider could not be reached. "
            "Check the provider connection in Settings, then press Rerun. Your "
            "local safety checks, notes, and offline grounding content are still available."
        )
    if detail:
        return f"MindMate could not load its language model: {detail}"
    return "MindMate could not load its language model. Check the setup and reload this page."


try:
    ask_with_followups = get_chain()
    pipeline_error = ""
except Exception as exc:
    ask_with_followups = None
    pipeline_error = _pipeline_error_message(exc)

engine = get_engine()
life_map = get_life_map()


def _video_twin_fn(text: str, **kwargs: Any) -> Any:
    """Adapt the existing engine's begin-turn API to VideoChatService."""
    if engine is None:
        return None
    try:
        if life_map is not None:
            life_map.set_cloud_ai_consent(_cloud_ai_enabled())
            life_map.ingest_message(text, mood_score=float(estimate_mood(text)), is_crisis=is_crisis_message(text))
        return engine.begin_turn(
            text,
            retrieval_hint=kwargs.get("retrieval_hint"),
            life_context=life_map.context() if life_map is not None else None,
        )
    except TypeError:
        return engine.begin_turn(text)


def _video_rag_fn(
    question: str,
    history: Sequence[ChatTurn],
    **kwargs: Any,
) -> Dict[str, Any]:
    """Route non-crisis video turns through the same RAG callable as text chat."""
    if ask_with_followups is None:
        return {
            "reply": pipeline_error or _pipeline_error_message(RuntimeError("RAG pipeline unavailable"))
        }
    return _call_rag(
        ask_with_followups,
        question,
        history,
        kwargs.get("strategy_instruction"),
        retrieval_bundle=kwargs.get("retrieval_bundle"),
        life_context=life_map.context() if life_map is not None else None,
        cloud_consent=_cloud_ai_enabled(),
    )


def _video_service() -> VideoChatService:
    """Create one short-lived, consent-bound service for this browser session."""
    service = st.session_state.get("video_service")
    if service is not None:
        return service

    # Retained legacy text form must not load local speech models. Active
    # Video Chat uses the separately consented Groq-only realtime transport.
    consent = ConsentState(raw_media_storage=False, transcript_storage=False)
    service = VideoChatService(
        consent=consent,
        transcription=None,
        twin_fn=_video_twin_fn if engine is not None else None,
        twin_complete_fn=(engine.complete_turn if engine is not None else None),
        rag_fn=_video_rag_fn,
    )
    st.session_state.video_service = service
    return service


def _video_frame_rate() -> float:
    """Read a safe local-only visual sampling rate from configuration."""
    try:
        return max(0.1, min(10.0, float(os.getenv("MINDMATE_VIDEO_FRAME_RATE", "2"))))
    except (TypeError, ValueError):
        return 2.0


def _start_video_session(service: VideoChatService) -> None:
    if not st.session_state.video_consent:
        return
    service.session.consent.grant()
    service.start()
    st.session_state.video_session_active = True


def _end_video_session(service: VideoChatService) -> None:
    service.stop()
    service.session.consent.revoke()
    st.session_state.video_session_active = False


if nav != "Video Chat":
    with st.sidebar:
        render_sidebar_brand()
        if render_navbar is not None:
            render_navbar(NAV_OPTIONS, nav, NAV_SLUGS)
        render_privacy_badge()

if pipeline_error and nav != "Video Chat":
    st.warning(pipeline_error)


def _apply_feedback(assistant_idx: int, helpful: bool) -> None:
    prior = st.session_state.feedback.get(assistant_idx)
    if prior:
        return
    st.session_state.feedback[assistant_idx] = "up" if helpful else "down"
    explanations = st.session_state.response_explanations
    if assistant_idx < len(explanations):
        strategy = explanations[assistant_idx].get("strategy")
        if engine is not None and strategy:
            try:
                engine.apply_feedback(str(strategy), helpful)
            except Exception:
                pass
    st.rerun()


def _time_at(index: int) -> str:
    times = st.session_state.get("chat_times") or []
    if index < len(times) and times[index]:
        return str(times[index])
    return _stamp()


def _message_markup(
    role: str,
    message: str,
    stamp: str,
    latency: Any = None,
) -> str:
    """Render a chat bubble; tolerate older message_html() without latency."""
    fn = getattr(_mm_ui, "message_html", None)
    if fn is None:
        fn = message_html
    if fn is None:
        return ""
    try:
        return str(fn(role, message, stamp, latency=latency))
    except TypeError:
        return str(fn(role, message, stamp))


def _render_live_thread() -> None:
    turns = _history_pairs(st.session_state.chat_history)
    if not turns:
        render_empty_chat()
        return
    explanations = st.session_state.response_explanations
    assistant_i = 0
    last_assistant = sum(1 for role, _ in turns if role != "user") - 1
    for idx, (role, message) in enumerate(turns):
        is_user = role == "user"
        stamp = _time_at(idx)
        meta: Dict[str, Any] = {}
        if (not is_user) and assistant_i < len(explanations):
            raw_meta = explanations[assistant_i]
            if isinstance(raw_meta, dict):
                meta = raw_meta
        latency = meta.get("response_time") if not is_user else None
        bubble = _message_markup(
            "user" if is_user else "assistant",
            message,
            stamp,
            latency,
        )
        if bubble:
            emit_html(bubble)
        else:
            avatar = str(APP_DIR / "assets" / "leaf.svg")
            with st.chat_message("user" if is_user else "assistant", avatar=avatar):
                st.markdown(html_lib.escape(message) if is_user else message)
                if latency is not None:
                    st.caption(f"Replied in {latency}s")
        if is_user:
            continue
        strategy = str(meta.get("strategy") or "")
        already = st.session_state.feedback.get(assistant_i)
        if (
            assistant_i == last_assistant
            and strategy == "grounding"
            and not meta.get("is_crisis")
        ):
            _t1, _t2 = st.columns([3.55, 1.2])
            with _t1:
                emit_html('<div class="mm-try-anchor"></div>' + grounding_card_html())
            with _t2:
                if st.button("Try it →", key=f"ground_try_{assistant_i}"):
                    st.session_state.show_grounding = True
            if st.session_state.show_grounding:
                emit_html(
                    '<div class="mm-breathe">Breathe in for 4 · hold for 4 · out for 6. '
                    "Feel your feet on the floor. You can stop whenever you like.</div>"
                )
        b1, b2, b3, b4, _sp = st.columns([0.55, 0.55, 0.55, 0.55, 5.2])
        with b1:
            emit_html('<div class="mm-actions-anchor"></div>')
            if st.button("Helpful", key=f"fb_up_{assistant_i}", disabled=bool(already), help="This reply was helpful"):
                _apply_feedback(assistant_i, True)
        with b2:
            if st.button("Not helpful", key=f"fb_down_{assistant_i}", disabled=bool(already), help="This reply was not helpful"):
                _apply_feedback(assistant_i, False)
        with b3:
            if st.button("Copy", key=f"fb_copy_{assistant_i}", help="Keep this reply on screen"):
                st.toast("Reply kept on this screen — copy is local-only.")
        with b4:
            if st.button("More", key=f"fb_more_{assistant_i}", help="More actions"):
                st.toast("More actions stay hidden to keep this space calm.")
        assistant_i += 1


def _handle_user_message(user_input: str) -> None:
    st.session_state.chat_history.append(("user", user_input))
    st.session_state.chat_times.append(_stamp())
    try:
        if engine is not None and hasattr(engine, "log_user_mood"):
            mood_score = float(engine.log_user_mood(user_input))
        else:
            mood_score = float(estimate_mood(user_input))
        st.session_state.mood_log.append(mood_score)
    except Exception:
        try:
            st.session_state.mood_log.append(float(estimate_mood(user_input)))
        except Exception:
            st.session_state.mood_log.append(0.0)
    life_result: Dict[str, Any] = {}
    life_context: Optional[Dict[str, Any]] = None
    if life_map is not None:
        try:
            life_map.set_cloud_ai_consent(_cloud_ai_enabled())
            life_result = life_map.ingest_message(
                user_input,
                mood_score=st.session_state.mood_log[-1] if st.session_state.mood_log else None,
                is_crisis=bool(is_crisis_message(user_input)),
            )
            life_context = life_result.get("context") or life_map.context()
        except Exception:
            life_context = None
    history = _history_pairs(st.session_state.chat_history)

    decision = None
    casual = is_casual_opener(user_input)
    retrieval_bundle = None
    retrieve_fn = getattr(ask_with_followups, "retrieve", None)
    if (not casual) and retrieve_fn is not None:
        try:
            retrieval_bundle = retrieve_fn(user_input, history)
        except Exception:
            retrieval_bundle = None
    hint = getattr(retrieval_bundle, "strategy_hint", None) if retrieval_bundle else None
    if engine is not None and not casual:
        try:
            decision = engine.begin_turn(user_input, retrieval_hint=hint, life_context=life_context)
        except TypeError:
            try:
                decision = engine.begin_turn(user_input)
            except Exception:
                decision = None
        except Exception:
            decision = None

    response: Dict[str, Any] = {}
    with st.spinner("MindMate is composing a thoughtful reply…"):
        start_time = time.time()
        answer = ""
        used_safety = bool(decision and decision.is_crisis)

        if used_safety:
            safety_text = ""
            if decision is not None:
                safety_text = str((decision.extra or {}).get("safety_reply") or "")
            if not safety_text and engine is not None:
                safety_text = str(engine.safety_reply)
            answer = safety_text or (
                "If you are in crisis, please contact local emergency services "
                "or call/text 988 in the United States."
            )
        else:
            instruction = None
            if decision is not None and not decision.bypassed:
                instruction = decision.instruction or None
            if ask_with_followups is None:
                response = {
                    "reply": pipeline_error or _pipeline_error_message(
                        RuntimeError("RAG pipeline unavailable")
                    )
                }
            else:
                try:
                    response = _call_rag(
                        ask_with_followups,
                        user_input,
                        history,
                        instruction,
                        retrieval_bundle=retrieval_bundle,
                        life_context=life_context,
                        cloud_consent=_cloud_ai_enabled(),
                    )
                except Exception as exc:
                    response = {
                        "reply": (
                            "Sorry, something went wrong while generating a reply. "
                            f"Details: {exc}"
                        )
                    }
            if isinstance(response, dict):
                answer = str(response.get("reply") or "").strip()
            if not answer:
                answer = "Sorry, something went wrong."

        elapsed_time = round(time.time() - start_time, 2)

    meta = None
    if decision is not None:
        try:
            meta = decision.to_meta()
        except Exception:
            meta = None
    if meta is None:
        meta = {
            "strategy": None,
            "strategy_label": "Default",
            "is_crisis": used_safety,
            "bypassed": True,
        }
    meta["response_time"] = elapsed_time
    if isinstance(response, dict):
        meta["retrieval"] = response.get("retrieval") or []
        meta["used_dataset"] = bool(response.get("used_dataset"))
        meta["emotion"] = response.get("emotion")
        meta["intent"] = response.get("intent")
    if engine is not None and hasattr(engine, "validate_response"):
        validation = engine.validate_response(answer, decision)
        if validation:
            meta["twin_validation"] = validation
    st.session_state.response_explanations.append(meta)

    if (
        engine is not None
        and decision is not None
        and not used_safety
        and ask_with_followups is not None
    ):
        if answer and not answer.startswith("Sorry, something went wrong"):
            try:
                engine.complete_turn(decision)
            except Exception:
                pass

    st.session_state.chat_history.append(("assistant", answer))
    st.session_state.chat_times.append(_stamp())
    print(f"Model response time: {elapsed_time} sec")
    st.rerun()


def _render_rail(show_reset: bool = False) -> None:
    if render_twin_panel is not None:
        render_twin_panel(
            engine,
            st.session_state.response_explanations,
            mood_log=st.session_state.mood_log,
            show_reset=show_reset,
        )
    else:
        st.caption("Personalization is offline.")


def _render_composer() -> None:
    """In-panel glass composer matching the MindMate mock."""
    with st.form("mm_composer", clear_on_submit=True, border=False):
        msg = st.text_area(
            "Message",
            placeholder="What's going on? I'm listening...",
            label_visibility="collapsed",
            height=78,
        )
        c_plus, c_web, _gap, c_mic, c_send = st.columns([0.85, 0.85, 5.1, 0.85, 1.05])
        with c_plus:
            plus = st.form_submit_button(
                "Add",
                icon=":material/add:",
                key="mm_composer_plus",
                help="Attachments stay off in this local app",
            )
        with c_web:
            web = st.form_submit_button(
                "Resources",
                icon=":material/public:",
                key="mm_composer_web",
                help="Open resources",
            )
        with c_mic:
            mic = st.form_submit_button(
                "Voice",
                icon=":material/mic:",
                key="mm_composer_mic",
                help="Voice is not available yet",
            )
        with c_send:
            send = st.form_submit_button(
                "Send",
                icon=":material/send:",
                key="mm_composer_send",
                help="Send message",
            )
    st.markdown(
        '<p class="mm-lock">'
        f'{lucide_icon("lock", size=13)} '
        "Your conversations are private and stored locally on your device.</p>",
        unsafe_allow_html=True,
    )
    if send and (msg or "").strip():
        _handle_user_message(msg.strip())
    elif plus:
        st.toast("Type anything in the box — attachments stay off in this local app.")
    elif web:
        st.session_state.nav_next = "Resources"
        st.rerun()
    elif mic:
        st.toast("Voice isn’t available here yet. Typing works the same.")


def _video_history_pairs() -> List[ChatTurn]:
    return [
        (str(turn.get("transcript", "")), str(turn.get("reply", "")))
        for turn in st.session_state.get("video_turns", [])
        if isinstance(turn, dict) and turn.get("transcript")
    ]


def _render_video_transcript() -> None:
    turns = st.session_state.get("video_turns", [])
    if not turns:
        st.info(
            "Your derived transcript and replies will appear here after the first turn. "
            "Nothing is saved outside this session."
        )
        return
    st.markdown("#### Live transcript")
    for idx, turn in enumerate(turns):
        if not isinstance(turn, dict):
            continue
        with st.chat_message("user"):
            st.caption(f"Caption {idx + 1}")
            st.write(str(turn.get("transcript", "")))
            feelings = str(turn.get("feelings", "")).strip()
            if feelings:
                st.caption(f"Reported feelings: {feelings}")
        with st.chat_message("assistant"):
            st.write(str(turn.get("reply", "")))
            if turn.get("crisis_gated"):
                st.caption("Safety response · personalization and retrieval were bypassed")
            elif turn.get("speech_available"):
                st.caption("Read aloud locally")


def _render_video_chat() -> None:
    """Integrated real-time Video Chat; keeps ordinary Chat settings separate."""
    from ai_engine.video_chat.ui import render_video_page
    render_video_page(engine=engine)
    if video_boot is not None:
        video_boot.empty()


def _render_legacy_video_chat() -> None:
    """Archived compatibility UI; not used by navigation (see source archive)."""
    service = _video_service()
    st.markdown(
        '<div class="mm-card" aria-labelledby="mm-video-title">'
        '<div class="mm-card-top"><h3 id="mm-video-title">Video Chat</h3>'
        '<span class="mm-card-link">Optional</span></div>'
        '<p class="hint">A private, optional camera-and-microphone check-in. '
        "MindMate uses your words first; visual cues are transient and non-diagnostic.</p></div>",
        unsafe_allow_html=True,
    )
    with st.expander("More · AI Provider", expanded=False):
        _render_ai_provider_panel(compact=True, slot="video")

    consent = st.checkbox(
        "I consent to MindMate processing my camera and microphone during this session.",
        key="video_consent",
        help="Consent is required before the browser media stream can start and can be revoked by ending the session.",
    )
    st.caption(
        "Raw camera and microphone media is off by default and is never saved. "
        "Only derived text and metadata remain on this screen."
    )

    control_left, control_right = st.columns([1.2, 1.0], gap="medium")
    with control_left:
        if not st.session_state.video_session_active:
            if st.button("Start video session", type="primary", disabled=not consent, key="video_start"):
                try:
                    _start_video_session(service)
                    st.rerun()
                except Exception as exc:
                    st.error(f"The video session could not start: {exc}")
        else:
            if st.button("End session", key="video_end"):
                _end_video_session(service)
                st.rerun()
    with control_right:
        if st.session_state.video_session_active:
            st.success("Session active")
        else:
            st.caption("Session stopped · your camera and microphone are off")

    if st.session_state.video_session_active and not consent:
        _end_video_session(service)
        st.warning("Consent was withdrawn, so the camera and microphone session was ended.")
        st.rerun()

    if not st.session_state.video_session_active:
        st.info(
            "Check the consent box, then start a session. You can still use the text chat "
            "above at any time."
        )
        _render_video_transcript()
        return

    media_left, transcript_right = st.columns([1.15, 1.0], gap="large")
    with media_left:
        st.markdown("#### Camera and microphone")
        camera = st.checkbox("Camera on", key="video_camera_enabled")
        muted = st.checkbox("Mute microphone", key="video_muted")
        transcription_enabled = service.transcription is not None
        media_context = render_media_stream(
            service,
            camera_enabled=camera,
            muted=muted,
            transcription_enabled=transcription_enabled,
            frame_rate_hz=_video_frame_rate(),
            key=f"mindmate-video-{int(camera)}-{int(muted)}",
        )
        if not STREAMLIT_WEBRTC_AVAILABLE:
            st.warning(
                "Live camera/microphone needs the optional streamlit-webrtc package. "
                "Install it with `pip install -r ai_engine/requirements.txt`, then restart Streamlit. "
                "You can use the transcript form below without it."
            )
        elif media_context is not None:
            st.caption(
                "Browser permissions are controlled by your device. Use End session to release the stream. "
                f"Local visual sampling: {_video_frame_rate():.1f} FPS."
            )
        if not transcription_enabled:
            st.caption(
                "Use the active Video Chat route for Groq speech transcription with separate consent. "
                "This legacy form supports typed captions only."
            )
        elif media_context is not None and st.button("Update captions from microphone", key="video_transcribe"):
            result = transcribe_latest_audio(media_context, service)
            text = str(getattr(result, "text", "") or "").strip() if result is not None else ""
            if text:
                st.session_state.video_caption_input = text
                st.rerun()
            st.info("No transcribable audio chunk is ready yet. Speak briefly and try again.")

    with transcript_right:
        st.markdown("#### Captions and feelings")
        with st.form("video_turn_form", clear_on_submit=True, border=False):
            caption = st.text_area(
                "Live captions / transcript",
                key="video_caption_input",
                placeholder="Speak with local captions enabled, or type what you want to say…",
                height=125,
            )
            feelings = st.text_input(
                "How are you feeling? (optional)",
                key="video_feelings_input",
                placeholder="e.g. tense, tired, hopeful",
            )
            speak = st.checkbox(
                "Read MindMate replies aloud locally",
                key="video_tts_enabled",
                help="Uses local pyttsx3 when available; audio is not uploaded or saved.",
            )
            submit_turn = st.form_submit_button("Send video check-in", type="primary")

        if submit_turn:
            transcript = str(caption or "").strip()
            if not transcript:
                st.warning("Add a caption or transcript before sending a check-in.")
            else:
                try:
                    response = service.respond(
                        transcript,
                        history=_video_history_pairs(),
                        visual=latest_visual(media_context),
                        user_feelings=str(feelings or "").strip(),
                        speak=bool(speak),
                    )
                    st.session_state.video_turns.append(
                        {
                            "transcript": transcript,
                            "feelings": str(feelings or "").strip(),
                            "reply": response.text,
                            "crisis_gated": response.crisis_gated,
                            "speech_available": response.speech_available,
                        }
                    )
                    if speak and not response.speech_available:
                        st.warning("Local TTS is unavailable; the reply is shown as text.")
                except Exception as exc:
                    st.error(f"MindMate could not process this check-in: {exc}")

    _render_video_transcript()


def _render_chat_workspace() -> None:
    render_chat_page(ask_fn=ask_with_followups, engine=engine, life_map=life_map)


if nav == "Home":
    render_home_page()
elif nav == "Chat":
    _render_chat_workspace()
elif nav in {"Video Chat"}:
    _render_video_chat()
elif nav in {"Journal", "Life Map"}:
    render_journal_page(life_map, engine=engine, on_memory_change=(engine.invalidate_life_context if engine is not None else None))
elif nav in {"Insights", "What's Working For You?"}:
    render_insights_page(engine, consent_store=_CONSENT_STORE)
elif nav in {"My Twin", "Your Journey"}:
    render_twin_page(engine, consent_store=_CONSENT_STORE)
elif nav == "Settings":
    def fresh_chat_from_settings():
        _clear_conversation(engine)
        st.session_state.nav_next = "Chat"
        st.query_params["nav"] = "chat"

    def settings_data_controls():
        if render_settings_page is not None:
            render_settings_page(engine, fresh_chat_from_settings)
        elif st.button("New conversation"):
            fresh_chat_from_settings()
            st.rerun()

    render_settings_workspace(
        provider=lambda: _render_ai_provider_panel(compact=False, slot="settings", as_expander=False),
        privacy=lambda: render_chat_settings(include_provider=False, include_groq=False, heading=None),
        voice=lambda: render_groq_settings(as_expander=False),
        data=settings_data_controls,
    )
elif nav == "Resources":
    render_center_header()
    if render_resources_page is not None:
        render_resources_page()
    else:
        st.write("Verified support resources are available from the crisis-safe Chat page.")
