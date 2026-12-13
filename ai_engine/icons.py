"""Inline Lucide icons (MIT) — stroke SVGs, no emoji, works offline."""

from __future__ import annotations

from typing import Dict
from urllib.parse import quote

from ai_engine.navigation import PRIMARY_NAVIGATION

# Inner markup for Lucide 24×24 icons (stroke 2, round caps/joins).
ICONS: Dict[str, str] = {
    "home": (
        '<path d="m3 10 9-7 9 7v10a1 1 0 0 1-1 1h-5v-6H9v6H4a1 1 0 0 1-1-1z"/>'
    ),
    "book-open": (
        '<path d="M12 7v14"/>'
        '<path d="M3 18a1 1 0 0 1-1-1V4a1 1 0 0 1 1-1h5a4 4 0 0 1 4 4 4 4 0 0 1 4-4h5a1 1 0 0 1 1 1v13a1 1 0 0 1-1 1h-6a3 3 0 0 0-3 3 3 3 0 0 0-3-3z"/>'
    ),
    "brain": (
        '<path d="M12 5a3 3 0 1 0-5.997.125 4 4 0 0 0-2.526 5.77 4 4 0 0 0 .556 6.588A4 4 0 1 0 12 18Z"/>'
        '<path d="M12 5a3 3 0 1 1 5.997.125 4 4 0 0 1 2.526 5.77 4 4 0 0 1-.556 6.588A4 4 0 1 1 12 18Z"/>'
        '<path d="M15 13a4.5 4.5 0 0 1-3-4 4.5 4.5 0 0 1-3 4"/>'
        '<path d="M17.599 6.5a3 3 0 0 0 .399-1.375"/>'
        '<path d="M6.003 5.125A3 3 0 0 0 6.401 6.5"/>'
        '<path d="M3.477 10.896a4 4 0 0 1 .585-.396"/>'
        '<path d="M19.938 10.5a4 4 0 0 1 .585.396"/>'
        '<path d="M6 18a4 4 0 0 1-1.967-.516"/>'
        '<path d="M19.967 17.484A4 4 0 0 1 18 18"/>'
    ),
    "chart-column": (
        '<path d="M5 20V10"/>'
        '<path d="M12 20V4"/>'
        '<path d="M19 20v-6"/>'
    ),
    "cloud-sun": (
        '<path d="M12 2v2"/>'
        '<path d="m4.93 4.93 1.41 1.41"/>'
        '<path d="M20 12h2"/>'
        '<path d="m19.07 4.93-1.41 1.41"/>'
        '<path d="M15.947 12.65a4 4 0 0 0-5.925-4.128"/>'
        '<path d="M13 22H7a5 5 0 1 1 4.9-6H13a3 3 0 0 1 0 6Z"/>'
    ),
    "copy": (
        '<rect width="14" height="14" x="8" y="8" rx="2" ry="2"/>'
        '<path d="M4 16c-1.1 0-2-.9-2-2V4c0-1.1.9-2 2-2h10c1.1 0 2 .9 2 2"/>'
    ),
    "file-text": (
        '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/>'
        '<path d="M14 2v6h6M8 13h8M8 17h6"/>'
    ),
    "ellipsis": (
        '<circle cx="12" cy="12" r="1"/>'
        '<circle cx="19" cy="12" r="1"/>'
        '<circle cx="5" cy="12" r="1"/>'
    ),
    "frown": (
        '<circle cx="12" cy="12" r="10"/>'
        '<path d="M16 16s-1.5-2-4-2-4 2-4 2"/>'
        '<line x1="9" x2="9.01" y1="9" y2="9"/>'
        '<line x1="15" x2="15.01" y1="9" y2="9"/>'
    ),
    "globe": (
        '<circle cx="12" cy="12" r="10"/>'
        '<path d="M12 2a14.5 14.5 0 0 0 0 20 14.5 14.5 0 0 0 0-20"/>'
        '<path d="M2 12h20"/>'
    ),
    "info": (
        '<circle cx="12" cy="12" r="10"/>'
        '<path d="M12 16v-4M12 8h.01"/>'
    ),
    "leaf": (
        '<path d="M11 20A7 7 0 0 1 9.8 6.1C15.5 5 17 4.48 19 2c1 2 2 4.18 2 8 0 5.5-4.78 10-10 10Z"/>'
        '<path d="M2 21c0-3 1.85-5.36 5.08-6C9.5 14.52 12 13 13 12"/>'
    ),
    "lock": (
        '<rect width="18" height="11" x="3" y="11" rx="2" ry="2"/>'
        '<path d="M7 11V7a5 5 0 0 1 10 0v4"/>'
    ),
    "map": (
        '<path d="m3 6 6-3 6 3 6-3v15l-6 3-6-3-6 3Z"/>'
        '<path d="M9 3v15"/>'
        '<path d="M15 6v15"/>'
    ),
    "meh": (
        '<circle cx="12" cy="12" r="10"/>'
        '<line x1="8" x2="16" y1="15" y2="15"/>'
        '<line x1="9" x2="9.01" y1="9" y2="9"/>'
        '<line x1="15" x2="15.01" y1="9" y2="9"/>'
    ),
    "message-circle": (
        '<path d="M7.9 20A9 9 0 1 0 4 16.1L2 22Z"/>'
    ),
    "mic": (
        '<path d="M12 19v3"/>'
        '<path d="M19 10v2a7 7 0 0 1-14 0v-2"/>'
        '<rect x="9" y="2" width="6" height="13" rx="3"/>'
    ),
    "paperclip": (
        '<path d="m21.44 11.05-9.19 9.19a6 6 0 0 1-8.49-8.49l9.19-9.19a4 4 0 0 1 5.66 5.66l-9.2 9.19a2 2 0 0 1-2.83-2.83l8.49-8.48"/>'
    ),
    "video": (
        '<path d="m22 8-6 4 6 4V8Z"/><rect x="2" y="6" width="14" height="12" rx="2" ry="2"/>'
    ),
    "moon": (
        '<path d="M12 3a6 6 0 0 0 9 9 9 9 0 1 1-9-9Z"/>'
    ),
    "plus": (
        '<path d="M5 12h14"/>'
        '<path d="M12 5v14"/>'
    ),
    "refresh-cw": (
        '<path d="M3 12a9 9 0 0 1 9-9 9.75 9.75 0 0 1 6.74 2.74L21 8"/>'
        '<path d="M21 3v5h-5"/>'
        '<path d="M21 12a9 9 0 0 1-9 9 9.75 9.75 0 0 1-6.74-2.74L3 16"/>'
        '<path d="M8 16H3v5"/>'
    ),
    "route": (
        '<circle cx="6" cy="19" r="3"/>'
        '<path d="M9 19h8.5a3.5 3.5 0 0 0 0-7h-11a3.5 3.5 0 0 1 0-7H15"/>'
        '<circle cx="18" cy="5" r="3"/>'
    ),
    "send": (
        '<path d="M14.536 21.686a.5.5 0 0 0 .937-.024l6.5-19a.496.496 0 0 0-.635-.635l-19 6.5a.5.5 0 0 0-.024.937l7.93 3.18a2 2 0 0 1 1.112 1.11z"/>'
        '<path d="m21.854 2.147-10.94 10.939"/>'
    ),
    "settings": (
        '<path d="M12.22 2h-.44a2 2 0 0 0-2 2v.18a2 2 0 0 1-1 1.73l-.43.25a2 2 0 0 1-2 0l-.15-.08a2 2 0 0 0-2.73.73l-.22.38a2 2 0 0 0 .73 2.73l.15.1a2 2 0 0 1 1 1.72v.51a2 2 0 0 1-1 1.74l-.15.09a2 2 0 0 0-.73 2.73l.22.38a2 2 0 0 0 2.73.73l.15-.08a2 2 0 0 1 2 0l.43.25a2 2 0 0 1 1 1.73V20a2 2 0 0 0 2 2h.44a2 2 0 0 0 2-2v-.18a2 2 0 0 1 1-1.73l.43-.25a2 2 0 0 1 2 0l.15.08a2 2 0 0 0 2.73-.73l.22-.39a2 2 0 0 0-.73-2.73l-.15-.08a2 2 0 0 1-1-1.74v-.5a2 2 0 0 1 1-1.74l.15-.09a2 2 0 0 0 .73-2.73l-.22-.38a2 2 0 0 0-2.73-.73l-.15.08a2 2 0 0 1-2 0l-.43-.25a2 2 0 0 1-1-1.73V4a2 2 0 0 0-2-2z"/>'
        '<circle cx="12" cy="12" r="3"/>'
    ),
    "smile": (
        '<circle cx="12" cy="12" r="10"/>'
        '<path d="M8 14s1.5 2 4 2 4-2 4-2"/>'
        '<line x1="9" x2="9.01" y1="9" y2="9"/>'
        '<line x1="15" x2="15.01" y1="9" y2="9"/>'
    ),
    "sparkles": (
        '<path d="m12 3-1.912 5.813a2 2 0 0 1-1.275 1.275L3 12l5.813 1.912a2 2 0 0 1 1.275 1.275L12 21l1.912-5.813a2 2 0 0 1 1.275-1.275L21 12l-5.813-1.912a2 2 0 0 1-1.275-1.275L12 3Z"/>'
        '<path d="M5 3v4"/>'
        '<path d="M19 17v4"/>'
        '<path d="M3 5h4"/>'
        '<path d="M17 19h4"/>'
    ),
    "sprout": (
        '<path d="M7 20h10"/>'
        '<path d="M10 20c5.5-2.5.8-6.4 3-10"/>'
        '<path d="M9.5 9.4c1.1.8 1.8 2.2 2.3 3.7-2 .4-3.5.4-4.8-.3-1.2-.6-2.3-1.9-3-4.2 2.8-.5 4.4 0 5.5.8z"/>'
        '<path d="M14.1 6a7 7 0 0 0-1.1 4c1.9-.1 3.3-.6 4.3-1.4 1-1 1.6-2.3 1.7-4.6-2.7.1-4 1-4.9 2z"/>'
    ),
    "sun": (
        '<circle cx="12" cy="12" r="4"/>'
        '<path d="M12 2v2"/>'
        '<path d="M12 20v2"/>'
        '<path d="m4.93 4.93 1.41 1.41"/>'
        '<path d="m17.66 17.66 1.41 1.41"/>'
        '<path d="M2 12h2"/>'
        '<path d="M20 12h2"/>'
        '<path d="m6.34 17.66-1.41 1.41"/>'
        '<path d="m19.07 4.93-1.41 1.41"/>'
    ),
    "thumbs-down": (
        '<path d="M17 14V2"/>'
        '<path d="M9 18.12 10 14H4.17a2 2 0 0 1-1.92-2.56l2.33-8A2 2 0 0 1 6.5 2H20a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2h-2.76a2 2 0 0 0-1.79 1.11L12 22a3.13 3.13 0 0 1-3-3.88Z"/>'
    ),
    "thumbs-up": (
        '<path d="M7 10v12"/>'
        '<path d="M15 5.88 14 10h5.83a2 2 0 0 1 1.92 2.56l-2.33 8A2 2 0 0 1 17.5 22H4a2 2 0 0 1-2-2v-8a2 2 0 0 1 2-2h2.76a2 2 0 0 0 1.79-1.11L12 2a3.13 3.13 0 0 1 3 3.88Z"/>'
    ),
    "trending-up": (
        '<polyline points="22 7 13.5 15.5 8.5 10.5 2 17"/>'
        '<polyline points="16 7 22 7 22 13"/>'
    ),
    "trending-down": (
        '<polyline points="22 17 13.5 8.5 8.5 13.5 2 7"/>'
        '<polyline points="16 17 22 17 22 11"/>'
    ),
    "user": (
        '<path d="M19 21v-2a4 4 0 0 0-4-4H9a4 4 0 0 0-4 4v2"/>'
        '<circle cx="12" cy="7" r="4"/>'
    ),
    "wind": (
        '<path d="M12.8 19.6A2 2 0 1 0 14 16H2"/>'
        '<path d="M17.5 8a2.5 2.5 0 1 1 2 4H2"/>'
        '<path d="M9.8 4.4A2 2 0 1 1 11 8H2"/>'
    ),
}


# Shared wordmark symbol; Video's static sprite is exported from this source.
SIDEBAR_BRAND_MARKUP = (
    '<circle cx="24" cy="24" r="23" fill="#6882b5" stroke="none"/>'
    '<g stroke="white" stroke-width="1.5" fill="none" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M23 33V17c0-6-8-5-8 0-5-1-8 7-3 9-1 5 6 7 8 3M26 33V17c0-6 8-5 8 0 5-1 8 7 3 9 1 5-6 7-8 3M19 19c-2 1-3 3-2 5M30 19c2 1 3 3 2 5"/>'
    '</g>'
)


def icon(
    name: str,
    *,
    size: int = 18,
    class_name: str = "mm-ico",
    stroke: str = "currentColor",
) -> str:
    inner = ICONS.get(name)
    if not inner:
        raise KeyError(f"Unknown Lucide icon: {name}")
    cls = f' class="{class_name}"' if class_name else ""
    return (
        f'<svg{cls} xmlns="http://www.w3.org/2000/svg" width="{int(size)}" '
        f'height="{int(size)}" viewBox="0 0 24 24" fill="none" '
        f'stroke="{stroke}" stroke-width="2" stroke-linecap="round" '
        f'stroke-linejoin="round" aria-hidden="true">{inner}</svg>'
    )


def mask_uri(name: str) -> str:
    inner = ICONS.get(name)
    if not inner:
        raise KeyError(f"Unknown Lucide icon: {name}")
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" '
        'fill="none" stroke="black" stroke-width="2" stroke-linecap="round" '
        f'stroke-linejoin="round">{inner}</svg>'
    )
    return "data:image/svg+xml," + quote(svg, safe="")


def _mask_rule(selector: str, name: str) -> str:
    uri = mask_uri(name)
    return (
        f"{selector}{{"
        f"-webkit-mask-image:url(\"{uri}\") !important;"
        f"mask-image:url(\"{uri}\") !important;}}"
    )


def widget_icon_css() -> str:
    """CSS masks so Streamlit buttons/nav can use Lucide without emoji labels."""
    nav = ["message-circle", "chart-column", "route", "book-open", "settings", "map"]
    form = {1: "plus", 2: "globe", 4: "mic", 5: "send"}
    form_keys = {
        "mm_composer_plus": "plus",
        "mm_composer_web": "globe",
        "mm_composer_mic": "mic",
        "mm_composer_send": "send",
    }
    actions = {1: "thumbs-up", 2: "thumbs-down", 3: "copy", 4: "ellipsis"}
    action_keys = {
        "fb_up_": "thumbs-up",
        "fb_down_": "thumbs-down",
        "fb_copy_": "copy",
        "fb_more_": "ellipsis",
    }
    rules = []
    for i, name in enumerate(nav, 1):
        rules.append(
            _mask_rule(
                "section[data-testid='stSidebar'] [role='radiogroup'] "
                f"label:nth-of-type({i})::before",
                name,
            )
        )
    for slug, name in zip(
        ("chat", "working", "journey", "resources", "settings", "life-map"),
        nav,
    ):
        rules.append(
            _mask_rule(
                "section[data-testid='stSidebar'] "
                f".mm-nav a[data-nav='{slug}']::before",
                name,
            )
        )
    for _label, slug, name in PRIMARY_NAVIGATION:
        rules.append(
            _mask_rule(
                "section[data-testid='stSidebar'] "
                f".mm-nav a[data-nav='{slug}']::before",
                name,
            )
        )
    for key, name in form_keys.items():
        rules.append(_mask_rule(f".st-key-{key} button::before", name))
    for col_id in ("stColumn", "column"):
        for i, name in form.items():
            rules.append(
                _mask_rule(
                    "div[data-testid='stForm'] "
                    f"[data-testid='{col_id}']:nth-of-type({i}) button::before",
                    name,
                )
            )
        for i, name in actions.items():
            rules.append(
                _mask_rule(
                    "div[data-testid='stHorizontalBlock']:has(.mm-actions-anchor)"
                    ":not(:has(div[data-testid='stHorizontalBlock'])) "
                    f"[data-testid='{col_id}']:nth-of-type({i}) button::before",
                    name,
                )
            )
    for prefix, name in action_keys.items():
        rules.append(
            _mask_rule(f'[class*="st-key-{prefix}"] button::before', name)
        )
    return "\n".join(rules)
