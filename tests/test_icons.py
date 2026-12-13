from ai_engine.icons import ICONS, icon, mask_uri, widget_icon_css


def test_icon_returns_lucide_svg():
    markup = icon("leaf", size=18)
    assert markup.startswith("<svg")
    assert 'viewBox="0 0 24 24"' in markup
    assert "stroke-linecap=\"round\"" in markup
    assert "width=\"18\"" in markup


def test_known_icons_render():
    for name in (
        "sun",
        "moon",
        "cloud-sun",
        "lock",
        "send",
        "map",
        "sprout",
        "brain",
        "smile",
    ):
        assert name in ICONS
        assert "<path" in icon(name) or "<circle" in icon(name) or "<polyline" in icon(name)


def test_mask_uri_and_widget_css():
    uri = mask_uri("plus")
    assert uri.startswith("data:image/svg+xml,")
    css = widget_icon_css()
    assert "mask-image" in css
    assert "stSidebar" in css
    assert "st-key-mm_composer_send" in css
    assert "stColumn" in css
    assert "life-map" in css
