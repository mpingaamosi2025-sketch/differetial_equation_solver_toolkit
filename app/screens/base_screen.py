"""Shared base screen and reusable layout helpers for the ODE Solver Toolkit Kivy UI."""

from io import BytesIO
from typing import Tuple

from kivy.core.image import Image as CoreImage
from kivy.graphics import Color, Rectangle
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.button import Button
from kivy.uix.label import Label
from kivy.uix.screenmanager import Screen
from kivy.uix.scrollview import ScrollView


BG_COLOR = (0.94, 0.96, 0.98, 1)
HEADER_COLOR = (0.10, 0.21, 0.38, 1)
CARD_COLOR = (1, 1, 1, 1)
SUCCESS_BG = (0.91, 0.98, 0.93, 1)
PRIMARY_BTN = (0.15, 0.45, 0.80, 1)
SECONDARY_BTN = (0.13, 0.55, 0.36, 1)
NEUTRAL_BTN = (0.48, 0.54, 0.62, 1)
TEXT_DARK = (0.12, 0.16, 0.22, 1)
TEXT_MUTED = (0.38, 0.44, 0.52, 1)


def apply_background(widget, color: Tuple[float, float, float, float]):
    """Attach a solid reactive Rectangle background to any Kivy layout."""
    with widget.canvas.before:
        Color(*color)
        rect = Rectangle(size=widget.size, pos=widget.pos)

    def _sync(instance, _value):
        rect.size = instance.size
        rect.pos = instance.pos

    widget.bind(size=_sync, pos=_sync)
    return rect


def make_card(
    orientation: str = "vertical",
    bg_color: Tuple[float, float, float, float] = CARD_COLOR,
    spacing: int = 8,
    padding: int = 12,
    **kwargs,
) -> BoxLayout:
    """Create a white (or tinted) card container."""
    card = BoxLayout(orientation=orientation, spacing=spacing, padding=padding, **kwargs)
    apply_background(card, bg_color)
    return card


def make_scrollable_label(
    text: str = "",
    font_size: int = 13,
    color: Tuple[float, float, float, float] = TEXT_DARK,
    font_name: str = "Roboto",
):
    """Create a ScrollView containing a wrapping, height-adaptive Label."""
    scroll = ScrollView(size_hint=(1, 1), do_scroll_x=False)
    label = Label(
        text=text,
        font_size=font_size,
        color=color,
        halign="left",
        valign="top",
        size_hint_y=None,
    )
    if font_name and font_name != "Roboto":
        label.font_name = font_name
    label.bind(width=lambda lbl, w: setattr(lbl, "text_size", (max(10, w - 8), None)))
    label.bind(texture_size=lambda lbl, sz: setattr(lbl, "height", max(28, sz[1] + 10)))
    scroll.add_widget(label)
    return scroll, label


def load_png_into_image(image_widget, png_bytes: bytes) -> bool:
    """Decode PNG bytes into a Kivy Image widget texture."""
    try:
        texture = CoreImage(BytesIO(png_bytes), ext="png").texture
        image_widget.texture = texture
        image_widget.opacity = 1
        return True
    except Exception:
        return False


class ToolkitScreen(Screen):
    """Base screen providing consistent page background and navigation header."""

    def build_root_layout(self, title: str, subtitle: str, show_back: bool = True) -> BoxLayout:
        root = BoxLayout(orientation="vertical", spacing=10, padding=12)
        apply_background(root, BG_COLOR)

        header = BoxLayout(orientation="horizontal", size_hint_y=None, height=62, spacing=12, padding=(14, 8))
        apply_background(header, HEADER_COLOR)

        if show_back:
            back_btn = Button(
                text="< Main Menu",
                size_hint_x=None,
                width=125,
                font_size=14,
                bold=True,
                background_normal="",
                background_color=(0.22, 0.36, 0.58, 1),
                color=(1, 1, 1, 1),
            )
            back_btn.bind(on_press=lambda _inst: self.navigate_to("menu"))
            header.add_widget(back_btn)

        title_box = BoxLayout(orientation="vertical", spacing=2)
        title_lbl = Label(
            text=title,
            font_size=20,
            bold=True,
            color=(1, 1, 1, 1),
            halign="left",
            valign="middle",
        )
        title_lbl.bind(size=title_lbl.setter("text_size"))
        sub_lbl = Label(
            text=subtitle,
            font_size=12,
            color=(0.82, 0.89, 0.97, 1),
            halign="left",
            valign="middle",
        )
        sub_lbl.bind(size=sub_lbl.setter("text_size"))
        title_box.add_widget(title_lbl)
        title_box.add_widget(sub_lbl)
        header.add_widget(title_box)

        root.add_widget(header)
        return root

    def navigate_to(self, screen_name: str):
        if self.manager and screen_name in self.manager.screen_names:
            self.manager.current = screen_name
