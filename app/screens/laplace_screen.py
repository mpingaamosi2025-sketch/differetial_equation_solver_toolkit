"""Laplace transform initial value problem screen (Part D)."""

from pathlib import Path

from kivy.uix.boxlayout import BoxLayout
from kivy.uix.button import Button
from kivy.uix.image import Image
from kivy.uix.label import Label
from kivy.uix.textinput import TextInput

from app.screens.base_screen import (
    PRIMARY_BTN,
    SECONDARY_BTN,
    SUCCESS_BG,
    TEXT_DARK,
    TEXT_MUTED,
    ToolkitScreen,
    load_png_into_image,
    make_card,
    make_scrollable_label,
)
from engine.laplace_solver import LaplaceSolver
from engine.plotter import plot_laplace_response


class LaplaceScreen(ToolkitScreen):
    """
    Part D screen preloaded with y'' + 3y' + 2y = 2, y(0) = 0, y'(0) = 0
    and editable for any constant-coefficient linear IVP.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.solver = LaplaceSolver()
        self.last_result = None

        root = self.build_root_layout(
            "Part D: Laplace Transform IVP Solver",
            "Transform -> Solve for Y(s) -> Partial Fractions -> Inverse Transform y(t) -> Plot",
            show_back=True,
        )

        # Input Card
        input_card = make_card(size_hint_y=None, height=144, spacing=8, padding=10)

        row1 = BoxLayout(orientation="horizontal", size_hint_y=None, height=38, spacing=8)
        self.a_input = self._labeled_input(row1, "a:", "1", 0.13)
        self.b_input = self._labeled_input(row1, "b:", "3", 0.13)
        self.c_input = self._labeled_input(row1, "c:", "2", 0.13)
        self.f_input = self._labeled_input(row1, "f(t):", "2", 0.25)
        self.y0_input = self._labeled_input(row1, "y(0):", "0", 0.18)
        self.v0_input = self._labeled_input(row1, "y'(0):", "0", 0.18)
        input_card.add_widget(row1)

        row2 = BoxLayout(orientation="horizontal", size_hint_y=None, height=38, spacing=8)
        self.tmax_input = self._labeled_input(row2, "t_max:", "6", 0.22)
        solve_btn = Button(
            text="Solve with Laplace Transform",
            size_hint_x=0.34,
            font_size=13,
            bold=True,
            background_normal="",
            background_color=PRIMARY_BTN,
            color=(1, 1, 1, 1),
        )
        solve_btn.bind(on_press=self.on_solve)

        default_btn = Button(
            text="Reset Assignment IVP",
            size_hint_x=0.22,
            font_size=12,
            background_normal="",
            background_color=(0.86, 0.90, 0.96, 1),
            color=TEXT_DARK,
        )
        default_btn.bind(on_press=self.on_reset_default)

        save_btn = Button(
            text="Save Graph PNG",
            size_hint_x=0.22,
            font_size=12,
            bold=True,
            background_normal="",
            background_color=SECONDARY_BTN,
            color=(1, 1, 1, 1),
        )
        save_btn.bind(on_press=self.on_save_graph)

        row2.add_widget(solve_btn)
        row2.add_widget(default_btn)
        row2.add_widget(save_btn)
        input_card.add_widget(row2)

        hint = Label(
            text="Equation form: a*y''(t) + b*y'(t) + c*y(t) = f(t). Set a = 0 for a first-order IVP.",
            size_hint_y=None,
            height=20,
            font_size=12,
            color=TEXT_MUTED,
            halign="left",
        )
        hint.bind(size=hint.setter("text_size"))
        input_card.add_widget(hint)
        root.add_widget(input_card)

        # Split output: Left = Laplace Steps + Long-term behaviour; Right = Final y(t) + Plot
        split = BoxLayout(orientation="horizontal", spacing=12, size_hint_y=1.0)

        left_card = make_card(size_hint_x=0.47)
        left_title = Label(
            text="Laplace Transform, Partial Fractions & Verification",
            font_size=15,
            bold=True,
            color=(0.10, 0.21, 0.38, 1),
            size_hint_y=None,
            height=26,
            halign="left",
        )
        left_title.bind(size=left_title.setter("text_size"))
        left_card.add_widget(left_title)
        left_scroll, self.steps_label = make_scrollable_label(
            "Click 'Solve with Laplace Transform' to compute Y(s), partial fractions, and y(t).",
            font_size=13,
        )
        left_card.add_widget(left_scroll)
        split.add_widget(left_card)

        right_col = BoxLayout(orientation="vertical", size_hint_x=0.53, spacing=10)

        ans_card = make_card(bg_color=SUCCESS_BG, size_hint_y=0.34)
        ans_title = Label(
            text="Solution y(t) & Long-Term Behaviour",
            font_size=15,
            bold=True,
            color=(0.08, 0.38, 0.20, 1),
            size_hint_y=None,
            height=24,
            halign="left",
        )
        ans_title.bind(size=ans_title.setter("text_size"))
        ans_card.add_widget(ans_title)
        ans_scroll, self.answer_label = make_scrollable_label("", font_size=13)
        ans_card.add_widget(ans_scroll)
        right_col.add_widget(ans_card)

        plot_card = make_card(size_hint_y=0.66)
        self.plot_status_label = Label(
            text="Laplace Response Graph (0 <= t <= 6)",
            font_size=14,
            bold=True,
            color=(0.10, 0.21, 0.38, 1),
            size_hint_y=None,
            height=24,
            halign="left",
        )
        self.plot_status_label.bind(size=self.plot_status_label.setter("text_size"))
        plot_card.add_widget(self.plot_status_label)
        self.plot_image = Image(fit_mode="contain", opacity=0)
        plot_card.add_widget(self.plot_image)
        right_col.add_widget(plot_card)

        split.add_widget(right_col)
        root.add_widget(split)
        self.add_widget(root)

        # Solve default Part D problem on startup.
        self.on_solve(None)

    @staticmethod
    def _labeled_input(parent, label_text: str, default: str, width_hint: float) -> TextInput:
        box = BoxLayout(orientation="horizontal", size_hint_x=width_hint, spacing=4)
        lbl = Label(
            text=label_text,
            size_hint_x=None,
            width=48 if len(label_text) > 3 else 24,
            font_size=13,
            color=TEXT_DARK,
            halign="right",
            valign="middle",
        )
        lbl.bind(size=lbl.setter("text_size"))
        ti = TextInput(text=default, multiline=False, font_size=14)
        box.add_widget(lbl)
        box.add_widget(ti)
        parent.add_widget(box)
        return ti

    def on_reset_default(self, _instance):
        self.a_input.text = "1"
        self.b_input.text = "3"
        self.c_input.text = "2"
        self.f_input.text = "2"
        self.y0_input.text = "0"
        self.v0_input.text = "0"
        self.tmax_input.text = "6"
        self.on_solve(None)

    def on_solve(self, _instance):
        res = self.solver.solve(
            a=self.a_input.text,
            b=self.b_input.text,
            c=self.c_input.text,
            forcing=self.f_input.text,
            y0=self.y0_input.text,
            v0=self.v0_input.text,
            t_max=self.tmax_input.text,
        )
        self.last_result = res

        if not res.success:
            self.steps_label.text = f"Error:\n{res.error_message}"
            self.answer_label.text = f"Could not solve IVP.\n{res.error_message}"
            self.plot_image.opacity = 0
            return

        step_lines = []
        for s in res.steps:
            step_lines.append(
                f"Step {s.step_number}: {s.title}\n"
                f"  {s.expression}\n"
                f"  {s.explanation}\n"
            )

        self.steps_label.text = (
            f"IVP: {res.equation_display}\n"
            f"Initial Conditions: {res.initial_conditions_display}\n\n"
            f"1. Laplace Transform:\n  {res.transformed_equation_str}\n\n"
            f"2. Algebraic Y(s):\n  {res.Y_s_str}\n\n"
            f"3. Partial Fractions:\n  {res.partial_fractions_str}\n\n"
            f"4. Inverse Laplace Transform:\n  {res.y_t_str}\n\n"
            f"--- Detailed Steps ---\n\n" + "\n".join(step_lines)
        )

        self.answer_label.text = (
            f"Inverse Laplace Solution:\n  {res.y_t_str}\n\n"
            f"Verification: {'PASSED' if res.verified else 'FAILED'}\n  {res.verification_details}\n\n"
            f"Long-Term Behaviour (t -> oo): {res.long_term_limit}\n  {res.long_term_behaviour}"
        )

        png_bytes, _ = plot_laplace_response(res)
        load_png_into_image(self.plot_image, png_bytes)
        t0, t1 = res.t_range
        self.plot_status_label.text = f"Laplace Response Graph ({t0:g} <= t <= {t1:g})"

    def on_save_graph(self, _instance):
        if self.last_result is None or not self.last_result.success:
            self.plot_status_label.text = "Solve a Laplace IVP first before saving."
            return
        out_path = Path("outputs/graphs/part_d_laplace_response.png")
        plot_laplace_response(self.last_result, save_path=out_path)
        self.plot_status_label.text = f"Saved high-DPI graph to {out_path.as_posix()}"
