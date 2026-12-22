"""Second-order constant-coefficient ODE screen (Part B)."""

from pathlib import Path

from kivy.uix.boxlayout import BoxLayout
from kivy.uix.button import Button
from kivy.uix.image import Image
from kivy.uix.label import Label
from kivy.uix.textinput import TextInput

from app.screens.base_screen import (
    NEUTRAL_BTN,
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
from engine.plotter import plot_ode_solution
from engine.second_order_solver import SecondOrderSolver


class SecondOrderScreen(ToolkitScreen):
    """Interactive screen for solving a*y'' + b*y' + c*y = f(x) with root classification and plotting."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.solver = SecondOrderSolver()
        self.last_result = None
        self.last_png = None

        root = self.build_root_layout(
            "Part B: Second-Order ODE Solver",
            "Constant-Coefficient Linear Equations: a*y'' + b*y' + c*y = f(x)",
            show_back=True,
        )

        # Input Card
        input_card = make_card(size_hint_y=None, height=168, spacing=8, padding=10)

        coeff_row = BoxLayout(orientation="horizontal", size_hint_y=None, height=38, spacing=8)
        self.a_input = self._labeled_input(coeff_row, "a:", "1", 0.14)
        self.b_input = self._labeled_input(coeff_row, "b:", "-3", 0.14)
        self.c_input = self._labeled_input(coeff_row, "c:", "2", 0.14)
        self.f_input = self._labeled_input(coeff_row, "f(x):", "0", 0.28)

        solve_btn = Button(
            text="Solve",
            size_hint_x=0.15,
            bold=True,
            background_normal="",
            background_color=PRIMARY_BTN,
            color=(1, 1, 1, 1),
        )
        solve_btn.bind(on_press=self.on_solve)
        clear_btn = Button(
            text="Clear",
            size_hint_x=0.15,
            background_normal="",
            background_color=NEUTRAL_BTN,
            color=(1, 1, 1, 1),
        )
        clear_btn.bind(on_press=self.on_clear)
        coeff_row.add_widget(solve_btn)
        coeff_row.add_widget(clear_btn)
        input_card.add_widget(coeff_row)

        ic_row = BoxLayout(orientation="horizontal", size_hint_y=None, height=36, spacing=8)
        ic_hint = Label(
            text="Optional Initial Conditions:",
            size_hint_x=0.26,
            font_size=13,
            color=TEXT_MUTED,
            halign="left",
            valign="middle",
        )
        ic_hint.bind(size=ic_hint.setter("text_size"))
        ic_row.add_widget(ic_hint)
        self.x0_input = self._labeled_input(ic_row, "x0:", "0", 0.16)
        self.y0_input = self._labeled_input(ic_row, "y(x0):", "", 0.20)
        self.v0_input = self._labeled_input(ic_row, "y'(x0):", "", 0.20)
        save_btn = Button(
            text="Save Graph PNG",
            size_hint_x=0.18,
            font_size=12,
            bold=True,
            background_normal="",
            background_color=SECONDARY_BTN,
            color=(1, 1, 1, 1),
        )
        save_btn.bind(on_press=self.on_save_graph)
        ic_row.add_widget(save_btn)
        input_card.add_widget(ic_row)

        preset_lbl = Label(
            text="Presets (click to load & solve):",
            size_hint_y=None,
            height=18,
            font_size=12,
            color=TEXT_MUTED,
            halign="left",
        )
        preset_lbl.bind(size=preset_lbl.setter("text_size"))
        input_card.add_widget(preset_lbl)

        preset_row = BoxLayout(orientation="horizontal", size_hint_y=None, height=34, spacing=6)
        presets = [
            ("Distinct Real", ("1", "-3", "2", "0", "0", "1", "0")),
            ("Repeated Root", ("1", "4", "4", "0", "0", "2", "1")),
            ("Complex Roots", ("1", "2", "5", "0", "0", "1", "0")),
            ("Non-Homogeneous", ("1", "3", "2", "4*x + 2", "0", "0", "1")),
        ]
        for label, values in presets:
            btn = Button(
                text=label,
                font_size=12,
                background_normal="",
                background_color=(0.86, 0.90, 0.96, 1),
                color=TEXT_DARK,
            )
            btn.bind(on_press=lambda _inst, vals=values: self.load_preset(vals))
            preset_row.add_widget(btn)
        input_card.add_widget(preset_row)
        root.add_widget(input_card)

        # Split output: Left = Analysis & Steps, Right = Solution Summary & Plot
        split = BoxLayout(orientation="horizontal", spacing=12, size_hint_y=1.0)

        left_card = make_card(size_hint_x=0.48)
        left_title = Label(
            text="Characteristic Analysis & Steps",
            font_size=15,
            bold=True,
            color=(0.10, 0.21, 0.38, 1),
            size_hint_y=None,
            height=26,
            halign="left",
        )
        left_title.bind(size=left_title.setter("text_size"))
        left_card.add_widget(left_title)
        left_scroll, self.details_label = make_scrollable_label(
            "Enter coefficients a, b, c and f(x), then click Solve.",
            font_size=13,
        )
        left_card.add_widget(left_scroll)
        split.add_widget(left_card)

        right_col = BoxLayout(orientation="vertical", size_hint_x=0.52, spacing=10)

        summary_card = make_card(bg_color=SUCCESS_BG, size_hint_y=0.38)
        sum_title = Label(
            text="Solutions & Verification",
            font_size=15,
            bold=True,
            color=(0.08, 0.38, 0.20, 1),
            size_hint_y=None,
            height=24,
            halign="left",
        )
        sum_title.bind(size=sum_title.setter("text_size"))
        summary_card.add_widget(sum_title)
        sum_scroll, self.summary_label = make_scrollable_label(
            "General solution, particular solution (if ICs given), and substitution verification will appear here.",
            font_size=13,
        )
        summary_card.add_widget(sum_scroll)
        right_col.add_widget(summary_card)

        plot_card = make_card(size_hint_y=0.62)
        self.plot_status_label = Label(
            text="Solution Graph",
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

    def load_preset(self, values):
        a, b, c, f_x, x0, y0, v0 = values
        self.a_input.text = a
        self.b_input.text = b
        self.c_input.text = c
        self.f_input.text = f_x
        self.x0_input.text = x0
        self.y0_input.text = y0
        self.v0_input.text = v0
        self.on_solve(None)

    def on_clear(self, _instance):
        self.a_input.text = ""
        self.b_input.text = ""
        self.c_input.text = ""
        self.f_input.text = "0"
        self.x0_input.text = "0"
        self.y0_input.text = ""
        self.v0_input.text = ""
        self.details_label.text = "Cleared."
        self.summary_label.text = "Cleared."
        self.plot_image.opacity = 0
        self.last_result = None
        self.last_png = None

    def on_solve(self, _instance):
        res = self.solver.solve(
            self.a_input.text,
            self.b_input.text,
            self.c_input.text,
            self.f_input.text,
            x0=self.x0_input.text,
            y0=self.y0_input.text,
            v0=self.v0_input.text,
        )
        self.last_result = res

        if not res.success:
            self.details_label.text = f"Error:\n{res.error_message}"
            self.summary_label.text = f"Could not solve equation.\n{res.error_message}"
            self.plot_image.opacity = 0
            self.last_png = None
            return

        step_lines = []
        for s in res.steps:
            step_lines.append(
                f"Step {s.step_number}: {s.title}\n"
                f"  Expression: {s.expression}\n"
                f"  Explanation: {s.explanation}\n"
                f"  Result: {s.result}\n"
            )

        self.details_label.text = (
            f"Equation: {res.equation_display}\n"
            f"Characteristic Equation: {res.characteristic_equation}\n"
            f"Discriminant (b^2 - 4ac): {res.discriminant}\n"
            f"Roots: r1 = {res.roots[0]},  r2 = {res.roots[1]}\n"
            f"Root Case: {res.root_case}\n"
            f"Complementary Solution: {res.complementary_solution}\n"
            + (f"Particular Integral: {res.particular_integral}\n" if res.particular_integral else "")
            + "\n--- Step-by-Step Derivation ---\n\n"
            + "\n".join(step_lines)
        )

        summary_parts = [
            f"General Solution:\n  {res.general_solution}",
        ]
        if res.particular_solution:
            summary_parts.append(f"Particular Solution (with ICs):\n  {res.particular_solution}")
        summary_parts.append(
            f"Verification: {'PASSED' if res.verified else 'FAILED'}\n  {res.verification_details}"
        )
        self.summary_label.text = "\n\n".join(summary_parts)

        try:
            png_bytes, _ = plot_ode_solution(
                res.solution_expr,
                self.solver.x,
                x_range=(0.0, 5.0),
                title=f"Second-Order ODE Solution: {res.equation_display}",
                xlabel="Independent Variable x (units)",
                ylabel="Solution y(x) (units)",
            )
            self.last_png = png_bytes
            load_png_into_image(self.plot_image, png_bytes)
            self.plot_status_label.text = "Solution Graph (click Save Graph PNG to export)"
        except Exception as exc:
            self.plot_status_label.text = f"Plot unavailable: {exc}"
            self.plot_image.opacity = 0
            self.last_png = None

    def on_save_graph(self, _instance):
        if self.last_result is None or not self.last_result.success:
            self.plot_status_label.text = "Solve an equation first before saving the graph."
            return
        out_path = Path("outputs/graphs/part_b_second_order.png")
        plot_ode_solution(
            self.last_result.solution_expr,
            self.solver.x,
            x_range=(0.0, 5.0),
            title=f"Second-Order ODE Solution: {self.last_result.equation_display}",
            xlabel="Independent Variable x (units)",
            ylabel="Solution y(x) (units)",
            save_path=out_path,
        )
        self.plot_status_label.text = f"Saved high-DPI graph to {out_path.as_posix()}"
