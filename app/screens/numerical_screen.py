"""Practical dynamics and custom numerical ODE solver screen (Part C)."""

from pathlib import Path
from typing import Dict

from kivy.uix.boxlayout import BoxLayout
from kivy.uix.button import Button
from kivy.uix.image import Image
from kivy.uix.label import Label
from kivy.uix.textinput import TextInput

from app.screens.base_screen import (
    PRIMARY_BTN,
    SECONDARY_BTN,
    TEXT_DARK,
    TEXT_MUTED,
    ToolkitScreen,
    load_png_into_image,
    make_card,
    make_scrollable_label,
)
from engine.dynamics_models import MODEL_SPECS, DynamicsModelSolver
from engine.plotter import plot_dynamics_comparison


class NumericalModelScreen(ToolkitScreen):
    """
    Part C screen featuring Newton's Law of Cooling by default and supporting all
    four assignment models with custom Euler & RK4 comparison across two step sizes.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.solver = DynamicsModelSolver()
        self.current_model_key = "newton_cooling"
        self.param_inputs: Dict[str, TextInput] = {}
        self.model_buttons: Dict[str, Button] = {}
        self.last_result = None

        root = self.build_root_layout(
            "Part C: Practical Dynamics & Numerical Solver",
            "Analytical vs. Custom Euler & 4th-Order Runge-Kutta (RK4) Across Two Step Sizes",
            show_back=True,
        )

        # Model Selector + Parameter Inputs Card
        config_card = make_card(size_hint_y=None, height=168, spacing=8, padding=10)

        model_row = BoxLayout(orientation="horizontal", size_hint_y=None, height=34, spacing=6)
        for key, spec in MODEL_SPECS.items():
            btn = Button(
                text=spec["short_name"],
                font_size=12,
                bold=True,
                background_normal="",
                background_color=PRIMARY_BTN if key == self.current_model_key else (0.86, 0.90, 0.96, 1),
                color=(1, 1, 1, 1) if key == self.current_model_key else TEXT_DARK,
            )
            btn.bind(on_press=lambda _inst, k=key: self.select_model(k))
            self.model_buttons[key] = btn
            model_row.add_widget(btn)
        config_card.add_widget(model_row)

        self.params_row = BoxLayout(orientation="horizontal", size_hint_y=None, height=58, spacing=6)
        config_card.add_widget(self.params_row)

        step_row = BoxLayout(orientation="horizontal", size_hint_y=None, height=38, spacing=10)
        h1_lbl = Label(text="Step size h1:", size_hint_x=None, width=90, font_size=13, color=TEXT_DARK)
        self.h1_input = TextInput(text="2.0", multiline=False, font_size=14, size_hint_x=0.16)
        h2_lbl = Label(text="Step size h2:", size_hint_x=None, width=90, font_size=13, color=TEXT_DARK)
        self.h2_input = TextInput(text="0.5", multiline=False, font_size=14, size_hint_x=0.16)

        run_btn = Button(
            text="Solve & Compare (Euler + RK4)",
            size_hint_x=0.34,
            font_size=13,
            bold=True,
            background_normal="",
            background_color=PRIMARY_BTN,
            color=(1, 1, 1, 1),
        )
        run_btn.bind(on_press=self.on_solve)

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

        for widget in (h1_lbl, self.h1_input, h2_lbl, self.h2_input, run_btn, save_btn):
            step_row.add_widget(widget)
        config_card.add_widget(step_row)
        root.add_widget(config_card)

        # Split output: Left = Formulation, Error Table, Interpretation; Right = Combined Plot
        split = BoxLayout(orientation="horizontal", spacing=12, size_hint_y=1.0)

        left_card = make_card(size_hint_x=0.47)
        left_title = Label(
            text="Model Formulation, Error Table & Interpretation",
            font_size=15,
            bold=True,
            color=(0.10, 0.21, 0.38, 1),
            size_hint_y=None,
            height=26,
            halign="left",
        )
        left_title.bind(size=left_title.setter("text_size"))
        left_card.add_widget(left_title)
        left_scroll, self.report_label = make_scrollable_label(
            "Click 'Solve & Compare' to compute analytical, Euler, and RK4 results.",
            font_size=12.5,
        )
        left_card.add_widget(left_scroll)
        split.add_widget(left_card)

        right_card = make_card(size_hint_x=0.53)
        self.plot_title_label = Label(
            text="Combined Analytical, Euler & RK4 Graph",
            font_size=14,
            bold=True,
            color=(0.10, 0.21, 0.38, 1),
            size_hint_y=None,
            height=24,
            halign="left",
        )
        self.plot_title_label.bind(size=self.plot_title_label.setter("text_size"))
        right_card.add_widget(self.plot_title_label)
        self.plot_image = Image(fit_mode="contain", opacity=0)
        right_card.add_widget(self.plot_image)
        split.add_widget(right_card)

        root.add_widget(split)
        self.add_widget(root)

        # Preload featured model (Newton's Law of Cooling) and display immediately.
        self.select_model("newton_cooling")

    def select_model(self, model_key: str):
        self.current_model_key = model_key
        spec = MODEL_SPECS[model_key]
        for key, btn in self.model_buttons.items():
            active = key == model_key
            btn.background_color = PRIMARY_BTN if active else (0.86, 0.90, 0.96, 1)
            btn.color = (1, 1, 1, 1) if active else TEXT_DARK

        self.params_row.clear_widgets()
        self.param_inputs.clear()
        for field_key, label_text, default_val in spec["fields"]:
            col = BoxLayout(orientation="vertical", spacing=2)
            lbl = Label(
                text=label_text,
                font_size=11,
                color=TEXT_MUTED,
                size_hint_y=None,
                height=20,
                halign="left",
                valign="middle",
            )
            lbl.bind(size=lbl.setter("text_size"))
            ti = TextInput(text=default_val, multiline=False, font_size=13, size_hint_y=None, height=34)
            self.param_inputs[field_key] = ti
            col.add_widget(lbl)
            col.add_widget(ti)
            self.params_row.add_widget(col)

        self.h1_input.text = spec["default_h1"]
        self.h2_input.text = spec["default_h2"]
        self.on_solve(None)

    def on_solve(self, _instance):
        params = {k: ti.text for k, ti in self.param_inputs.items()}
        res = self.solver.solve(
            self.current_model_key,
            params,
            self.h1_input.text,
            self.h2_input.text,
        )
        self.last_result = res

        if not res.success:
            self.report_label.text = f"Input / Solver Error:\n{res.error_message}"
            self.plot_image.opacity = 0
            return

        assumptions_txt = "\n".join(f"  - {item}" for item in res.assumptions)
        table_lines = [
            "Method | Step h | Final Value | Max Abs Error | Time of Max Err",
            "-" * 62,
        ]
        for run in res.runs:
            table_lines.append(
                f"{run.method_name:<6} | {run.step_size:<6g} | {run.final_value:<11.5f} | "
                f"{run.max_error:<13.4e} | t = {run.max_error_time:g}"
            )

        self.report_label.text = (
            f"Model: {res.model_name}\n"
            f"ODE Formulation:\n  {res.ode_formulation}\n\n"
            f"Assumptions:\n{assumptions_txt}\n\n"
            f"Analytical Solution:\n  {res.analytical_formula}\n"
            f"  {res.target_label}: {res.target_value:.4f} {res.target_unit}\n"
            f"  SciPy solve_ivp check diff: {res.scipy_max_diff:.2e}\n\n"
            f"Maximum Error Table:\n" + "\n".join(table_lines) + "\n\n"
            f"Accuracy Comparison:\n  {res.accuracy_explanation}\n\n"
            f"Real-World Meaning:\n  {res.interpretation}"
        )

        png_bytes, _ = plot_dynamics_comparison(res)
        load_png_into_image(self.plot_image, png_bytes)
        self.plot_title_label.text = f"{res.plot_title}"

    def on_save_graph(self, _instance):
        if self.last_result is None or not self.last_result.success:
            self.plot_title_label.text = "Run a valid model first before saving."
            return
        out_path = Path(f"outputs/graphs/part_c_{self.current_model_key}.png")
        plot_dynamics_comparison(self.last_result, save_path=out_path)
        self.plot_title_label.text = f"Saved high-DPI graph to {out_path.as_posix()}"
