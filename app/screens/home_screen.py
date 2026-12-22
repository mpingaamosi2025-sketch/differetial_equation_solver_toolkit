"""First-order ODE solver screen (Part A) with LaTeX step rendering, IVP support, and plotting."""

from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path

import sympy as sp
from kivy.clock import Clock
from kivy.core.image import Image as CoreImage
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.button import Button
from kivy.uix.image import Image
from kivy.uix.label import Label
from kivy.uix.scrollview import ScrollView
from kivy.uix.textinput import TextInput

from app.screens.base_screen import (
    NEUTRAL_BTN,
    PRIMARY_BTN,
    SECONDARY_BTN,
    SUCCESS_BG,
    TEXT_DARK,
    TEXT_MUTED,
    ToolkitScreen,
    make_card,
    make_scrollable_label,
)
from engine.bernoulli_solver import BernoulliSolver
from engine.classifier import Classifier
from engine.linear_solver import FirstOrderLinearSolver
from engine.math_renderer import MathRenderer, MathRenderResult
from engine.plotter import plot_ode_solution
from engine.separable_solver import SeparableSolver
from engine.step_generator import StepGenerator
from engine.verifier import Verifier


class HomeScreen(ToolkitScreen):
    """
    Part A screen for solving first-order separable, linear, and Bernoulli ODEs.
    Supports initial conditions y(x0)=y0, displays both general and particular
    solutions, verifies by substitution, renders LaTeX steps, and saves plots.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.solver = SeparableSolver()
        self.linear_solver = FirstOrderLinearSolver()
        self.bernoulli_solver = BernoulliSolver()
        self.available_methods = []
        self.selected_method = None
        self.generator = StepGenerator()
        self.math_renderer = MathRenderer()
        self._render_executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="math-render",
        )
        self._step_render_id = 0
        self._final_render_id = 0
        self.verifier = Verifier()
        self.classifier = Classifier()

        self.current_steps = []
        self.current_step_index = 0
        self.last_result = None
        self.original_eq_str = ""

        root_layout = self.build_root_layout(
            "Part A: First-Order ODE Solver",
            "Separable, Linear (Integrating Factor), and Bernoulli ODEs with Initial Conditions",
            show_back=True,
        )

        # Equation & Initial Condition Input Card (at the top)
        input_card = make_card(size_hint_y=None, height=136, spacing=6, padding=10)

        input_label = Label(
            text="Enter First-Order ODE (e.g., dy/dx = 2*x*y) and optional Initial Condition (e.g., y(0)=1):",
            font_size=13,
            color=TEXT_DARK,
            size_hint_y=None,
            height=20,
            halign="left",
        )
        input_label.bind(size=input_label.setter("text_size"))
        input_card.add_widget(input_label)

        row_input = BoxLayout(orientation="horizontal", size_hint_y=None, height=40, spacing=8)
        self.eq_input = TextInput(
            text="dy/dx + 2*y = exp(x)",
            font_size=15,
            multiline=False,
            size_hint_x=0.44,
        )
        ic_lbl = Label(text="IC:", size_hint_x=None, width=26, font_size=13, color=TEXT_DARK)
        self.ic_input = TextInput(
            text="y(0)=1",
            hint_text="optional e.g. y(0)=1",
            font_size=14,
            multiline=False,
            size_hint_x=0.20,
        )
        solve_btn = Button(
            text="Solve",
            background_normal="",
            background_color=PRIMARY_BTN,
            color=(1, 1, 1, 1),
            bold=True,
            size_hint_x=0.12,
        )
        solve_btn.bind(on_press=self.on_solve_clicked)
        clear_btn = Button(
            text="Clear",
            background_normal="",
            background_color=NEUTRAL_BTN,
            color=(1, 1, 1, 1),
            size_hint_x=0.10,
        )
        clear_btn.bind(on_press=self.on_clear_clicked)
        save_plot_btn = Button(
            text="Save Graph",
            background_normal="",
            background_color=SECONDARY_BTN,
            color=(1, 1, 1, 1),
            bold=True,
            font_size=12,
            size_hint_x=0.14,
        )
        save_plot_btn.bind(on_press=self.on_save_graph)

        for widget in (self.eq_input, ic_lbl, self.ic_input, solve_btn, clear_btn, save_plot_btn):
            row_input.add_widget(widget)
        input_card.add_widget(row_input)

        ex_label = Label(
            text="Examples (click to load & solve):",
            font_size=11.5,
            color=TEXT_MUTED,
            size_hint_y=None,
            height=18,
            halign="left",
        )
        ex_label.bind(size=ex_label.setter("text_size"))
        input_card.add_widget(ex_label)

        row_examples = BoxLayout(orientation="horizontal", size_hint_y=None, height=32, spacing=5)
        examples = [
            ("dy/dx = 2*x*y", "y(0)=3"),
            ("dy/dx + 2*y = exp(x)", "y(0)=1"),
            ("dy/dx + 3*y = 6", "y(0)=0"),
            ("dy/dx + y = x*y**2", "y(0)=1"),
            ("2*dy/dx + 4*y = 6", "y(0)=2"),
        ]
        for eq_ex, ic_ex in examples:
            btn = Button(
                text=f"{eq_ex}; {ic_ex}",
                font_size=11,
                background_normal="",
                background_color=(0.86, 0.90, 0.96, 1),
                color=TEXT_DARK,
            )
            btn.bind(on_press=lambda _inst, e=eq_ex, ic=ic_ex: self.load_example(e, ic))
            row_examples.add_widget(btn)
        input_card.add_widget(row_examples)
        root_layout.add_widget(input_card)

        # Main Content Split: Analysis & Step-by-Step Solution + Final Answer
        content_split = BoxLayout(orientation="horizontal", spacing=12, size_hint_y=1.0)

        # Left Column: Equation Analysis
        analysis_box = make_card(size_hint_x=0.34, spacing=6, padding=10)
        analysis_title = Label(
            text="Equation Analysis",
            font_size=15,
            bold=True,
            color=(0.10, 0.21, 0.38, 1),
            size_hint_y=None,
            height=26,
            halign="left",
        )
        analysis_title.bind(size=analysis_title.setter("text_size"))
        analysis_box.add_widget(analysis_title)

        an_scroll, self.analysis_details_label = make_scrollable_label(
            "Enter an equation and click Solve to view type, method, and verification summary.",
            font_size=12.5,
        )
        analysis_box.add_widget(an_scroll)
        content_split.add_widget(analysis_box)

        # Right Column: Step-by-Step Solution & Final Answer
        right_box = BoxLayout(orientation="vertical", size_hint_x=0.66, spacing=10)

        step_card = make_card(size_hint_y=0.56, spacing=6, padding=10)
        step_header_row = BoxLayout(orientation="horizontal", size_hint_y=None, height=34, spacing=8)
        self.step_title_label = Label(
            text="Step-by-Step Solution",
            font_size=15,
            bold=True,
            color=(0.10, 0.21, 0.38, 1),
            halign="left",
        )
        self.step_title_label.bind(size=self.step_title_label.setter("text_size"))
        step_header_row.add_widget(self.step_title_label)
        self.method_btn = Button(
            text="Method: Automatic",
            size_hint_x=0.36,
            font_size=12,
            background_normal="",
            background_color=(0.86, 0.90, 0.96, 1),
            color=TEXT_DARK,
        )
        self.method_btn.bind(on_press=self.on_cycle_method)
        step_header_row.add_widget(self.method_btn)
        step_card.add_widget(step_header_row)

        step_scroll = ScrollView(size_hint=(1, 1))
        self.step_scroll = step_scroll
        self.step_content = BoxLayout(
            orientation="vertical",
            size_hint_y=None,
            spacing=10,
            padding=(10, 10),
        )
        self.step_content.bind(minimum_height=self.step_content.setter("height"))
        self.step_content_label = Label(
            text="Steps will appear here after solving.",
            font_size=14,
            color=TEXT_DARK,
            halign="left",
            valign="top",
            size_hint_y=None,
        )
        self.step_content_label.bind(
            width=lambda label, width: setattr(label, "text_size", (width, None))
        )
        self.step_content_label.bind(
            texture_size=lambda label, size: setattr(label, "height", max(32, size[1] + 8))
        )
        self.step_equations = BoxLayout(orientation="vertical", size_hint_y=None, spacing=10)
        self.step_equations.bind(minimum_height=self.step_equations.setter("height"))
        self.step_rule_label = Label(
            text="",
            font_size=12,
            color=TEXT_MUTED,
            halign="left",
            valign="top",
            size_hint_y=None,
        )
        self.step_rule_label.bind(
            width=lambda label, width: setattr(label, "text_size", (width, None))
        )
        self.step_rule_label.bind(
            texture_size=lambda label, size: setattr(
                label, "height", size[1] + 6 if label.text else 0
            )
        )
        self.step_content.add_widget(self.step_content_label)
        self.step_content.add_widget(self.step_equations)
        self.step_content.add_widget(self.step_rule_label)
        step_scroll.add_widget(self.step_content)
        step_card.add_widget(step_scroll)

        nav_row = BoxLayout(orientation="horizontal", size_hint_y=None, height=36, spacing=10)
        self.prev_btn = Button(
            text="Previous Step",
            background_normal="",
            background_color=(0.28, 0.39, 0.52, 1),
            color=(1, 1, 1, 1),
        )
        self.prev_btn.bind(on_press=self.on_prev_step)
        self.next_btn = Button(
            text="Next Step",
            background_normal="",
            background_color=(0.28, 0.39, 0.52, 1),
            color=(1, 1, 1, 1),
        )
        self.next_btn.bind(on_press=self.on_next_step)
        nav_row.add_widget(self.prev_btn)
        nav_row.add_widget(self.next_btn)
        step_card.add_widget(nav_row)
        right_box.add_widget(step_card)

        # Final Solutions (General + Particular) & Verification Card
        final_card = make_card(bg_color=SUCCESS_BG, size_hint_y=0.44, spacing=4, padding=10)
        self.final_title_label = Label(
            text="General Solution, Particular Solution & Verification",
            font_size=14.5,
            bold=True,
            color=(0.08, 0.38, 0.20, 1),
            size_hint_y=None,
            height=24,
            halign="left",
        )
        self.final_title_label.bind(size=self.final_title_label.setter("text_size"))
        final_card.add_widget(self.final_title_label)

        final_scroll = ScrollView(size_hint=(1, 1))
        self.final_scroll = final_scroll
        self.final_content = BoxLayout(
            orientation="vertical",
            size_hint_y=None,
            spacing=8,
            padding=(6, 6),
        )
        self.final_content.bind(minimum_height=self.final_content.setter("height"))
        self.final_equation = BoxLayout(orientation="vertical", size_hint_y=None, spacing=8)
        self.final_equation.bind(minimum_height=self.final_equation.setter("height"))
        self.final_content_label = Label(
            text="General solution, particular solution, and verification details will appear here.",
            font_size=13,
            color=(0.12, 0.26, 0.16, 1),
            halign="left",
            valign="top",
            size_hint_y=None,
        )
        self.final_content_label.bind(
            width=lambda label, width: setattr(label, "text_size", (width, None))
        )
        self.final_content_label.bind(
            texture_size=lambda label, size: setattr(label, "height", max(24, size[1] + 6))
        )
        self.final_content.add_widget(self.final_equation)
        self.final_content.add_widget(self.final_content_label)
        final_scroll.add_widget(self.final_content)
        final_card.add_widget(final_scroll)

        right_box.add_widget(final_card)
        content_split.add_widget(right_box)
        root_layout.add_widget(content_split)
        self.add_widget(root_layout)

    def _combined_equation_string(self) -> str:
        eq_part = self.eq_input.text.strip()
        ic_part = self.ic_input.text.strip()
        if ic_part and ";" not in eq_part:
            return f"{eq_part}; {ic_part}"
        return eq_part

    def load_example(self, eq_str: str, ic_str: str = ""):
        self.eq_input.text = eq_str
        self.ic_input.text = ic_str
        self.selected_method = None
        self.on_solve_clicked(None)

    def on_clear_clicked(self, _instance):
        self.eq_input.text = ""
        self.ic_input.text = ""
        self.analysis_details_label.text = "Analysis cleared."
        self.step_title_label.text = "Step-by-Step Solution"
        self.step_content_label.text = "Steps will appear here after solving."
        self.final_content_label.text = "Final answer and verification details will appear here."
        self._step_render_id += 1
        self._final_render_id += 1
        self.step_equations.clear_widgets()
        self.final_equation.clear_widgets()
        self.current_steps = []
        self.current_step_index = 0
        self.available_methods = []
        self.selected_method = None
        self.last_result = None
        self.method_btn.text = "Method: Automatic"

    def on_solve_clicked(self, _instance):
        eq_str = self._combined_equation_string()
        if not eq_str:
            self.analysis_details_label.text = "Please enter a valid differential equation."
            return

        self.original_eq_str = eq_str

        try:
            parsed_eq, _, _ = self.solver.parser.parse_equation(eq_str)
            class_res = self.classifier.classify(parsed_eq)
            self.available_methods = class_res.get("methods", [])
            if not self.available_methods:
                self.selected_method = None
            elif self.selected_method not in self.available_methods:
                self.selected_method = class_res.get("default_method")
            self.method_btn.text = f"Method: {self.selected_method or 'None'}"

            solvers = {
                "separable": self.solver,
                "linear": self.linear_solver,
                "bernoulli": self.bernoulli_solver,
            }
            if self.selected_method:
                method_key = class_res["method_registry"].solver_key(self.selected_method)
                result = solvers[method_key].solve_detailed(eq_str)
            else:
                result = self.solver.solve_detailed(eq_str)
        except Exception as exc:
            self.analysis_details_label.text = f"Analysis Error:\n{exc}"
            self.step_content_label.text = "No steps generated."
            self.step_equations.clear_widgets()
            self.final_equation.clear_widgets()
            self.final_content_label.text = f"Could not solve equation.\nError: {exc}"
            self.last_result = None
            return

        self.last_result = result
        self.current_steps = self.generator.prepare_steps(result.steps)
        self.current_step_index = 0
        self._final_render_id += 1
        self.final_equation.clear_widgets()

        # Populate Equation Analysis panel (no duplicate fields).
        ic_display = (
            ", ".join(f"y({x0}) = {y0}" for x0, y0 in result.initial_conditions)
            if result.initial_conditions
            else "None (general solution only)"
        )
        self.analysis_details_label.text = (
            f"Original Input:\n  {eq_str}\n\n"
            f"Equation Type:\n  {class_res.get('equation_type', 'N/A')}\n\n"
            f"Initial Conditions:\n  {ic_display}\n\n"
            f"Active Solving Method:\n  {self.selected_method or 'None'}\n\n"
            f"Available Methods:\n  {', '.join(self.available_methods) or 'None'}\n\n"
            f"Classifications:\n"
            f"  Separable: {'Yes' if class_res.get('is_separable') else 'No'}\n"
            f"  Linear: {'Yes' if class_res.get('is_linear') else 'No'}\n"
            f"  Bernoulli: {'Yes' if class_res.get('is_bernoulli') else 'No'}"
        )

        if self.current_steps:
            self.display_current_step()
        else:
            self.step_content_label.text = "No steps generated."
            self.step_equations.clear_widgets()
            self.step_rule_label.text = ""

        if result.success:
            lines = [f"General Solution:\n  {result.general_solution}"]
            if result.particular_solution:
                lines.append(f"Particular Solution:\n  {result.particular_solution}")
            lines.append(
                f"Verification Status: {'Verified Successfully' if result.verified else 'Not Verified'}\n"
                f"  {result.verification_details}"
            )
            self.final_content_label.text = "\n\n".join(lines)
            self._render_final_answer(result.final_solution)
        else:
            self.final_content_label.text = f"Could not solve equation.\nReason: {result.error_message}"
            self.final_equation.clear_widgets()

    def on_save_graph(self, _instance):
        if self.last_result is None or not self.last_result.success:
            self.final_title_label.text = "Solve a first-order ODE before saving a graph."
            return
        try:
            sol_expr = self.solver.parser.parse_expression(
                self.last_result.final_solution, allow_solution=True
            )
            if isinstance(sol_expr, sp.Or):
                sol_expr = sol_expr.args[0]
            if not isinstance(sol_expr, sp.Equality):
                raise ValueError("Graph plotting requires an explicit solution y(x) = ...")
            y_rhs = sol_expr.rhs if sol_expr.lhs == self.solver.y else sol_expr.lhs
            out_path = Path("outputs/graphs/part_a_first_order.png")
            plot_ode_solution(
                y_rhs,
                self.solver.x,
                x_range=(-1.0, 3.0),
                title=f"First-Order ODE Solution: {self.original_eq_str}",
                xlabel="x (units)",
                ylabel="y(x) (units)",
                save_path=out_path,
            )
            self.final_title_label.text = f"Saved graph to {out_path.as_posix()}"
        except Exception as exc:
            self.final_title_label.text = f"Could not plot solution: {exc}"

    def on_cycle_method(self, _instance):
        if not self.available_methods:
            return
        if self.selected_method in self.available_methods:
            index = self.available_methods.index(self.selected_method)
            self.selected_method = self.available_methods[(index + 1) % len(self.available_methods)]
        else:
            self.selected_method = self.available_methods[0]
        self.method_btn.text = f"Method: {self.selected_method}"
        self.on_solve_clicked(None)

    def display_current_step(self):
        if not self.current_steps:
            return
        step = self.current_steps[self.current_step_index]
        self.step_title_label.text = f"Step {step.step_number} of {len(self.current_steps)}: {step.title}"
        self.step_content_label.text = step.explanation or step.operation
        self.step_rule_label.text = f"Rule: {step.mathematical_rule}" if step.mathematical_rule else ""
        self.step_equations.clear_widgets()
        self._step_render_id += 1
        render_id = self._step_render_id
        future = self._render_executor.submit(self._render_step_equations, step)
        future.add_done_callback(
            lambda completed: Clock.schedule_once(
                lambda _dt: self._apply_step_render(completed, step, render_id),
                0,
            )
        )
        self.step_scroll.scroll_y = 1

    def _render_step_equations(self, step):
        primary = self.math_renderer.render(step.expression, latex=step.rendered_expression)
        results = [primary]
        if step.result and step.result != step.expression:
            try:
                result_latex = self.math_renderer.to_latex(step.result)
            except (TypeError, ValueError, SyntaxError):
                result_latex = None
            if result_latex and result_latex != primary.latex:
                results.append(self.math_renderer.render(step.result, latex=result_latex))
        return results

    def _apply_step_render(self, future, step, render_id):
        if (
            render_id != self._step_render_id
            or not self.current_steps
            or self.current_steps[self.current_step_index] is not step
        ):
            return
        try:
            render_results = future.result()
        except Exception as exc:
            render_results = [
                MathRenderResult(
                    None,
                    None,
                    f"Mathematical notation could not be rendered: {exc}\nExpression: {step.expression}",
                )
            ]
        if render_results and render_results[0].latex:
            step.rendered_expression = render_results[0].latex
        self._populate_equation_box(self.step_equations, render_results)
        self.step_scroll.scroll_y = 1

    def _render_final_answer(self, expression):
        self._final_render_id += 1
        render_id = self._final_render_id
        future = self._render_executor.submit(self.math_renderer.render, expression)
        future.add_done_callback(
            lambda completed: Clock.schedule_once(
                lambda _dt: self._apply_final_render(completed, render_id, expression),
                0,
            )
        )

    def _apply_final_render(self, future, render_id, expression):
        if render_id != self._final_render_id:
            return
        try:
            render_result = future.result()
        except Exception as exc:
            render_result = MathRenderResult(
                None,
                None,
                f"Mathematical notation could not be rendered: {exc}\nExpression: {expression}",
            )
        self._populate_equation_box(self.final_equation, [render_result])
        self.final_scroll.scroll_y = 1

    def _populate_equation_box(self, container, results):
        container.clear_widgets()
        for result in results:
            if result.rendered:
                try:
                    texture = CoreImage(BytesIO(result.image_data), ext="png").texture
                    image = Image(
                        texture=texture,
                        allow_stretch=True,
                        keep_ratio=True,
                        size_hint_y=None,
                        height=68,
                    )
                    tex_w, tex_h = texture.size

                    def fit_equation(widget, width, tw=tex_w, th=tex_h):
                        if width > 0 and th:
                            widget.height = min(140, max(46, width * th / tw))

                    image.bind(width=fit_equation)
                    container.add_widget(image)
                    continue
                except Exception:
                    fallback_text = (
                        "Mathematical notation could not be displayed. Showing plain text."
                    )
            else:
                fallback_text = result.fallback_text
            fallback = Label(
                text=fallback_text,
                font_size=13,
                color=(0.36, 0.30, 0.22, 1),
                halign="center",
                valign="middle",
                size_hint_y=None,
            )
            fallback.bind(width=lambda label, width: setattr(label, "text_size", (width, None)))
            fallback.bind(
                texture_size=lambda label, size: setattr(label, "height", max(36, size[1] + 8))
            )
            container.add_widget(fallback)

    def on_prev_step(self, _instance):
        if self.current_steps and self.current_step_index > 0:
            self.current_step_index -= 1
            self.display_current_step()

    def on_next_step(self, _instance):
        if self.current_steps and self.current_step_index < len(self.current_steps) - 1:
            self.current_step_index += 1
            self.display_current_step()


FirstOrderScreen = HomeScreen
