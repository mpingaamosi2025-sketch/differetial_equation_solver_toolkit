from concurrent.futures import ThreadPoolExecutor
from io import BytesIO

from kivy.uix.screenmanager import Screen
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.label import Label
from kivy.uix.textinput import TextInput
from kivy.uix.button import Button
from kivy.uix.scrollview import ScrollView
from kivy.uix.image import Image
from kivy.clock import Clock
from kivy.core.image import Image as CoreImage
from kivy.graphics import Color, Rectangle

from engine.math_renderer import MathRenderer, MathRenderResult
from engine.separable_solver import SeparableSolver
from engine.step_generator import StepGenerator
from engine.verifier import Verifier
from engine.classifier import Classifier
from engine.linear_solver import FirstOrderLinearSolver
from engine.bernoulli_solver import BernoulliSolver

class HomeScreen(Screen):
    """
    Main screen for entering equations, viewing analysis, steps, and final answers.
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
        self.final_solution_text = ""
        self.original_eq_str = ""

        root_layout = BoxLayout(orientation='vertical', spacing=10, padding=15)
        
        with root_layout.canvas.before:
            Color(0.95, 0.96, 0.98, 1)
            self.bg_rect = Rectangle(size=root_layout.size, pos=root_layout.pos)
        root_layout.bind(size=self._update_bg, pos=self._update_bg)

        # Header Section
        header_layout = BoxLayout(orientation='vertical', size_hint_y=None, height=70, spacing=2)
        title_label = Label(text="Differential Equation Tutor", font_size=26, bold=True, color=(0.1, 0.2, 0.4, 1), size_hint_y=None, height=40)
        subtitle_label = Label(text="Learn First-Order Separable Differential Equations Step by Step", font_size=14, color=(0.4, 0.5, 0.6, 1), size_hint_y=None, height=25)
        header_layout.add_widget(title_label)
        header_layout.add_widget(subtitle_label)
        root_layout.add_widget(header_layout)

        # Equation Input Section
        input_card = BoxLayout(orientation='vertical', size_hint_y=None, height=140, spacing=8, padding=10)
        with input_card.canvas.before:
            Color(1, 1, 1, 1)
            self.card_bg = Rectangle(size=input_card.size, pos=input_card.pos)
        input_card.bind(size=self._update_card_bg, pos=self._update_card_bg)

        input_label = Label(text="Enter Differential Equation (e.g., dy/dx = 2*x*y):", font_size=14, color=(0.2, 0.2, 0.2, 1), size_hint_y=None, height=25, halign='left')
        input_label.bind(size=input_label.setter('text_size'))
        input_card.add_widget(input_label)

        row_input = BoxLayout(orientation='horizontal', size_hint_y=None, height=45, spacing=10)
        self.eq_input = TextInput(text="dy/dx = 2*x*y", font_size=16, multiline=False, size_hint_x=0.65)
        solve_btn = Button(text="Solve", background_color=(0.15, 0.5, 0.85, 1), color=(1, 1, 1, 1), bold=True, size_hint_x=0.175)
        solve_btn.bind(on_press=self.on_solve_clicked)
        clear_btn = Button(text="Clear", background_color=(0.7, 0.7, 0.7, 1), color=(1, 1, 1, 1), size_hint_x=0.175)
        clear_btn.bind(on_press=self.on_clear_clicked)
        
        row_input.add_widget(self.eq_input)
        row_input.add_widget(solve_btn)
        row_input.add_widget(clear_btn)
        input_card.add_widget(row_input)

        ex_label = Label(text="Examples: Click to populate", font_size=12, color=(0.5, 0.5, 0.5, 1), size_hint_y=None, height=20, halign='left')
        ex_label.bind(size=ex_label.setter('text_size'))
        input_card.add_widget(ex_label)

        row_examples = BoxLayout(orientation='horizontal', size_hint_y=None, height=35, spacing=5)
        examples = [
            "dy/dx = 2*x*y",
            "dy/dx = x/y",
            "dy/dx + 2*y = exp(x)",
            "dy/dx + 3*y = 6",
            "dy/dx - 2*y = x",
            "dy/dx + y = x*y**2",
        ]
        # Main Content Split: Analysis & Step-by-Step Solution
        content_split = BoxLayout(orientation='horizontal', spacing=15, size_hint_y=1.0)
        
        # Left Column: Equation Analysis
        analysis_box = BoxLayout(orientation='vertical', size_hint_x=0.35, spacing=5, padding=10)
        with analysis_box.canvas.before:
            Color(1, 1, 1, 1)
            self.an_bg = Rectangle(size=analysis_box.size, pos=analysis_box.pos)
        analysis_box.bind(size=self._update_an_bg, pos=self._update_an_bg)

        analysis_title = Label(text="Equation Analysis", font_size=16, bold=True, color=(0.1, 0.2, 0.4, 1), size_hint_y=None, height=30)
        analysis_box.add_widget(analysis_title)

        self.analysis_details_label = Label(text="Enter an equation and click Solve to view analysis details.", font_size=13, color=(0.3, 0.3, 0.3, 1), halign='left', valign='top')
        self.analysis_details_label.bind(size=self.analysis_details_label.setter('text_size'))
        analysis_box.add_widget(self.analysis_details_label)
        content_split.add_widget(analysis_box)

        # Right Column: Step-by-Step Solution & Final Answer
        right_box = BoxLayout(orientation='vertical', size_hint_x=0.65, spacing=10)
        
        step_card = BoxLayout(orientation='vertical', size_hint_y=0.6, spacing=8, padding=10)
        with step_card.canvas.before:
            Color(1, 1, 1, 1)
            self.step_bg = Rectangle(size=step_card.size, pos=step_card.pos)
        step_card.bind(size=self._update_step_bg, pos=self._update_step_bg)

        step_header_row = BoxLayout(orientation='horizontal', size_hint_y=None, height=35)
        self.step_title_label = Label(text="Step-by-Step Solution", font_size=16, bold=True, color=(0.1, 0.2, 0.4, 1), halign='left')
        self.step_title_label.bind(size=self.step_title_label.setter('text_size'))
        step_header_row.add_widget(self.step_title_label)
        self.method_btn = Button(
            text="Method: Automatic",
            size_hint_x=0.32,
            background_color=(0.85, 0.9, 0.95, 1),
            color=(0.1, 0.2, 0.3, 1),
        )
        self.method_btn.bind(on_press=self.on_cycle_method)
        step_header_row.add_widget(self.method_btn)
        step_card.add_widget(step_header_row)

        step_scroll = ScrollView(size_hint=(1, 1))
        self.step_scroll = step_scroll
        self.step_content = BoxLayout(
            orientation="vertical",
            size_hint_y=None,
            spacing=14,
            padding=(12, 16),
        )
        self.step_content.bind(minimum_height=self.step_content.setter("height"))
        self.step_content_label = Label(
            text="Steps will appear here after solving.",
            font_size=15,
            color=(0.2, 0.2, 0.2, 1),
            halign="left",
            valign="top",
            size_hint_y=None,
        )
        self.step_content_label.bind(
            width=lambda label, width: setattr(label, "text_size", (width, None))
        )
        self.step_content_label.bind(
            texture_size=lambda label, size: setattr(
                label, "height", max(36, size[1] + 8)
            )
        )
        self.step_equations = BoxLayout(
            orientation="vertical",
            size_hint_y=None,
            spacing=12,
        )
        self.step_equations.bind(
            minimum_height=self.step_equations.setter("height")
        )
        self.step_rule_label = Label(
            text="",
            font_size=12,
            color=(0.36, 0.42, 0.5, 1),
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

        nav_row = BoxLayout(orientation='horizontal', size_hint_y=None, height=40, spacing=10)
        self.prev_btn = Button(text="Previous Step", background_color=(0.3, 0.4, 0.5, 1), color=(1,1,1,1))
        self.prev_btn.bind(on_press=self.on_prev_step)
        self.next_btn = Button(text="Next Step", background_color=(0.3, 0.4, 0.5, 1), color=(1,1,1,1))
        self.next_btn.bind(on_press=self.on_next_step)
        nav_row.add_widget(self.prev_btn)
        nav_row.add_widget(self.next_btn)
        step_card.add_widget(nav_row)
        right_box.add_widget(step_card)

        final_card = BoxLayout(orientation='vertical', size_hint_y=0.4, spacing=5, padding=10)
        with final_card.canvas.before:
            Color(0.92, 0.98, 0.94, 1)
            self.final_bg = Rectangle(size=final_card.size, pos=final_card.pos)
        final_card.bind(size=self._update_final_bg, pos=self._update_final_bg)

        final_title = Label(text="Final Solution & Verification", font_size=15, bold=True, color=(0.1, 0.4, 0.2, 1), size_hint_y=None, height=25, halign='left')
        final_title.bind(size=final_title.setter('text_size'))
        final_card.add_widget(final_title)

        final_scroll = ScrollView(size_hint=(1, 1))
        self.final_scroll = final_scroll
        self.final_content = BoxLayout(
            orientation="vertical",
            size_hint_y=None,
            spacing=8,
            padding=(8, 8),
        )
        self.final_content.bind(minimum_height=self.final_content.setter("height"))
        self.final_equation = BoxLayout(
            orientation="vertical",
            size_hint_y=None,
            spacing=8,
        )
        self.final_equation.bind(
            minimum_height=self.final_equation.setter("height")
        )
        self.final_content_label = Label(
            text="Final answer and verification details will appear here.",
            font_size=13,
            color=(0.2, 0.3, 0.2, 1),
            halign="left",
            valign="top",
            size_hint_y=None,
        )
        self.final_content_label.bind(
            width=lambda label, width: setattr(label, "text_size", (width, None))
        )
        self.final_content_label.bind(
            texture_size=lambda label, size: setattr(
                label, "height", max(24, size[1] + 6)
            )
        )
        self.final_content.add_widget(self.final_equation)
        self.final_content.add_widget(self.final_content_label)
        final_scroll.add_widget(self.final_content)
        final_card.add_widget(final_scroll)

        right_box.add_widget(final_card)
        content_split.add_widget(right_box)
        root_layout.add_widget(content_split)
        self.add_widget(root_layout)

        for ex in examples:
            btn = Button(text=ex, font_size=11, background_color=(0.85, 0.9, 0.95, 1), color=(0.1, 0.2, 0.3, 1))
            btn.bind(on_press=lambda inst, e=ex: self.load_example(e))
            row_examples.add_widget(btn)
        input_card.add_widget(row_examples)
        root_layout.add_widget(input_card)

    def _update_bg(self, instance, value):
        self.bg_rect.size = instance.size
        self.bg_rect.pos = instance.pos

    def _update_card_bg(self, instance, value):
        self.card_bg.size = instance.size
        self.card_bg.pos = instance.pos

    def _update_an_bg(self, instance, value):
        self.an_bg.size = instance.size
        self.an_bg.pos = instance.pos

    def _update_step_bg(self, instance, value):
        self.step_bg.size = instance.size
        self.step_bg.pos = instance.pos

    def _update_final_bg(self, instance, value):
        self.final_bg.size = instance.size
        self.final_bg.pos = instance.pos

    def load_example(self, eq_str: str):
        self.eq_input.text = eq_str
        self.on_solve_clicked(None)

    def on_clear_clicked(self, instance):
        self.eq_input.text = ""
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
        self.method_btn.text = "Method: Automatic"

    def on_solve_clicked(self, instance):
        eq_str = self.eq_input.text.strip()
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

            if self.selected_method:
                method_key = class_res["method_registry"].solver_key(self.selected_method)
                solvers = {
                    "separable": self.solver,
                    "linear": self.linear_solver,
                    "bernoulli": self.bernoulli_solver,
                }
                steps, final_ans, success = solvers[method_key].solve(eq_str)
            else:
                steps, final_ans, success = self.solver.solve(eq_str)
        except Exception as e:
            steps, final_ans, success = [], f"Error: {e}", False
        self.current_steps = self.generator.prepare_steps(steps)
        self.current_step_index = 0
        self._final_render_id += 1
        self.final_equation.clear_widgets()

        try:
            parsed_eq, _, _ = self.solver.parser.parse_equation(eq_str)
            class_res = self.classifier.classify(parsed_eq)
            analysis_text = (
                f"Original Equation:\n{eq_str}\n\n"
                f"Equation Type:\n{class_res.get('equation_type', 'N/A')}\n\n"
                f"Independent Variable:\nx\n\n"
                f"Dependent Variable:\ny(x)\n\n"
                f"Selected Method:\n{class_res.get('method', 'N/A')}\n\n"
                f"Separable Verified:\n{'Yes' if class_res.get('is_separable', False) else 'No'}\n\n"
                f"Linear Verified:\n{'Yes' if class_res.get('is_linear', False) else 'No'}\n\n"
                f"Bernoulli Verified:\n{'Yes' if class_res.get('is_bernoulli', False) else 'No'}\n\n"
                f"Available Methods:\n{', '.join(class_res.get('methods', []))}\n\n"
                f"Selected Method:\n{self.selected_method or 'None'}"
            )
            self.analysis_details_label.text = analysis_text
        except Exception as e:
            self.analysis_details_label.text = f"Analysis Error: {str(e)}"

        if self.current_steps:
            self.display_current_step()
        else:
            self.step_content_label.text = "No steps generated."
            self.step_equations.clear_widgets()
            self.step_rule_label.text = ""

        if success:
            is_verif, verif_details = self.verifier.verify(eq_str, final_ans)
            if is_verif:
                final_display = (
                    f"Verification Status:\nVerified Successfully\n\n"
                    f"Verification Details:\n{verif_details}"
                )
            else:
                final_display = (
                    "The candidate shown below was not confirmed and is not being reported as solved.\n\n"
                    f"Verification Details:\n{verif_details}"
                )
            self.final_content_label.text = final_display
            self._render_final_answer(final_ans)
        else:
            self.final_content_label.text = f"Could not solve equation.\nFinal Status: {final_ans}"
            self.final_equation.clear_widgets()

    def on_cycle_method(self, instance):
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
        self.step_rule_label.text = (
            f"Rule: {step.mathematical_rule}"
            if step.mathematical_rule
            else ""
        )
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
        primary = self.math_renderer.render(
            step.expression,
            latex=step.rendered_expression,
        )
        results = [primary]
        if step.result and step.result != step.expression:
            try:
                result_latex = self.math_renderer.to_latex(step.result)
            except (TypeError, ValueError, SyntaxError):
                result_latex = None
            if result_latex and result_latex != primary.latex:
                results.append(
                    self.math_renderer.render(step.result, latex=result_latex)
                )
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
                    f"Mathematical notation could not be rendered: {exc}\n"
                    f"Expression: {step.expression}",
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
                lambda _dt: self._apply_final_render(
                    completed,
                    render_id,
                    expression,
                ),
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
                f"Mathematical notation could not be rendered: {exc}\n"
                f"Expression: {expression}",
            )
        self._populate_equation_box(self.final_equation, [render_result])
        self.final_scroll.scroll_y = 1

    def _populate_equation_box(self, container, results):
        container.clear_widgets()
        for result in results:
            if result.rendered:
                try:
                    texture = CoreImage(
                        BytesIO(result.image_data),
                        ext="png",
                    ).texture
                    image = Image(
                        texture=texture,
                        allow_stretch=True,
                        keep_ratio=True,
                        size_hint_y=None,
                        height=72,
                    )
                    texture_width, texture_height = texture.size

                    def fit_equation(widget, width, tex_width=texture_width, tex_height=texture_height):
                        if width > 0 and tex_height:
                            widget.height = min(
                                150,
                                max(48, width * tex_height / tex_width),
                            )

                    image.bind(width=fit_equation)
                    container.add_widget(image)
                    continue
                except Exception:
                    fallback_text = (
                        "Mathematical notation could not be displayed. "
                        "Showing the expression as text."
                    )
            else:
                fallback_text = result.fallback_text
            fallback = Label(
                text=fallback_text,
                font_size=13,
                color=(0.36, 0.3, 0.22, 1),
                halign="center",
                valign="middle",
                size_hint_y=None,
            )
            fallback.bind(
                width=lambda label, width: setattr(label, "text_size", (width, None))
            )
            fallback.bind(
                texture_size=lambda label, size: setattr(
                    label, "height", max(40, size[1] + 8)
                )
            )
            container.add_widget(fallback)

    def on_prev_step(self, instance):
        if not self.current_steps:
            return
        if self.current_step_index > 0:
            self.current_step_index -= 1
            self.display_current_step()

    def on_next_step(self, instance):
        if not self.current_steps:
            return
        if self.current_step_index < len(self.current_steps) - 1:
            self.current_step_index += 1
            self.display_current_step()
