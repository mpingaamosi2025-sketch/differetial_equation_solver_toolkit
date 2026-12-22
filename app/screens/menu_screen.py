"""Main menu screen for the ODE Solver Toolkit (Part E.i)."""

from kivy.uix.boxlayout import BoxLayout
from kivy.uix.button import Button
from kivy.uix.gridlayout import GridLayout
from kivy.uix.label import Label

from app.screens.base_screen import (
    PRIMARY_BTN,
    SECONDARY_BTN,
    TEXT_DARK,
    TEXT_MUTED,
    ToolkitScreen,
    make_card,
)


class MenuScreen(ToolkitScreen):
    """Landing menu allowing the user to select any of the four ODE Toolkit modules."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        root = self.build_root_layout(
            "ODE Solver Toolkit (GSU 07312)",
            "Menu-Driven Differential Equations Solver, Verifier & Plotter",
            show_back=False,
        )

        intro_card = make_card(size_hint_y=None, height=64, padding=(14, 10))
        intro_lbl = Label(
            text=(
                "Select a module below to enter equation coefficients, forcing functions, and initial conditions. "
                "Every solver verifies its results symbolically or numerically and generates labelled graphs."
            ),
            font_size=13,
            color=TEXT_DARK,
            halign="left",
            valign="middle",
        )
        intro_lbl.bind(size=intro_lbl.setter("text_size"))
        intro_card.add_widget(intro_lbl)
        root.add_widget(intro_card)

        # 2x2 grid of the four assignment modules (Parts A, B, C, D).
        grid = GridLayout(cols=2, spacing=14, size_hint_y=1.0)
        modules = [
            (
                "Part A: First-Order ODE Solver",
                "Solve separable, linear, and Bernoulli first-order ODEs.\n"
                "Supports initial conditions y(x0)=y0, displays both general and particular solutions, "
                "verifies by substitution, and renders LaTeX steps & plots.",
                "Open First-Order Solver",
                "first_order",
                PRIMARY_BTN,
            ),
            (
                "Part B: Second-Order ODE Solver",
                "Solve constant-coefficient equations a*y'' + b*y' + c*y = f(x).\n"
                "Computes characteristic roots, classifies distinct real / repeated / complex cases, "
                "finds particular integrals, applies ICs, and verifies by substitution.",
                "Open Second-Order Solver",
                "second_order",
                (0.16, 0.36, 0.72, 1),
            ),
            (
                "Part C: Practical Dynamics & Numerical Solver",
                "Featured: Newton's Law of Cooling (plus Mixtures, Population & Vibration).\n"
                "Compares analytical solution against custom Euler and RK4 methods for two step sizes, "
                "plots all curves on one graph, and tabulates maximum errors.",
                "Open Dynamics & Numerical Solver",
                "numerical",
                SECONDARY_BTN,
            ),
            (
                "Part D: Laplace Transform IVP Solver",
                "Preloaded with y'' + 3y' + 2y = 2, y(0)=0, y'(0)=0 (and supports custom IVPs).\n"
                "Computes Laplace transform, Y(s), partial fractions, inverse transform y(t), "
                "long-term behaviour as t -> oo, and labelled plot for 0 <= t <= 6.",
                "Open Laplace Transform Solver",
                "laplace",
                (0.45, 0.25, 0.68, 1),
            ),
        ]

        for title, desc, btn_text, target_screen, btn_color in modules:
            card = make_card(spacing=10, padding=16)
            title_lbl = Label(
                text=title,
                font_size=17,
                bold=True,
                color=(0.10, 0.21, 0.38, 1),
                size_hint_y=None,
                height=30,
                halign="left",
                valign="middle",
            )
            title_lbl.bind(size=title_lbl.setter("text_size"))

            desc_lbl = Label(
                text=desc,
                font_size=13,
                color=TEXT_MUTED,
                halign="left",
                valign="top",
            )
            desc_lbl.bind(size=desc_lbl.setter("text_size"))

            open_btn = Button(
                text=btn_text,
                size_hint_y=None,
                height=44,
                font_size=14,
                bold=True,
                background_normal="",
                background_color=btn_color,
                color=(1, 1, 1, 1),
            )
            open_btn.bind(on_press=lambda _inst, scr=target_screen: self.navigate_to(scr))

            card.add_widget(title_lbl)
            card.add_widget(desc_lbl)
            card.add_widget(open_btn)
            grid.add_widget(card)

        root.add_widget(grid)

        # Footer action bar for one-click report graph & test-table export.
        footer = make_card(orientation="horizontal", size_hint_y=None, height=54, padding=(12, 8), spacing=12)
        self.status_lbl = Label(
            text="Ready. Choose any solver module above or export all report graphs & test table.",
            font_size=12,
            color=TEXT_MUTED,
            halign="left",
            valign="middle",
        )
        self.status_lbl.bind(size=self.status_lbl.setter("text_size"))

        export_btn = Button(
            text="Export Report Graphs & Test Table",
            size_hint_x=None,
            width=260,
            font_size=13,
            bold=True,
            background_normal="",
            background_color=(0.20, 0.32, 0.46, 1),
            color=(1, 1, 1, 1),
        )
        export_btn.bind(on_press=self.on_export_all)

        footer.add_widget(self.status_lbl)
        footer.add_widget(export_btn)
        root.add_widget(footer)

        self.add_widget(root)

    def on_export_all(self, _instance):
        try:
            from scripts.generate_outputs import generate_all_outputs

            summary = generate_all_outputs()
            self.status_lbl.text = (
                f"Exported {len(summary['graphs'])} graphs to outputs/graphs/ and "
                f"{summary['passed']}/{summary['total']} passing cases to outputs/test_table.md."
            )
        except Exception as exc:
            self.status_lbl.text = f"Export error: {exc}"
