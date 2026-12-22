"""Main Kivy application wiring the menu-driven ODE Solver Toolkit (Parts A–E)."""

import logging

# Keep Matplotlib font-manager debug logs quiet when Kivy configures root logging.
logging.getLogger("matplotlib").setLevel(logging.WARNING)

from kivy.app import App
from kivy.core.window import Window
from kivy.uix.screenmanager import FadeTransition, ScreenManager

from app.screens.home_screen import FirstOrderScreen
from app.screens.laplace_screen import LaplaceScreen
from app.screens.menu_screen import MenuScreen
from app.screens.numerical_screen import NumericalModelScreen
from app.screens.second_order_screen import SecondOrderScreen


class ODESolverToolkitApp(App):
    """Multi-screen menu-driven Kivy application for the GSU 07312 ODE Solver Toolkit."""

    def build(self):
        self.title = "ODE Solver Toolkit (GSU 07312)"
        Window.size = (1160, 740)

        sm = ScreenManager(transition=FadeTransition(duration=0.15))
        self.menu_screen = MenuScreen(name="menu")
        self.first_order_screen = FirstOrderScreen(name="first_order")
        self.second_order_screen = SecondOrderScreen(name="second_order")
        self.numerical_screen = NumericalModelScreen(name="numerical")
        self.laplace_screen = LaplaceScreen(name="laplace")

        sm.add_widget(self.menu_screen)
        sm.add_widget(self.first_order_screen)
        sm.add_widget(self.second_order_screen)
        sm.add_widget(self.numerical_screen)
        sm.add_widget(self.laplace_screen)
        sm.current = "menu"
        return sm


# Backward-compatible alias for any external imports referencing the original class name.
DifferentialEquationTutorApp = ODESolverToolkitApp


if __name__ == "__main__":
    ODESolverToolkitApp().run()
