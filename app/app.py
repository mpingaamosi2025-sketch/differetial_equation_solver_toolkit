import os
from kivy.app import App
from kivy.uix.screenmanager import ScreenManager
from app.screens.home_screen import HomeScreen

class DifferentialEquationTutorApp(App):
    """
    Main Kivy Application class for Differential Equation Tutor.
    """
    def build(self):
        self.title = "Differential Equation Tutor"
        sm = ScreenManager()
        self.home_screen = HomeScreen(name='home')
        sm.add_widget(self.home_screen)
        return sm

if __name__ == '__main__':
    DifferentialEquationTutorApp().run()
