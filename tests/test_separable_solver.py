import pytest
from engine.separable_solver import SeparableSolver

def test_separable_solver_examples():
    solver = SeparableSolver()
    
    # Example 1: dy/dx = 2*x*y
    steps, final_ans, success = solver.solve("dy/dx = 2*x*y")
    assert success is True
    assert len(steps) > 0
    assert "y" in final_ans

    # Example 2: dy/dx = x/y
    steps2, final_ans2, success2 = solver.solve("dy/dx = x/y")
    assert success2 is True
    assert len(steps2) > 0

    # Example 4: dy/dx = y
    steps4, final_ans4, success4 = solver.solve("dy/dx = y")
    assert success4 is True
    assert len(steps4) > 0
