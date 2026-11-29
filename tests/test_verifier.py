import pytest
from engine.separable_solver import SeparableSolver
from engine.verifier import Verifier

def test_verifier():
    solver = SeparableSolver()
    verifier = Verifier()
    
    eq_str = "dy/dx = 2*x*y"
    _, final_ans, success = solver.solve(eq_str)
    assert success is True
    
    is_verif, details = verifier.verify(eq_str, final_ans)
    assert is_verif is True
    assert isinstance(details, str)
