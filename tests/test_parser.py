import pytest
from engine.parser import Parser

def test_parser_valid_equations():
    parser = Parser()
    eq, x, y = parser.parse_equation("dy/dx = 2*x*y")
    assert eq is not None
    assert str(eq.lhs) == "dy/dx"
    assert str(eq.rhs) == "2*x*y(x)"

    eq2, _, _ = parser.parse_equation("y' = x/y")
    assert eq2 is not None

def test_parser_invalid_equations():
    parser = Parser()
    with pytest.raises(ValueError):
        parser.parse_equation("")
    with pytest.raises(ValueError):
        parser.parse_equation("2*x*y") # missing equals
    with pytest.raises(ValueError):
        parser.parse_equation("dy/dx = import os") # restricted function/module test
