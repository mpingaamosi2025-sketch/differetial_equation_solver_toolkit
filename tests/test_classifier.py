import pytest
from engine.parser import Parser
from engine.classifier import Classifier

def test_classifier_separable():
    parser = Parser()
    classifier = Classifier()
    
    eq, _, _ = parser.parse_equation("dy/dx = 2*x*y")
    res = classifier.classify(eq)
    assert res["is_valid"] is True
    assert res["is_separable"] is True
    assert res["method"] == "Separation of Variables"

    eq2, _, _ = parser.parse_equation("dy/dx = x/y")
    res2 = classifier.classify(eq2)
    assert res2["is_valid"] is True
    assert res2["is_separable"] is True

def test_classifier_non_separable_or_invalid():
    parser = Parser()
    classifier = Classifier()
    
    with pytest.raises(ValueError):
        parser.parse_equation("2*x*y") # invalid
