"""Evaluación de redes neuronales jugando a Snake.

Guía de uso para el algoritmo genético: ver README.md en esta carpeta.
"""
from .evaluator import evaluate_population, parameter_count
from .parallel import shutdown

__all__ = ["evaluate_population", "parameter_count", "shutdown"]
