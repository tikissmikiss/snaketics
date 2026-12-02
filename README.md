# snaketics

Entorno de Snake compatible con Gymnasium.

## Instalación

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[test]"
```

## Uso

```python
from snaketics import SnakeEnv

env = SnakeEnv(width=10, height=10)
observation, info = env.reset(seed=42)
observation, reward, terminated, truncated, info = env.step(env.action_space.sample())
```

## Evaluador de redes

`snaketics.evaluator.evaluate_population` evalúa una población de redes
neuronales jugando a Snake. Guía de uso para el algoritmo genético:
[src/snaketics/evaluator/README.md](src/snaketics/evaluator/README.md).

## Pruebas

```powershell
python -m pytest
```
