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

## Pruebas

```powershell
python -m pytest
```
