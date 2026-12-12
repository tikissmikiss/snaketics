# Scripts

Herramientas de experimentación y visualización sobre el evaluador de `snaketics`.
Ejecútalos siempre desde la raíz del repositorio. Para ver todas las opciones de
cualquiera de ellos: `python scripts/<script>.py --help`.

## Instalación

```bash
pip install -e ".[test]"
```

`train_rl.py` y `evolve_hybrid.py` además necesitan PyTorch. En una máquina sin GPU,
la versión solo CPU es suficiente:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

## Resumen

| Script | Para qué sirve | Salida por defecto |
|---|---|---|
| `watch_networks.py` | Genera una repetición HTML de las mejores redes de una población | `watch_networks.html` |
| `train_rl.py` | Entrena una red con PPO (aprendizaje por refuerzo) | `rl_snapshots.npy` |
| `evolve_networks.py` | Doble genético: arquitecturas (PGGG) + pesos | `evolved_population.npy` |
| `evolve_hybrid.py` | Genético de arquitecturas + entrenamiento PPO de cada una | `hybrid_snapshots.npy` y `hybrid_architectures/` |

`train_rl.py`, `evolve_networks.py` y `evolve_hybrid.py` producen ficheros `.npy`: una
matriz con una fila por individuo o instantánea y una columna por parámetro de la red.
`watch_networks.py` los reproduce.

## Cadena de arquitectura

Las redes se describen con la misma cadena que usa el evaluador: una secuencia de capas
ocultas, cada una formada por una letra de activación seguida de tantas `n` como
neuronas tenga. La entrada (304) y la salida (3, lineal) son fijas.

- Letras de activación: `S` sigmoide, `T` tanh, `R` ReLU, `E` ELU, `X` LeakyReLU,
  `G` GELU, `W` SiLU, `M` Mish (detalle en `src/snaketics/evaluator/README.md`).
- Ejemplos: `Rnnnnnnnn` = 304 → 8 ReLU → 3; `RnnnnTnnnn` = 304 → 4 ReLU → 4 tanh → 3.
- Para escribir cadenas largas en bash:

  ```bash
  A="R$(printf 'n%.0s' $(seq 64))R$(printf 'n%.0s' $(seq 64))"   # dos capas de 64
  ```

## `watch_networks.py`: ver jugar a las redes

Evalúa una población, elige los mejores individuos, vuelve a jugar sus partidas
grabando cada paso y escribe un HTML autocontenido con un reproductor (ábrelo en el
navegador).

```bash
# población aleatoria Normal(0, 1)
python scripts/watch_networks.py
python scripts/watch_networks.py --architecture RnnnnnnnnTnnnn --individuals 200 --top 5

# población guardada por otro script
python scripts/watch_networks.py --architecture <la misma con la que se entrenó> \
    --population rl_snapshots.npy --top 5 --output repeticion.html
```

| Opción | Defecto | Descripción |
|---|---|---|
| `--architecture` | `R` + 8 `n` | Capas ocultas. Debe coincidir con la de los pesos de `--population` |
| `--population` | — | `.npy` de pesos (individuos × parámetros). Sin él, población aleatoria |
| `--individuals` | 500 | Tamaño de la población aleatoria |
| `--top` | 10 | Cuántos de los mejores se graban |
| `--games` | 5 | Partidas por individuo |
| `--seed` | 2026 | Semilla de la población y las partidas |
| `--output` | `watch_networks.html` | Página generada |

## `train_rl.py`: entrenar con PPO

Entrena con PPO exactamente la red que construye el evaluador (3 logits: izquierda,
recto, derecha; al jugar se usa el argmax). El crítico es una red aparte, solo usada
al entrenar. Cada `--eval-every` actualizaciones evalúa la política con el fitness del
proyecto y guarda una instantánea de los pesos.

```bash
python scripts/train_rl.py --architecture RnnnnTnnnn --total-steps 5000000
python scripts/watch_networks.py --architecture RnnnnTnnnn --population rl_snapshots.npy --top 5
```

| Opción | Defecto | Descripción |
|---|---|---|
| `--architecture` | `R`+256 `n`+`R`+128 `n` | Capas ocultas |
| `--total-steps` | 3 000 000 | Pasos de juego en total |
| `--envs` | 32 | Partidas simultáneas |
| `--rollout` | 128 | Pasos por partida en cada actualización |
| `--epochs` / `--minibatches` | 4 / 4 | Pasadas y minilotes por lote de experiencia |
| `--lr` | 2.5e-4 | Tasa de aprendizaje inicial (decae a 0) |
| `--gamma` / `--gae-lambda` | 0.99 / 0.95 | Descuento y λ de GAE |
| `--clip` | 0.2 | Recorte de PPO |
| `--entropy` / `--value-coef` | 0.01 / 0.5 | Pesos de entropía y de la pérdida del crítico |
| `--death-penalty` | 1000 | Puntos que se restan al chocar |
| `--reward-scale` | 1/1000 | Factor que escala el reward |
| `--penalize-hunger` / `--no-penalize-hunger` | no | Los 100 pasos sin comer cuentan como muerte |
| `--hunger-cost` | 0 | Coste por paso sin comer, en lugar del +1 por moverse |
| `--hunger-terminal` / `--no-hunger-terminal` | no | Los 100 pasos sin comer terminan la partida sin penalización |
| `--eval-every` | 20 | Actualizaciones entre evaluaciones |
| `--eval-games` | 5 | Partidas por evaluación |
| `--seed` | 2026 | Semilla |
| `--output` | `rl_snapshots.npy` | Instantáneas de pesos, una por fila |

Una actualización consume `envs × rollout` pasos (por defecto 4096).

## `evolve_networks.py`: doble genético

Dos algoritmos evolutivos anidados:

1. **Arquitecturas** (PGGG): gramática de redes profundas, población inicial GBIM,
   cruce de Whigham, mutación GBM, selección por torneo, reemplazo estacionario y
   fitness penalizado por tamaño `f = α·score/1000 − (1−α)·parámetros/1000`.
2. **Pesos**: codificación real, selección por ruleta (SUS), cruce morfológico MMX,
   mutación de un gen y reemplazo estacionario por lotes.

Todas las evaluaciones usan las mismas partidas (semilla fija). Al final, la mejor red
se valida con partidas nuevas.

```bash
python scripts/evolve_networks.py                               # ambos genéticos
python scripts/evolve_networks.py --architecture Rnnnnnnnn      # solo pesos
python scripts/watch_networks.py --architecture <mejor> --population evolved_population.npy --top 5
```

Opciones generales:

| Opción | Defecto | Descripción |
|---|---|---|
| `--architecture` | — | Arquitectura fija: solo se ejecuta el genético de pesos |
| `--games` | 5 | Partidas por evaluación |
| `--validation-games` | 20 | Partidas nuevas para validar la mejor red |
| `--seed` | 2026 | Semilla |
| `--workers` | nº de CPUs | Procesos del evaluador |
| `--output` | `evolved_population.npy` | Población final de la mejor arquitectura |

Genético de pesos:

| Opción | Defecto | Descripción |
|---|---|---|
| `--weights-population` | 100 | Tamaño de la población (λ) |
| `--weights-generations` | 250 | Generaciones |
| `--replacement-rate` | 0.25 | Tasa de reemplazo Tg |
| `--parents` | 5 | Progenitores por cruce MMX (impar) |
| `--crossover-rate` / `--mutation-rate` | 1.0 / 0.05 | Probabilidades de cruce y mutación |
| `--weight-min` / `--weight-max` | −1 / 1 | Dominio de los pesos |
| `--phi-a`, `--phi-b`, `--phi-c`, `--phi-d` | −0.001, −0.133, 0.54, 0.226 | Parámetros de la función φ |

Genético de arquitecturas (compartido con `evolve_hybrid.py`):

| Opción | Defecto | Descripción |
|---|---|---|
| `--architecture-population` | 12 | Tamaño de la población |
| `--architecture-generations` | 10 | Generaciones |
| `--architecture-replacement-rate` | 0.34 | Tasa de reemplazo Tg |
| `--architecture-crossover-rate` | 1.0 | Probabilidad de cruce |
| `--architecture-mutation-rate` | 0.05 | Probabilidad de mutación |
| `--tournament` | 3 | Tamaño del torneo |
| `--max-depth` | 12 | Profundidad máxima D de los árboles |
| `--alpha` | 0.9 aquí / 0.99 en el híbrido | α del fitness penalizado |

La gramática usa bloques de 8 neuronas (`B ::= n^8`).

## `evolve_hybrid.py`: genético de arquitecturas + PPO

Igual que el genético de arquitecturas de `evolve_networks.py`, pero cada arquitectura
se entrena con PPO (`--ppo-steps` pasos) en lugar de con el genético de pesos. Cambios
respecto a los otros scripts:

- Bloques de `--neuron-block` neuronas (64 por defecto) y activaciones limitadas por
  `--activations` (solo `R` por defecto; p. ej. `RTS` permite ReLU, tanh y sigmoide).
- Durante el entrenamiento cada paso sin comer cuesta `--hunger-cost` puntos
  (10 por defecto) en lugar del +1 por moverse.
- El score de una arquitectura es el de su mejor instantánea de PPO evaluada en
  `--eval-games` partidas (las mismas para todas). `α` por defecto es 0.99.
- Cada arquitectura se guarda al terminar de entrenarse en `--snapshots-dir`
  (un `.npy` y una fila en `arquitecturas.csv`), así que puede verse sin esperar al final.

```bash
# búsqueda completa (larga: población × generaciones × --ppo-steps pasos)
python scripts/evolve_hybrid.py

# solo PPO sobre una arquitectura fija; prueba rápida (~10 s en 4 CPUs)
A="R$(printf 'n%.0s' $(seq 64))R$(printf 'n%.0s' $(seq 64))"
python scripts/evolve_hybrid.py --architecture "$A" --ppo-steps 40960 --output smoke.npy

python scripts/watch_networks.py --architecture "$A" --population smoke.npy --top 5
```

| Opción | Defecto | Descripción |
|---|---|---|
| `--architecture` | — | Arquitectura fija: solo PPO, sin genético |
| `--seed` | 2026 | Semilla del genético, de PPO y de las partidas |
| `--workers` | nº de CPUs | Procesos del evaluador en la validación |
| `--validation-games` | 20 | Partidas nuevas para validar la mejor red |
| `--output` | `hybrid_snapshots.npy` | Instantáneas de la mejor arquitectura |
| `--snapshots-dir` | `hybrid_architectures` | Carpeta con las instantáneas de cada arquitectura |
| `--ppo-steps` | 1 500 000 | Pasos de PPO por arquitectura |
| `--hunger-cost` | 10 | Puntos por paso sin comer durante el entrenamiento |
| `--eval-games` | 20 | Partidas para evaluar cada instantánea |
| `--parallel-architectures` | 4 | Arquitecturas entrenadas a la vez (un proceso cada una) |
| `--torch-threads` | 4 | Hilos de PyTorch por entrenamiento |
| `--neuron-block` | 64 | Neuronas por bloque de la gramática |
| `--activations` | `R` | Activaciones permitidas en capas ocultas |
| `--alpha` | 0.99 | α del fitness penalizado |

Además admite las opciones del genético de arquitecturas de la tabla anterior.

**Coste y paralelismo.** En un entorno de 4 CPUs, PPO va a unos 13 000 pasos/s, es decir,
~2 minutos por arquitectura con el valor por defecto. Con `--parallel-architectures 4` y
`--torch-threads 4` se lanzan 4 procesos con 4 hilos cada uno; en máquinas con pocas
CPUs conviene reducir `--torch-threads` (p. ej. a 1) para no sobresuscribir el procesador.

## Flujo típico

```bash
python scripts/train_rl.py --architecture Rnnnnnnnn --total-steps 500000
python scripts/watch_networks.py --architecture Rnnnnnnnn --population rl_snapshots.npy --top 5
# abre watch_networks.html en el navegador
```
