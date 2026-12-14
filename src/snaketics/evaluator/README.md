# Evaluador

Construye la red neuronal de cada individuo a partir de la cadena de
arquitectura y de sus pesos, y la evalúa jugando a Snake (`SnakeEnv`,
tablero de 10x10). Devuelve el fitness de cada individuo.

Esta guía está pensada para quien implementa el algoritmo genético que
llama al evaluador.

## Uso rápido

```python
import numpy as np

from snaketics.evaluator import evaluate_population, parameter_count


def main():
    architecture = "R" + "n" * 8                # 304 -> 8 ReLU -> 3
    columns = parameter_count(architecture)     # 2467
    population = np.random.default_rng(0).normal(size=(200, columns)).astype(np.float32)

    fitness = evaluate_population(architecture, population, seed=2026)
    print(fitness.max())


if __name__ == "__main__":   # obligatorio, ver «Procesos»
    main()
```

## Interfaz

```python
evaluate_population(architecture, population, games=5, seed=None, workers=None) -> np.ndarray
parameter_count(architecture) -> int
shutdown() -> None
```

`parameter_count` devuelve el número de pesos y sesgos de la red de una
arquitectura, es decir, el número de columnas que debe tener `population`.
Lanza `ValueError` si la arquitectura no es válida.

| Parámetro | Descripción |
|---|---|
| `architecture` | Cadena con las capas ocultas de la red (ver «Arquitectura»). Todos los individuos de la llamada comparten arquitectura. |
| `population` | Matriz NumPy de forma `(individuos, parámetros)`. Cada fila son los pesos de un individuo (ver «Pesos»). Se convierte a `float32`. |
| `games` | Partidas que juega cada individuo. Por defecto 5. |
| `seed` | Semilla de la evaluación (ver «Fitness y semillas»). |
| `workers` | Número de procesos. Por defecto, tantos como CPUs lógicas tenga la máquina (`os.cpu_count()`). |

Devuelve un vector con el fitness de cada individuo, **en el mismo orden
que las filas de `population`**. Con una población vacía devuelve un
vector vacío.

Lanza `ValueError` si la arquitectura no es válida, si `population` no es
una matriz, si su número de columnas no coincide con el número de
parámetros de la red, o si `games` o `workers` son menores que 1.

## Arquitectura

La cadena describe **solo las capas ocultas**. La entrada (304 neuronas) y
la salida (3 neuronas, lineal) son fijas y las añade el evaluador.

Cada capa oculta es un símbolo de activación seguido de una `n` por
neurona. Debe haber al menos una capa oculta.

| Símbolo | Activación (PyTorch) |
|---|---|
| `S` | Sigmoid |
| `T` | Tanh |
| `R` | ReLU |
| `E` | ELU (parámetros por defecto) |
| `X` | LeakyReLU (parámetros por defecto) |
| `G` | GELU |
| `W` | SiLU |
| `M` | Mish |

Ejemplos:

- `"R" + "n" * 8` → 304 → 8 ReLU → 3
- `"T" + "n" * 16 + "R" + "n" * 8` → 304 → 16 Tanh → 8 ReLU → 3

## Pesos

Cada fila de `population` contiene los parámetros de la red en el orden
de PyTorch: capa a capa, de la entrada a la salida, primero la matriz de
pesos `weight` (forma `(salidas, entradas)`, aplanada por filas) y después
el vector de sesgos `bias`.

Número de parámetros: lo calcula `parameter_count(architecture)`. Para
cada conexión entre una capa de `a` neuronas y la siguiente de `b` hay
`a * b + b` parámetros; por ejemplo, para `"R" + "n" * 8`:
`304 * 8 + 8 + 8 * 3 + 3 = 2467`.

El evaluador no comprueba si hay `NaN` o `inf` en los pesos: el genético
no debe generarlos.

**Recomendación sobre la inicialización.** Con pesos iniciales N(0, 1),
las salidas de las redes profundas crecen mucho con cada capa (con 8
capas de 256 neuronas, mediana del orden de 10^8). La red sigue eligiendo
una acción, pero conviene escalar los pesos iniciales según el tamaño de
la capa (inicialización de Xavier o de He) en redes grandes.

## Fitness y semillas

- Cada individuo juega `games` partidas y su fitness es la **media** de las
  puntuaciones finales (`info["score"]` de `SnakeEnv`).
- **Todos los individuos de una llamada juegan las mismas partidas** (mismas
  semillas), para que la comparación entre ellos sea justa.
- Con `seed` fija, la misma población obtiene siempre el mismo fitness.
  Con `seed=None` se juegan partidas nuevas en cada llamada.
- El resultado **no depende de `workers`**: con la misma semilla se obtiene
  el mismo fitness con 1 proceso o con 16.
- Empates entre las salidas de la red: si «recto» está entre las acciones
  empatadas, se elige recto; si solo empatan izquierda y derecha, decide un
  sorteo que depende de la semilla de la partida.

## Procesos

La evaluación se reparte entre varios procesos. El reparto de la población
está en `evaluator.py` y la gestión del pool de procesos en `parallel.py`.
Hay que tener en cuenta:

1. **El script principal debe usar `if __name__ == "__main__":`.** Los
   procesos se crean con el método `spawn` (en Windows y en Linux), que
   importa de nuevo el script principal en cada proceso nuevo. Sin esa
   protección, cada proceso volvería a ejecutar el algoritmo genético.

   Va **solo en el punto de entrada del programa**: el fichero que se
   ejecuta directamente (`python run.py`, o el módulo de
   `python -m paquete.modulo`). Si la cadena de llamadas es
   «script de arranque → genético de arquitecturas → genético de pesos →
   evaluador», va en el script de arranque; los módulos intermedios no lo
   necesitan.

   ```python
   # run.py (punto de entrada)
   from mi_paquete.architecture_ga import evolve_architectures

   def main():
       ...  # leer la configuración y lanzar la evolución

   if __name__ == "__main__":
       main()
   ```

   Lo que sí deben cumplir **todos los módulos** (genético de
   arquitecturas, genético de pesos, etc.) es no hacer trabajo al
   importarse: a nivel de módulo solo imports, constantes y definiciones
   de funciones y clases. Cada proceso nuevo importa de nuevo el punto de
   entrada y, con él, todos los módulos que este importa; cualquier código
   suelto a nivel de módulo se ejecutaría una vez en cada proceso.

   Los tests con pytest no lo necesitan, porque pytest ya protege su
   punto de entrada.
2. **El pool es persistente.** Se crea en la primera llamada con más de un
   proceso y se reutiliza en las siguientes, así que el arranque de los
   procesos (cargar Python y PyTorch) solo se paga una vez. Ese arranque
   no es despreciable: en un equipo Windows con 16 CPUs lógicas tarda
   unos 5 s con 8 procesos y unos 14 s con 16, así que la primera
   generación tarda bastante más que las demás.
3. **Conviene usar siempre el mismo `workers`.** Si una llamada pide un
   número de procesos distinto del pool actual, el pool se cierra y se
   crea otro, y se vuelve a pagar el arranque.
4. **`shutdown()` es opcional.** El pool se cierra solo al terminar el
   programa. Llamarla sirve para liberar los procesos antes, por ejemplo
   al acabar la evolución si el programa sigue haciendo otras cosas.
5. **`workers=1` no crea procesos**: todo se evalúa en el proceso que
   llama. Es útil para depurar.
6. Si un proceso del pool muere, la llamada lanza `BrokenProcessPool` y
   el pool se descarta; la siguiente llamada crea uno nuevo.
7. En Windows, `ProcessPoolExecutor` admite como máximo 61 procesos. En
   máquinas con más CPUs lógicas hay que indicar `workers` explícitamente.

### Reparto del trabajo

La población se divide en un trozo por proceso, y cada trozo juega cada
partida en una tarea distinta (`workers × games` tareas). Cada tarea juega
su partida con todos los individuos del trozo a la vez, con una sola
llamada a las redes por paso.

Se eligió así tras medir con partidas de duración muy desigual (lo que
ocurre cuando la población empieza a converger): repartir por partida
reduce el tiempo entre un 25 y un 35 % cuando hay pocos individuos con
partidas muy largas, porque sus partidas se juegan a la vez en procesos
distintos en lugar de una detrás de otra.

### Tiempos orientativos

Con 200 individuos, 5 partidas y 8 procesos:

| Fase de la evolución | 304 → 8 → 3 | 304 → 3×256 → 3 |
|---|---:|---:|
| Pesos aleatorios (partidas cortas) | < 1 s | ~3 s |
| Avanzada (30 % de partidas de 1000–5000 pasos) | ~10 s | ~30 s |

Medido con `evaluate_population` y pesos aleatorios N(0, 1), con el pool
ya arrancado (equipo Windows con 16 CPUs lógicas):

| Red (individuos) | 1 proceso | 8 procesos | 16 procesos |
|---|---:|---:|---:|
| 304 → 8 → 3 (500) | 2,3 s | 0,5 s | 0,6 s |
| 304 → 3×256 → 3 (1000) | 38,6 s | 20,1 s | 17,7 s |
| 304 → 8×256 → 3 (1000) | 94,2 s | 47,0 s | 44,3 s |

Las redes grandes se aceleran menos (unas 2 veces) porque sus pesos se
envían a los procesos una vez por partida: con 1000 individuos de 3×256
son unos 4 GB por generación. Por la misma razón, pasar de 8 a 16
procesos apenas mejora.

El tiempo de evaluación **crece a medida que la población mejora**, porque
las partidas duran más. Crece también en proporción al tamaño de la
población y de la red.

## Dispositivo (CPU / GPU)

Las redes se ejecutan en CPU. El dispositivo está definido en un único
sitio, la constante `DEVICE` de `evaluator.py`, por si en algún momento
se quiere probar la GPU.
