import random
import math
import re
import numpy as np
from snaketics.evaluator import evaluate_population, parameter_count
from snaketics.evaluator.evaluator import DEFAULT_GAMES

class Individuo:
    def __init__(self, genes):
         self.genes=genes
         self.fitness = 0.0

def generar_poblacion_inicial(tam_poblacion: int, arquitectura_str: str) -> list[Individuo]: #Los pesos se generan mediante Lecun normal, y los sesgos se inicializan a 0.0
        tam_individuo = parameter_count(arquitectura_str)
        ocultas = [len(bloque) for bloque in re.findall(r"n+", arquitectura_str)]
        capas = [304] + ocultas + [3]
        poblacion = []
        for _ in range(tam_poblacion):
            genes = []
            for i in range(len(capas) - 1):
                entradas, salidas = capas[i], capas[i + 1]
                alfa = 1.0 / math.sqrt(entradas)
                genes.extend(random.gauss(0.0, alfa) for _ in range(entradas * salidas))
                genes.extend([0.0] * salidas)
            assert len(genes) == tam_individuo, "Las capas no cuadran con parameter_count"
            poblacion.append(Individuo(genes))
        return poblacion

def exploracion_explotacion_morfologico(g_i: float) -> float: # Función de exploración y explotación morfológica 
    a = -0.001
    c = 0.54
    b = -0.133
    d = 0.226
    if g_i <= c:
        return a + (b - a) * (g_i / c)
    else:
        return (d * (g_i - c)) / (1.0 - c)

def seleccion_torneo(poblacion: list[Individuo], tam: int = 3, k: int = 3) -> list[Individuo]: # Función de selección por torneo
    seleccionados = []
    for _ in range(0, tam):
        grupo = random.choices(population=poblacion, k=k)
        seleccionados.append(max(grupo, key=lambda individuo: individuo.fitness))

    return seleccionados
     
def cruce_morfologico(padres: list[Individuo]) -> tuple[Individuo, Individuo]: # Función de cruce morfológico
    n = len(padres)
    if n % 2 == 0:
        raise ValueError("El cruce morfologico requiere un numero impar de padres")

    longitud = len(padres[0].genes)
    hijo1_genes: list[float] = []
    hijo2_genes: list[float] = []

    for i in range(longitud):
        columna = [padre.genes[i] for padre in padres]
        min_f = min(columna)
        max_f = max(columna)

        g_i = max_f - min_f

        phi = exploracion_explotacion_morfologico(g_i)
        g_imin = min_f + phi
        g_imax = max_f - phi

        o_i = random.uniform(g_imin, g_imax)
        o_prima_i = (min_f + max_f) - o_i

        hijo1_genes.append(o_i)
        hijo2_genes.append(o_prima_i)

    return Individuo(hijo1_genes), Individuo(hijo2_genes)

def mutacion(individuo: Individuo) -> Individuo: # Función de mutación por sustitución 
    if (len(individuo.genes) < 2):
        return Individuo(list(individuo.genes))
    gene_1 = random.randint(0, len(individuo.genes)-1)
    gene_2 = gene_1
    while (gene_2 == gene_1):
        gene_2 = random.randint(0, len(individuo.genes)-1)

    genes = list(individuo.genes)
    genes[gene_1] = individuo.genes[gene_2]
    genes[gene_2] = individuo.genes[gene_1]
    return Individuo(genes)

def mutacion_por_modificacion(individuo: Individuo) -> Individuo: # Función de mutación por modificación
    if not individuo.genes:
        return Individuo([])

    genes = list(individuo.genes)
    id = random.randint(0, len(genes) - 1)
    cambio = random.uniform(-0.2, 0.2)
    genes[id] = max(-1.0, min(1.0, genes[id] + cambio))
    return Individuo(genes)

def reemplazo_elitista(poblacion_actual: list[Individuo], descendencia: list[Individuo], tam_elite: int = 4) -> list[Individuo]: # Función de reemplazo elitista
       elite = sorted(poblacion_actual, key=lambda ind: ind.fitness, reverse=True)[:tam_elite]
       mejores_hijos = sorted(descendencia, key=lambda ind: ind.fitness, reverse=True)
       espacio_restante = len(poblacion_actual) - len(elite)
       return elite + mejores_hijos[:espacio_restante]

def condicion_de_parada(generacion_actual: int, generacion_max: int): # Función de condición de parada para el bucle principal del algoritmo genético
        if generacion_actual>= generacion_max:
           return True

        return False

"----------------------- BUCLE PRINCIPAL -----------------------"
def entrenamiento_red_neuronal(arquitectura_str: str, tam_poblacion: int = 20, 
                               generacion_max: int = 15, tam_elite: int = 4,
                               games: int = DEFAULT_GAMES) -> Individuo: # Función principal del algoritmo genético para entrenar una red neuronal
                               # games: partidas que juega cada individuo en cada evaluación
    
    poblacion = generar_poblacion_inicial(tam_poblacion, arquitectura_str)

    scores = evaluate_population(
        arquitectura_str,
        np.array([ind.genes for ind in poblacion], dtype=np.float32),
        games=games,
        seed=0,
    )
    for ind, score in zip(poblacion, scores):
        ind.fitness = float(score)

    generacion = 0

    while not condicion_de_parada(generacion, generacion_max):
        descendencia: list[Individuo] = []

        while len(descendencia) < len(poblacion):
            padres = seleccion_torneo(poblacion, tam=3, k=3)
            hijo1, hijo2 = cruce_morfologico(padres)

            #hijo1 = mutacion_por_modificacion(hijo1)
            #hijo2 = mutacion_por_modificacion(hijo2)

            descendencia.append(hijo1)
            if len(descendencia) < len(poblacion):
                descendencia.append(hijo2)

        scores_desc = evaluate_population(
            arquitectura_str,
            np.array([ind.genes for ind in descendencia], dtype=np.float32),
            games=games,
            seed=0,
        )
        for ind, score in zip(descendencia, scores_desc):
            ind.fitness = float(score)

        poblacion = reemplazo_elitista(poblacion, descendencia, tam_elite=tam_elite)
        generacion += 1

    scores_finales = evaluate_population(
        arquitectura_str,
        np.array([ind.genes for ind in poblacion], dtype=np.float32),
        games=games,
        seed=None,
    )
    for ind, score in zip(poblacion, scores_finales):
        ind.fitness = float(score)

    return max(poblacion, key=lambda ind: ind.fitness)