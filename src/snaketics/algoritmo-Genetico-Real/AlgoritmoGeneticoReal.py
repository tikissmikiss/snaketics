import random


class Individuo:
    def __init__(self, genes):
         self.genes=genes
         self.fitness = 0

def decodificar_y_generar_poblacion():

    return None

def exploracion_explotacion_morfologico(g_i: float) -> float:
    a = -0.001
    c = 0.54
    b = -0.133
    d = 0.226
    if g_i <= c:
        return a + (b - a) * (g_i / c)
    else:
        return (d * (g_i - c)) / (1.0 - c)


def cruce_morfologico(padres: list[Individuo]) -> tuple[Individuo, Individuo]:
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

def reemplazo_elitista(poblacion_actual: list[Individuo], descendencia: list[Individuo], tam_elite: int = 4) -> list[Individuo]:
       poblacion_ordenada=sorted(poblacion_actual, key=lambda individuo: individuo.fitness, reverse=True)
       poblacion_elite=poblacion_ordenada[:tam_elite]
        
       espacio_restante= len(poblacion_actual) - len(poblacion_elite)
       nueva_poblacion= poblacion_elite + descendencia[:espacio_restante]

       return nueva_poblacion

def condicion_de_parada(generacion_actual: int, generacion_max: int):
        if generacion_actual>= generacion_max:
           return True

        return False

"""----------------------- BUCLE PRINCIPAL -----------------------"
poblacion=generacion_poblacion_inicial(100,10)
generacion=0
while True:

       " algoritmo_de_entrenamiento() "

      # if condicion_de_parada(generacion,100): (por terminar)
       # break

       descendencia = []
       while len(descendencia) < len(poblacion):
        padre1= seleccion_torneo(poblacion)
        padre2= seleccion_torneo(poblacion)
        hijo1, hijo2 = cruzar_dos_puntos(padre1, padre2)
        descendencia.append(mutacion_Individuos(hijo1))
        descendencia.append(mutacion_Individuos(hijo2))

poblacion=reemplazo_elitista(poblacion, descendencia)
generacion+=1"""