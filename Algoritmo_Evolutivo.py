import random

class Individuo:
    def __init__(self, genes):
         self.genes=genes
         self.fitness = 0

"----------------------- FUNCIONES -----------------------"
def cruzar_dos_puntos(padre1: Individuo, padre2: Individuo) -> tuple[Individuo,Individuo]:
          longitud=len(padre1.genes)
          num1, num2 = sorted(random.sample(range(1,longitud),2))
          hijo_genes1 = padre1.genes[:num1] + padre2.genes[num1:num2] + padre1.genes[num2:]
          hijo_genes2 = padre2.genes[:num1] + padre1.genes[num1:num2] + padre2.genes[num2:]

          return Individuo(hijo_genes1), Individuo(hijo_genes2)
         
def mutacion_Individuos(descendencia: Individuo, prob_mutacion: float = 0.01)-> Individuo:
       hijo_mutado = []
       for bit in descendencia.genes:
         if random.random() < prob_mutacion:
          hijo_mutado.append(1 - bit)
         else:
          hijo_mutado.append(bit)

       return Individuo(hijo_mutado)

def reemplazo_elitista(poblacion_actual: list[Individuo], descendencia: list[Individuo], tam_elite: int = 4) -> list[Individuo]:
       poblacion_ordenada=sorted(poblacion_actual, key=lambda individuo: individuo.fitness, reverse=True)
       poblacion_elite=poblacion_ordenada[:tam_elite]
        
       espacio_restante= len(poblacion_actual) - len(poblacion_elite)
       nueva_poblacion= poblacion_elite + descendencia[:espacio_restante]

       return nueva_poblacion

def seleccion_torneo(individuos: list[Individuo], tam_seleccion: int = 3) -> Individuo:
       competidores=random.sample(individuos, tam_seleccion)
       seleccionado=max(competidores, key=lambda individuo: individuo.fitness)

       return seleccionado

def generacion_poblacion_inicial(tam_poblacion: int, longitud_genes: int) -> list[Individuo]:
       poblacion = []
       for _ in range(tam_poblacion):
          genes = []
          for j in range(longitud_genes):
              gen = random.randint(0,1)
              genes.append(gen)
          poblacion.append(Individuo(genes))
       return poblacion

def condicion_de_parada(generacion_actual: int, generacion_max: int):
        if generacion_actual>= generacion_max:
           return True

        return False

"----------------------- BUCLE PRINCIPAL -----------------------"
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
generacion+=1

       