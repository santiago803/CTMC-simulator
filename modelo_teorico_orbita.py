# Modelo teórico mediante cadenas de Markovde tiempo continuo (CTMC).

import numpy as np
from Funciones import Parametros_ini# Importamos los parámetros generales del sistema

# Obtenemos los parámetros del sistema.
parametros = Parametros_ini()

# Extraemos los parámetros necesarios para nuestro modelo.
N = parametros["N"]
M = parametros["M"]
lambda_llegada = parametros["lambda_llegada"]
mu = parametros["mu"]
nu = parametros["nu"]
theta = parametros["theta"]

# 1. ESPACIO DE ESTADOS
def generar_estados(N, M):

    # Lista donde guardaremos los estados.
    estados = []

    # Recorremos la cantidad de usuarios en la órbita.
    for n in range(M + 1):

        # Recorremos la cantidad de servidores ocupados.
        for i in range(N + 1):

            # Agregamos el estado (i, n) a la lista.
            estados.append((i, n))

    return estados

# 2. TRANSICIONES Y TASAS DEL SISTEMA
def generar_transiciones(i, n, N, M, lambda_llegada, mu, nu, theta):

    # Lista de estados destino y sus respectivas tasas.
    transiciones = []

    # 1. Llegada de un usuario nuevo.
    if i < N:

        # Existe un servidor libre.
        transiciones.append(((i + 1, n), lambda_llegada))

    elif n < M:

        # Todos los servidores están ocupados y el usuario ingresa a la órbita.
        transiciones.append(((i, n + 1), lambda_llegada))

    # 2. Finalización de un servicio.
    if i > 0:

        # Cualquiera de los i servidores puede terminar.
        transiciones.append(((i - 1, n), i * mu))

    # 3. Reintento exitoso desde la órbita.
    if n > 0 and i < N:

        # Un usuario sale de la órbita y ocupa un servidor.
        transiciones.append(((i + 1, n - 1), n * nu))

    # 4. Renuncia de un usuario de la órbita.
    if n > 0 and theta > 0:

        # El usuario abandona definitivamente el sistema.
        transiciones.append(((i, n - 1), n * theta))

    return transiciones

# 3. MATRIZ GENERADORA Q
def construir_matriz_Q(N, M, lambda_llegada, mu, nu, theta):

    # Generamos los estados del sistema.
    estados = generar_estados(N, M)
    cantidad = len(estados)

    # Asociamos cada estado con su posición en la matriz.
    indices = {}

    for posicion, estado in enumerate(estados):
        indices[estado] = posicion

    # Creamos una matriz cuadrada llena de ceros.
    Q = [[0.0 for j in range(cantidad)]
         for i in range(cantidad)]

    # Recorremos todos los estados.
    for fila, estado in enumerate(estados):
        i, n = estado

        transiciones = generar_transiciones(
            i, n, N, M, lambda_llegada, mu, nu, theta
        )

        tasa_total = 0.0

        # Asignamos las tasas de transición.
        for destino, tasa in transiciones:

            columna = indices[destino]
            Q[fila][columna] += tasa
            tasa_total += tasa

        # Calculamos el elemento de la diagonal.
        Q[fila][fila] = -tasa_total

    return Q, estados

# 4. PROBABILIDADES ESTACIONARIAS
def calcular_probabilidades(Q):

    # Convertimos la matriz Q en un arreglo de NumPy.
    matriz_Q = np.array(Q, dtype=float)

    cantidad = len(matriz_Q)

    # Transponemos la matriz generadora.
    A = matriz_Q.T.copy()

    # Incorporamos la condicion de normalizacion.
    A[-1, :] = 1.0

    # Creamos el vector de resultados.
    b = np.zeros(cantidad)

    b[-1] = 1.0

    # Resolvemos el sistema de ecuaciones.
    pi = np.linalg.solve(A, b)

    return pi

# 5. INDICADORES TEORICOS DEL SISTEMA
def calcular_indicadores(estados, pi, N, lambda_llegada, theta):

    media_orbita = 0.0
    prob_ocupacion = 0.0

    # Recorremos todos los estados y sus probabilidades.
    for j, estado in enumerate(estados):

        i, n = estado

        # Numero medio de usuarios en la orbita.
        media_orbita += n * pi[j]

        # Probabilidad de ocupacion completa.
        if i == N:
            prob_ocupacion += pi[j]

    # Fraccion de usuarios que renuncian.
    fraccion_renuncia = (theta * media_orbita) / lambda_llegada

    return media_orbita, prob_ocupacion, fraccion_renuncia

# Prueba de funcionamiento
if __name__ == "__main__":

    estados = generar_estados(N, M)

    print("Cantidad de estados:", len(estados))
    print("Primeros estados:", estados[:9])
    print("Último estado:", estados[-1])

    print("\nTransiciones desde el estado (1, 2):")

    transiciones = generar_transiciones(
        1, 2, N, M, lambda_llegada, mu, nu, theta
    )

    for destino, tasa in transiciones:
        print("Estado destino:", destino, "| Tasa:", tasa)



    print("\nMATRIZ GENERADORA Q")

    Q, estados = construir_matriz_Q(
        N, M, lambda_llegada, mu, nu, theta
    )

    print("Dimensiones:", len(Q), "x", len(Q[0]))

    posicion = estados.index((1, 2))

    print("Diagonal del estado (1, 2):",
          Q[posicion][posicion])

    # Verificamos que todas las filas sumen cero.
    error_maximo = max(abs(sum(fila)) for fila in Q)

    print("Error maximo en las filas:", error_maximo)

    if error_maximo < parametros["tolerancia"]:
        print("Matriz Q correcta")
    else:
        print("Error en la matriz Q")



    print("\nPROBABILIDADES ESTACIONARIAS")

    pi = calcular_probabilidades(Q)

    print("Cantidad de probabilidades:", len(pi))
    print("Suma de probabilidades:", sum(pi))

    print("\nPrimeros 9 estados:")

    for j in range(9):
        print(estados[j], ":", round(pi[j], 8))

    # Verificamos la ecuacion de equilibrio.
    equilibrio = pi @ np.array(Q)

    error_equilibrio = max(abs(equilibrio))

    print("\nError de equilibrio:", error_equilibrio)

    # Validamos las probabilidades estacionarias.
    if (error_equilibrio < parametros["tolerancia"]
        and abs(sum(pi) - 1) < parametros["tolerancia"]
        and min(pi) >= -parametros["tolerancia"]):

        print("Probabilidades estacionarias correctas")

    else:
        print("Error en las probabilidades estacionarias")



    print("\nINDICADORES TEORICOS")

    media_orbita, prob_ocupacion, fraccion_renuncia = calcular_indicadores(
        estados, pi, N, lambda_llegada, theta
    )

    print("Numero medio de usuarios en la orbita:",
          round(media_orbita, 6))

    print("Probabilidad de ocupacion completa:",
          round(prob_ocupacion * 100, 6), "%")

    print("Fraccion de usuarios que renuncian:",
          round(fraccion_renuncia * 100, 6), "%")