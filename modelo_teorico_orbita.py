# Modelo teórico mediante cadenas de Markovde tiempo continuo (CTMC).

import numpy as np
import matplotlib.pyplot as plt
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
    Q = np.zeros((cantidad, cantidad))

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

    matriz_Q = np.array(Q, dtype=float)

    cantidad = len(matriz_Q)

    A = matriz_Q.T.copy()
    A[-1, :] = 1.0
    b = np.zeros(cantidad)
    b[-1] = 1.0
    pi = np.linalg.solve(A, b)

    # Verificamos que no existan probabilidades
    # negativas fuera de la tolerancia.
    tolerancia = parametros["tolerancia"]

    if min(pi) < -tolerancia:
        raise ValueError("Probabilidades estacionarias invalidas")

    # Corregimos errores pequeños de precision numerica.
    pi = np.maximum(pi, 0.0)

    # Normalizamos nuevamente.
    pi = pi / sum(pi)

    # Verificamos que se conserve el equilibrio.
    if max(abs(pi @ matriz_Q)) > tolerancia:
        raise ValueError("No se cumple el equilibrio estacionario")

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

# 6. VALIDACION DEL TRUNCAMIENTO
def probabilidad_limite(estados, pi, M):

    prob_limite = 0.0

    # Recorremos todos los estados del sistema.
    for j, estado in enumerate(estados):

        i, n = estado

        # Sumamos las probabilidades de los estados
        # donde la orbita alcanza su limite.
        if n == M:
            prob_limite += pi[j]

    return prob_limite

# 7. RESOLUCION GENERAL DEL MODELO TEORICO
def resolver_modelo(N, M, lambda_llegada, mu, nu, theta,
                    tolerancia):

    # Verificamos la estabilidad del sistema sin renuncia.
    if theta == 0 and lambda_llegada >= N * mu:
        raise ValueError("El sistema sin renuncia es inestable")

    if theta == 0 and nu <= 0:
        raise ValueError("No existe equilibrio sin reintentos")

    while M <= 400:

        # Modelo con el truncamiento actual.
        Q, estados = construir_matriz_Q(
            N, M, lambda_llegada, mu, nu, theta
        )

        pi = calcular_probabilidades(Q)

        indicadores = calcular_indicadores(
            estados, pi, N, lambda_llegada, theta
        )

        prob_limite = probabilidad_limite(estados, pi, M)

        # Modelo con un truncamiento mayor.
        M_ampliado = M + 50

        Q2, estados2 = construir_matriz_Q(
            N, M_ampliado, lambda_llegada, mu, nu, theta
        )

        pi2 = calcular_probabilidades(Q2)

        indicadores2 = calcular_indicadores(
            estados2, pi2, N, lambda_llegada, theta
        )

        # Comparamos los indicadores.
        diferencia = max(
            abs(x - y)
            for x, y in zip(indicadores, indicadores2)
        )

        # Verificamos el equilibrio de ambas distribuciones.
        error = max(
            abs(pi @ np.array(Q)).max(),
            abs(pi2 @ np.array(Q2)).max()
        )

        normalizacion = max(
            abs(sum(pi) - 1),
            abs(sum(pi2) - 1)
        )

        if (abs(prob_limite) < tolerancia
            and diferencia < tolerancia
            and error < tolerancia
            and normalizacion < tolerancia
            and min(pi) >= -tolerancia
            and min(pi2) >= -tolerancia):

            return {
                "M": M,
                "media_orbita": indicadores[0],
                "prob_ocupacion": indicadores[1],
                "fraccion_renuncia": indicadores[2],
                "prob_limite": prob_limite
            }

        # Si no es suficiente, aumentamos el truncamiento.
        M += 50

    raise ValueError("Se requiere un truncamiento mayor")

# 8. MODELO TEORICO DE UN SERVIDOR SIN RENUNCIA

def media_orbita_un_servidor(lambda_llegada, mu, nu):

    rho = lambda_llegada / mu

    # La formula solo es valida para un sistema estable.
    if rho >= 1 or nu <= 0:
        return float("inf")

    media_orbita = (
        (rho ** 2 / (1 - rho))
        * (1 + mu / nu)
    )

    return media_orbita

# 9. DIAGRAMA DE LA CADENA DE MARKOV
def graficar_CTMC(N, lambda_llegada, mu, nu, theta):

    # Mostramos los primeros tres niveles de la orbita.
    niveles = 2

    estados = generar_estados(N, niveles)

    fig, ax = plt.subplots(figsize=(14, 7))

    # Dibujamos las transiciones.
    for i, n in estados:

        transiciones = generar_transiciones(
            i, n, N, niveles,
            lambda_llegada, mu, nu, theta
        )

        for destino, tasa in transiciones:

            j, m = destino

            # Coordenadas del estado inicial y final.
            x1, y1 = i * 3, -n * 2.5
            x2, y2 = j * 3, -m * 2.5

            # Identificamos cada tipo de transicion.
            if j == i + 1 and m == n:
                etiqueta = r"$\lambda$"
                color = "blue"

            elif j == i and m == n + 1:
                etiqueta = r"$\lambda$"
                color = "blue"

            elif j == i - 1:
                etiqueta = rf"${i}\mu$"
                color = "green"

            elif j == i + 1 and m == n - 1:
                etiqueta = rf"${n}\nu$"
                color = "purple"

            else:
                etiqueta = rf"${n}\theta$"
                color = "red"

            # Dibujamos la flecha.
            ax.annotate(
                "",
                xy=(x2, y2),
                xytext=(x1, y1),
                arrowprops=dict(
                    arrowstyle="->",
                    color=color,
                    shrinkA=17,
                    shrinkB=17,
                    connectionstyle="arc3,rad=0.15"
                )
            )

            # Posicion de la etiqueta.
            dx = x2 - x1
            dy = y2 - y1

            distancia = np.sqrt(dx**2 + dy**2)

            ax.text(
                (x1 + x2) / 2 + 0.35 * dy / distancia,
                (y1 + y2) / 2 - 0.35 * dx / distancia,
                etiqueta,
                color=color,
                ha="center",
                va="center",
                fontsize=11
            )

    # Dibujamos los estados.
    for i, n in estados:

        x = i * 3
        y = -n * 2.5

        ax.scatter(
            x, y,
            s=1000,
            color="white",
            edgecolor="black",
            zorder=3
        )

        ax.text(
            x, y, f"({i},{n})",
            ha="center",
            va="center",
            zorder=4
        )

    # Indicamos que la cadena continua.
    for i in range(N + 1):
        ax.text(i * 3, -6.2, "...",
                ha="center", fontsize=16)

    ax.set_title(f"CTMC del sistema con orbita - N={N}, theta={theta}")

    ax.set_xlim(-1, N * 3 + 1)
    ax.set_ylim(-7, 1)

    ax.axis("off")

    plt.tight_layout()

# 10. EFECTO TEORICO DE LA TASA DE REINTENTO

def analizar_reintentos(N, M, lambda_llegada, mu, theta,
                        valores_nu, tolerancia):

    medias_sin_renuncia = []
    medias_con_renuncia = []

    filas_reintentos = []

    for valor_nu in valores_nu:

        # Sistema sin renuncia.
        resultado_sin = resolver_modelo(
            N, M, lambda_llegada, mu,
            valor_nu, 0.0, tolerancia
        )

        # Sistema con renuncia.
        resultado_con = resolver_modelo(
            N, M, lambda_llegada, mu,
            valor_nu, theta, tolerancia
        )

        media_sin = resultado_sin["media_orbita"]
        media_con = resultado_con["media_orbita"]

        medias_sin_renuncia.append(media_sin)
        medias_con_renuncia.append(media_con)

        # Guardamos los resultados para la tabla.
        filas_reintentos.append([
            f"{valor_nu:.3f}",
            f"{media_sin:.6f}",
            f"{media_con:.6f}",
            resultado_sin["M"],
            resultado_con["M"]
        ])

        # Indicamos el progreso de los calculos.
        print(f"Reintento nu = {valor_nu:.3f}: calculado")

    return (
        medias_sin_renuncia,
        medias_con_renuncia,
        filas_reintentos
    )

# GRAFICA TEORICA DEL EFECTO DEL REINTENTO
def graficar_reintentos(valores_nu, medias_sin, medias_con):

    plt.figure(figsize=(10, 6))

    plt.plot(
        valores_nu, medias_sin,
        "o-", label="Sin renuncia"
    )

    plt.plot(
        valores_nu, medias_con,
        "s-", label="Con renuncia"
    )

    plt.xscale("log")

    plt.xlabel("Tasa de reintento (reintentos/min)")
    plt.ylabel("Numero medio de usuarios en la orbita")

    plt.title("Efecto teorico de la tasa de reintento")

    plt.grid(True)
    plt.legend()
    plt.tight_layout()


# 11. ANALISIS TEORICO DE LOS CASOS LIMITE
def calcular_erlang_B(N, A):

    B = 1.0

    for i in range(1, N + 1):
        B = (A * B) / (i + A * B)

    return B


def media_cola_limite(N, lambda_llegada, mu, theta):

    # Pesos estacionarios del modelo con cola.
    pesos = [1.0]

    for k in range(1, 1001):

        tasa_salida = (
            min(k, N) * mu
            + max(0, k - N) * theta
        )

        pesos.append(
            pesos[-1] * lambda_llegada / tasa_salida
        )

    # Normalizamos las probabilidades.
    total = sum(pesos)

    probabilidades = [peso / total for peso in pesos]

    media_cola = 0.0

    for k, probabilidad in enumerate(probabilidades):

        media_cola += max(0, k - N) * probabilidad

    return media_cola


def calcular_limites(N, lambda_llegada, mu, theta):

    A = lambda_llegada / mu

    B = calcular_erlang_B(N, A)

    print("\nCASOS LIMITE")

    print("\nCuando nu tiende a infinito:")

    print("Sin renuncia - Erlang C:",
          media_cola_limite(N, lambda_llegada, mu, 0))

    print("Con renuncia - Erlang A:",
          media_cola_limite(N, lambda_llegada, mu, theta))

    print("\nCuando nu tiende a cero:")

    print("Sin renuncia: la orbita tiende a infinito")

    print("Con renuncia:",
          lambda_llegada * B / theta)



# 12. PRESENTACION DE RESULTADOS EN TABLAS
def imprimir_tabla(titulo, encabezados, filas):

    # Convertimos todos los datos a texto.
    filas = [[str(dato) for dato in fila] for fila in filas]

    # Calculamos el ancho necesario para cada columna.
    anchos = []

    for j in range(len(encabezados)):

        ancho = len(encabezados[j])

        for fila in filas:
            ancho = max(ancho, len(fila[j]))

        anchos.append(ancho)

    # Construimos la linea divisoria.
    separador = "+" + "+".join(
        "-" * (ancho + 2) for ancho in anchos
    ) + "+"

    print("\n" + titulo)
    print(separador)

    # Imprimimos los encabezados.
    print("| " + " | ".join(
        encabezados[j].ljust(anchos[j])
        for j in range(len(encabezados))
    ) + " |")

    print(separador)

    # Imprimimos las filas de datos.
    for fila in filas:

        print("| " + " | ".join(
            fila[j].ljust(anchos[j])
            for j in range(len(encabezados))
        ) + " |")

    print(separador)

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



    print("\nVALIDACION DEL TRUNCAMIENTO")

    tolerancia = parametros["tolerancia"]

    # Probabilidad de alcanzar el truncamiento actual.
    prob_limite = probabilidad_limite(estados, pi, M)

    print("Truncamiento actual:", M)
    print("Probabilidad de alcanzar el limite:", prob_limite)

    # Aumentamos el truncamiento.
    M_ampliado = M + 50

    Q_ampliada, estados_ampliados = construir_matriz_Q(
        N, M_ampliado, lambda_llegada, mu, nu, theta
    )

    # Calculamos las nuevas probabilidades.
    pi_ampliada = calcular_probabilidades(Q_ampliada)

    # Validamos la nueva distribucion estacionaria.
    error_ampliado = max(abs(pi_ampliada @ np.array(Q_ampliada)))

    estacionaria_valida = (
        error_ampliado < tolerancia
        and abs(sum(pi_ampliada) - 1) < tolerancia
        and min(pi_ampliada) >= -tolerancia
    )

    # Calculamos los indicadores con el nuevo truncamiento.
    media_ampliada, ocupacion_ampliada, renuncia_ampliada = calcular_indicadores(
        estados_ampliados, pi_ampliada, N, lambda_llegada, theta
    )

    # Calculamos las diferencias absolutas.
    diferencia_media = abs(media_orbita - media_ampliada)

    diferencia_ocupacion = abs(prob_ocupacion - ocupacion_ampliada)

    diferencia_renuncia = abs(fraccion_renuncia - renuncia_ampliada)

    print("\nTruncamiento ampliado:", M_ampliado)
    print("Diferencia media orbita:", diferencia_media)
    print("Diferencia probabilidad ocupacion:", diferencia_ocupacion)
    print("Diferencia fraccion renuncia:", diferencia_renuncia)

    # Verificamos si el truncamiento es suficiente.
    if (abs(prob_limite) < tolerancia
        and diferencia_media < tolerancia
        and diferencia_ocupacion < tolerancia
        and diferencia_renuncia < tolerancia
        and estacionaria_valida):

        print("Truncamiento suficiente")

    else:
        print("Se requiere revisar o aumentar el truncamiento")




    # MODELO GENERAL SIN RENUNCIA
    print("\nMODELO TEORICO SIN RENUNCIA")

    resultado_sin = resolver_modelo(
        N, M, lambda_llegada, mu, nu,
        parametros["theta_sin_renuncia"],
        parametros["tolerancia"]
    )

    print("Truncamiento utilizado:", resultado_sin["M"])

    print("Media orbita:",
          round(resultado_sin["media_orbita"], 6))

    print("Probabilidad de ocupacion:",
          round(resultado_sin["prob_ocupacion"] * 100, 6), "%")

    print("Fraccion de renuncia:",
          resultado_sin["fraccion_renuncia"])

    # MODELO DE UN SERVIDOR SIN RENUNCIA
    print("\nMODELO DE UN SERVIDOR")

    media_formula = media_orbita_un_servidor(
        lambda_llegada, mu, nu
    )

    print("Carga relativa:", lambda_llegada / mu)

    if media_formula == float("inf"):
        print("Sistema oficial de un servidor inestable")
        print("No existe una media estacionaria finita")
    else:
        print("Media teorica:", media_formula)

    # VALIDACION CON EL EJEMPLO ESTABLE DE CLASE
    print("\nVALIDACION CON EJEMPLO DE CLASE")

    lambda_ejemplo = 0.8
    mu_ejemplo = 1.0
    nu_ejemplo = 0.5

    media_formula = media_orbita_un_servidor(
        lambda_ejemplo, mu_ejemplo, nu_ejemplo
    )

    resultado_ejemplo = resolver_modelo(
        parametros["N_modelo_teorico"],
        M,
        lambda_ejemplo,
        mu_ejemplo,
        nu_ejemplo,
        0.0,
        parametros["tolerancia"]
    )

    print("Resultado mediante formula:", media_formula)

    print("Resultado mediante CTMC:",
          resultado_ejemplo["media_orbita"])

    print("Diferencia absoluta:",
          abs(media_formula - resultado_ejemplo["media_orbita"]))

    # DIAGRAMA DE LA CTMC
    graficar_CTMC(
        N, lambda_llegada, mu, nu, theta
    )

    # ANALISIS TEORICO DE REINTENTOS
    valores_nu = parametros["valores_nu"]

    medias_sin, medias_con, filas_reintentos = analizar_reintentos(
        N, M, lambda_llegada, mu, theta,
        valores_nu, parametros["tolerancia"]
    )

    graficar_reintentos(
        valores_nu, medias_sin, medias_con
    )

    # ANALISIS DE LOS CASOS LIMITE
    calcular_limites(
        N, lambda_llegada, mu, theta
    )



    # 12. RESUMEN GENERAL DE RESULTADOS TEORICOS
    print("\n" + "=" * 75)
    print("RESUMEN GENERAL DEL MODELO TEORICO - GRUPO 1")
    print("=" * 75)

    # TABLA 1. PARAMETROS GENERALES
    imprimir_tabla(
        "TABLA 1. PARAMETROS GENERALES",
        ["Parametro", "Valor"],
        [
            ["Grupo", parametros["g"]],
            ["Lambda", lambda_llegada],
            ["Mu", mu],
            ["Servidores", N],
            ["Nu", nu],
            ["Theta", theta],
            ["Trafico ofrecido", f"{parametros['A']:.2f} E"],
            ["Carga relativa", f"{parametros['rho'] * 100:.2f}%"]
        ]
    )

    # TABLA 2. INDICADORES TEORICOS
    imprimir_tabla(
        "TABLA 2. INDICADORES TEORICOS",
        ["Indicador", "Sin renuncia", "Con renuncia"],
        [
            [
                "Media orbita",
                f"{resultado_sin['media_orbita']:.6f}",
                f"{media_orbita:.6f}"
            ],
            [
                "Ocupacion completa",
                f"{resultado_sin['prob_ocupacion'] * 100:.6f}%",
                f"{prob_ocupacion * 100:.6f}%"
            ],
            [
                "Fraccion de renuncias",
                f"{resultado_sin['fraccion_renuncia'] * 100:.6f}%",
                f"{fraccion_renuncia * 100:.6f}%"
            ],
            [
                "Truncamiento M",
                resultado_sin["M"],
                M
            ],
            [
                "Probabilidad del limite",
                f"{resultado_sin['prob_limite']:.4e}",
                f"{prob_limite:.4e}"
            ]
        ]
    )

    # TABLA 3. VALIDACION NUMERICA
    imprimir_tabla(
        "TABLA 3. VALIDACION NUMERICA DEL MODELO",
        ["Prueba", "Resultado"],
        [
            ["Cantidad de estados", len(estados)],
            ["Dimensiones de Q", f"{len(Q)} x {len(Q[0])}"],
            ["Error filas de Q", f"{error_maximo:.4e}"],
            ["Suma de probabilidades", f"{sum(pi):.12f}"],
            ["Error de equilibrio", f"{error_equilibrio:.4e}"],
            ["Diferencia media orbita", f"{diferencia_media:.4e}"],
            ["Diferencia ocupacion", f"{diferencia_ocupacion:.4e}"],
            ["Diferencia renuncia", f"{diferencia_renuncia:.4e}"],
            ["Tolerancia", f"{tolerancia:.2e}"],
            ["Formula de clase", f"{media_formula:.8f}"],
            ["CTMC ejemplo de clase",
             f"{resultado_ejemplo['media_orbita']:.8f}"],
            ["Error respecto a formula",
             f"{abs(media_formula - resultado_ejemplo['media_orbita']):.4e}"]
        ]
    )

    # TABLA 4. EFECTO TEORICO DEL REINTENTO
    imprimir_tabla(
        "TABLA 4. EFECTO TEORICO DEL REINTENTO",
        [
            "Nu",
            "Sin renuncia",
            "Con renuncia",
            "M sin renuncia",
            "M con renuncia"
        ],
        filas_reintentos
    )

    # TABLA 5. CASOS LIMITE
    imprimir_tabla(
        "TABLA 5. CASOS LIMITE DEL SISTEMA",
        ["Condicion", "Sin renuncia", "Con renuncia"],
        [
            [
                "Nu -> 0",
                "Infinito",
                f"{lambda_llegada * calcular_erlang_B(N, lambda_llegada / mu) / theta:.6f}"
            ],
            [
                "Nu -> infinito",
                f"{media_cola_limite(N, lambda_llegada, mu, 0):.6f}",
                f"{media_cola_limite(N, lambda_llegada, mu, theta):.6f}"
            ],
            [
                "Modelo con Nu infinito",
                "Erlang C",
                "Erlang A"
            ]
        ]
    )

    print("\n" + "=" * 75)
    print("FIN DEL MODELO TEORICO")
    print("=" * 75)

    plt.show()