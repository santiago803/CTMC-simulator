"""Modelo CTMC del sistema sin cola con órbita.

Estado (i, n): i servidores ocupados y n usuarios en la órbita. La
truncación n=M se refleja; su validez se comprueba con la probabilidad
de frontera y comparando los indicadores al aumentar M.
"""
# Las tasas se expresan por minuto. λ es la tasa de llegadas externas y μ la de servicio por servidor.
from __future__ import annotations

# NumPy almacena Q y resuelve el sistema lineal de probabilidades.
import numpy as np
# Matplotlib dibuja la cadena y las curvas. Line2D identifica los eventos en la leyenda.
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from Funciones import Parametros_ini


# Carga el diccionario de parámetros comunes definido en Funciones.py.
parametros = Parametros_ini()


# Espacio de estados del punto 2 (apuntes, pp. 8–9). N limita los servidores y M corta la órbita para el cálculo.
def generar_estados(N, M):
    # Para cada tamaño de órbita n, enumera desde cero hasta N servidores ocupados.
    return [(i, n) for n in range(M + 1) for i in range(N + 1)]


def generar_transiciones(i, n, N, M, lambda_llegada, mu, nu, theta):
    """Transiciones que cambian el estado de la CTMC.

    Los reintentos fallidos cuando i=N no cambian el estado y, por tanto, no
    se incluyen en Q. En n=M se reflejan llegadas bloqueadas por truncación.
    """
    # Cada elemento guardará un estado de destino y la tasa de transición desde (i, n).
    transiciones = []
    # Una llegada ocupa un servidor libre o, si están todos ocupados, pasa a la órbita hasta el límite M.
    if i < N:
        transiciones.append(((i + 1, n), lambda_llegada))
    elif n < M:
        transiciones.append(((i, n + 1), lambda_llegada))
    # Cada uno de los i servicios puede terminar y liberar un servidor.
    if i:
        transiciones.append(((i - 1, n), i * mu))
    # Un reintento exitoso mueve a un usuario de la órbita a un servidor libre.
    if n and i < N:
        transiciones.append(((i + 1, n - 1), n * nu))
    # Cualquiera de los n usuarios en órbita puede renunciar con tasa individual theta.
    if n and theta:
        transiciones.append(((i, n - 1), n * theta))
    return transiciones


# Matriz generadora (apuntes, pp. 1–2). La entrada Q[a,b] es una tasa por minuto si a y b son distintos.
def construir_matriz_Q(N, M, lambda_llegada, mu, nu, theta):
    # Conserva el orden de los pares para poder interpretar después cada componente de π.
    estados = generar_estados(N, M)
    # Asocia cada par (i, n) con su fila y columna en Q.
    indice = {estado: k for k, estado in enumerate(estados)}
    # Parte de una matriz cuadrada de ceros. Las transiciones imposibles conservan el cero.
    Q = np.zeros((len(estados), len(estados)))

    for fila, (i, n) in enumerate(estados):
        # Suma de las tasas que sacan al sistema del estado de esta fila.
        tasa_salida = 0.0
        for destino, tasa in generar_transiciones(
            i, n, N, M, lambda_llegada, mu, nu, theta
        ):
            # Acumula todas las vías que conducen al mismo destino.
            Q[fila, indice[destino]] += tasa
            tasa_salida += tasa
        # La diagonal compensa las tasas de salida para que cada fila de Q sume cero.
        Q[fila, fila] = -tasa_salida
    return Q, estados


# En equilibrio el flujo entrante y saliente se compensan en cada estado (apuntes, p. 2).
def calcular_probabilidades(Q, tolerancia=1e-8):
    """Resuelve pi Q=0 y sum(pi)=1 sustituyendo una ecuación por normalización."""
    # A es la matriz de coeficientes del sistema A·π=b. Se transpone Q para resolver con π como columna.
    A = np.asarray(Q, dtype=float).T.copy()
    # b contiene los ceros de las ecuaciones de balance. Su última componente se cambiará a uno.
    b = np.zeros(len(A))
    # La última ecuación fija la suma de probabilidades en uno.
    A[-1] = 1.0
    b[-1] = 1.0
    # solve obtiene a la vez las probabilidades de todos los estados.
    pi = np.linalg.solve(A, b)
    if np.min(pi) < -tolerancia:
        raise ValueError("La distribución estacionaria contiene probabilidades negativas.")
    # Tras descartar negativos significativos, corrige el redondeo y verifica el balance.
    pi = np.maximum(pi, 0.0)
    # Reescala π para que su suma vuelva a ser uno tras corregir el redondeo.
    pi /= pi.sum()
    # El mayor residuo absoluto de πQ mide el desequilibrio numérico entre entradas y salidas.
    if np.max(np.abs(pi @ Q)) > tolerancia:
        raise ValueError("La distribución no satisface el equilibrio estacionario.")
    return pi


def calcular_indicadores(estados, pi, N, lambda_llegada, theta):
    """Mantiene la interfaz corta original: órbita, ocupación y renuncia."""
    # n reúne los tamaños de órbita en el mismo orden que π.
    n = np.fromiter((estado[1] for estado in estados), dtype=float)
    # i reúne los servidores ocupados. La condición i == N selecciona los estados llenos.
    i = np.fromiter((estado[0] for estado in estados), dtype=int)
    # Pondera cada tamaño de órbita por su probabilidad y suma la masa de los estados llenos.
    # El producto escalar n @ pi calcula E[n], el promedio de usuarios en órbita.
    media_orbita = float(n @ pi)
    prob_ocupacion = float(pi[i == N].sum())
    # Divide la tasa media de renuncias por la tasa de llegadas.
    fraccion_renuncia = theta * media_orbita / lambda_llegada if lambda_llegada else 0.0
    return media_orbita, prob_ocupacion, fraccion_renuncia


# En el modelo original la órbita puede crecer. En la cadena finita P(n=M) indica cuánto se visita el borde.
def probabilidad_limite(estados, pi, M):
    # Suma la probabilidad del último nivel para medir cuánto pesa el corte de la órbita.
    return float(sum(prob for (_, n), prob in zip(estados, pi) if n == M))


def _indicadores_completos(estados, pi, N, lambda_llegada, mu, theta):
    media_orbita, prob_ocupacion, fraccion_renuncia = calcular_indicadores(
        estados, pi, N, lambda_llegada, theta
    )
    # E[i] es la suma de los servidores ocupados en cada estado, ponderados por su probabilidad.
    ocupados_medios = float(sum(i * prob for (i, _), prob in zip(estados, pi)))
    # Un servidor ocupado en promedio equivale a un erlang de tráfico cursado.
    trafico_cursado = ocupados_medios
    # μ·E[i] es el número medio de servicios completados por minuto.
    tasa_cursada = mu * ocupados_medios
    # Ley de Little: divide la población media por la tasa de entrada al sistema o a la órbita.
    tiempo_sistema = (ocupados_medios + media_orbita) / lambda_llegada
    # Para la espera de quien entra en órbita, la tasa de entrada usada es λ por la probabilidad de encontrar todo ocupado.
    tiempo_orbita = (
        media_orbita / (lambda_llegada * prob_ocupacion)
        if prob_ocupacion > 0 else 0.0
    )
    return {
        "media_orbita": media_orbita,
        "prob_ocupacion": prob_ocupacion,
        "fraccion_renuncia": fraccion_renuncia,
        # λ/μ es la carga ofrecida en erlangs, incluso cuando parte de las llamadas termina en renuncia.
        "trafico_ofrecido": lambda_llegada / mu,
        "trafico_cursado": trafico_cursado,
        "ocupados_medios": ocupados_medios,
        "tasa_cursada": tasa_cursada,
        # PASTA: las llegadas externas de Poisson ven el sistema lleno con la misma frecuencia con que está lleno en el tiempo.
        "fraccion_orbita": prob_ocupacion,
        "tiempo_medio_sistema": tiempo_sistema,
        "tiempo_medio_orbita": tiempo_orbita,
    }


def resolver_modelo(N, M, lambda_llegada, mu, nu, theta, tolerancia=1e-8):
    """Resuelve la CTMC y verifica la estabilidad numérica al aumentar M.

    La prueba compara las dos últimas truncaciones y exige una frontera
    pequeña. Es una comprobación numérica, no una cota exacta del error.
    """
    if min(N, mu, lambda_llegada) <= 0 or nu < 0 or theta < 0:
        raise ValueError("Los parámetros deben ser positivos (theta y nu pueden ser cero).")
    # Sin renuncias, los servidores deben poder absorber las llegadas y la órbita debe poder vaciarse.
    if theta == 0 and lambda_llegada >= N * mu:
        raise ValueError("Sin renuncia se requiere lambda < N*mu para estabilidad.")
    if theta == 0 and nu == 0:
        raise ValueError("Sin renuncia, nu debe ser positivo para vaciar la órbita.")

    # M_actual es el mayor tamaño de órbita permitido en este intento de solución.
    M_actual = max(10, int(M))
    # anterior guardará los indicadores de la última cadena para compararlos al ampliar el corte.
    anterior = None
    # claves enumera las magnitudes cuya variación debe quedar dentro de la tolerancia.
    claves = ("media_orbita", "prob_ocupacion", "fraccion_renuncia", "trafico_cursado")
    # El tope de 600 limita el costo de resolver matrices sucesivamente mayores.
    while M_actual <= 600:
        Q, estados = construir_matriz_Q(
            N, M_actual, lambda_llegada, mu, nu, theta
        )
        # π corresponde al corte actual. frontera suma sus probabilidades en todos los estados con n=M.
        pi = calcular_probabilidades(Q, tolerancia)
        frontera = probabilidad_limite(estados, pi, M_actual)
        # resultado reúne las métricas que después consultan los experimentos y el informe.
        resultado = _indicadores_completos(estados, pi, N, lambda_llegada, mu, theta)
        # Compara cuatro indicadores con el corte anterior y comprueba la probabilidad en la frontera.
        diferencias = ({clave: abs(resultado[clave] - anterior[clave]) for clave in claves}
                       if anterior is not None else None)
        if (diferencias is not None and frontera <= tolerancia
                and max(diferencias.values()) <= tolerancia):
            resultado.update({
                "M": M_actual,
                "prob_limite": frontera,
                "M_comparado": M_actual - 25,
                "diferencias_truncamiento": diferencias,
                # Se conserva el residuo de balance para que el lector pueda revisar el ajuste numérico.
                "error_equilibrio": float(np.max(np.abs(pi @ Q))),
                "estados": estados,
                "pi": pi,
            })
            return resultado
        # Amplía la órbita en 25 puestos antes de volver a resolver la cadena.
        anterior = resultado
        M_actual += 25
    raise ValueError("No convergieron frontera e indicadores al comparar truncamientos hasta M=600.")


# Referencia de clase: sistema de reintentos de un servidor, ecuación 1 (pp. 8–9).
def media_orbita_un_servidor(lambda_llegada, mu, nu):
    """Ecuación 1 de clase: Lq=rho²(1+mu/nu)/(1-rho)."""
    # La fórmula de un servidor sirve como referencia independiente para validar la simulación.
    # ρ mide la carga del servidor. El término μ/ν crece cuando aumenta la espera entre reintentos.
    rho = lambda_llegada / mu
    if rho >= 1 or nu <= 0:
        return float("inf")
    return rho**2 * (1 + mu / nu) / (1 - rho)


def graficar_CTMC(N, lambda_llegada, mu, nu, theta, niveles=2):
    """Dibuja los primeros niveles de la CTMC para incluirlos en el informe."""
    # niveles controla solo las filas visibles del dibujo. El cálculo estacionario usa su propio corte.
    estados = generar_estados(N, niveles)
    # fig contiene la figura y ax es el área donde se sitúan estados y flechas.
    fig, ax = plt.subplots(figsize=(2.1 * (N + 1), 2.2 * (niveles + 1)))
    # Asocia cada evento con un color para seguir sus flechas en el diagrama.
    colores = {"llegada": "#1976d2", "servicio": "#2e7d32",
               "reintento": "#7b1fa2", "renuncia": "#c62828"}

    # Usa las mismas transiciones que en Q y elige el color de cada flecha según el evento.
    for i, n in estados:
        for (j, m), _ in generar_transiciones(
            i, n, N, niveles, lambda_llegada, mu, nu, theta
        ):
            if (j, m) == (i + 1, n):
                tipo = "llegada"
            elif (j, m) == (i, n + 1):
                tipo = "llegada"
            elif j == i - 1:
                tipo = "servicio"
            elif j == i + 1:
                tipo = "reintento"
            else:
                tipo = "renuncia"
            # El signo menos coloca los niveles de órbita mayores más abajo en la figura.
            x1, y1, x2, y2 = i, -n, j, -m
            ax.annotate("", (x2, y2), (x1, y1),
                        arrowprops={"arrowstyle": "->", "color": colores[tipo],
                                    "connectionstyle": "arc3,rad=0.18",
                                    "shrinkA": 18, "shrinkB": 18})
    # Las columnas indican servidores ocupados y cada fila inferior añade un usuario en órbita.
    for i, n in estados:
        ax.scatter(i, -n, s=900, facecolor="white", edgecolor="black", zorder=3)
        ax.text(i, -n, f"({i},{n})", ha="center", va="center", zorder=4)
    ax.text(N / 2, -niveles - 0.45, "⋮  La órbita continúa", ha="center")
    ax.set_title("CTMC con órbita: primeros niveles (i, n)")
    # La leyenda traduce los colores en tasas. La tasa de renuncia aparece cuando θ es positiva.
    etiquetas = [
        ("llegada", r"Llegada: $\lambda$"),
        ("servicio", r"Fin de servicio: $i\mu$"),
        ("reintento", r"Reintento exitoso: $n\nu$"),
    ]
    if theta > 0:
        etiquetas.append(("renuncia", r"Renuncia: $n\theta$"))
    ax.legend(handles=[Line2D([0], [0], color=colores[tipo], lw=2, label=texto)
                       for tipo, texto in etiquetas],
              loc="upper center", bbox_to_anchor=(0.5, -0.04), ncol=2,
              frameon=False)
    ax.set_axis_off()
    fig.tight_layout()
    return fig


def analizar_reintentos(N, M, lambda_llegada, mu, theta, valores_nu, tolerancia=1e-8):
    """Predicción CTMC de E[n] para ambos casos de órbita."""
    # Las dos series guardan E[n]. Las filas conservan además qué truncamiento usó cada caso.
    sin_renuncia, con_renuncia, filas = [], [], []
    # Para cada tasa de reintento, resuelve los casos con y sin renuncia.
    for valor_nu in valores_nu:
        # sin y con son las soluciones para la misma ν, primero con θ=0 y luego con la tasa de renuncia indicada.
        sin = resolver_modelo(N, M, lambda_llegada, mu, valor_nu, 0.0, tolerancia)
        con = resolver_modelo(N, M, lambda_llegada, mu, valor_nu, theta, tolerancia)
        sin_renuncia.append(sin["media_orbita"])
        con_renuncia.append(con["media_orbita"])
        filas.append([valor_nu, sin["media_orbita"], con["media_orbita"], sin["M"], con["M"]])
    return sin_renuncia, con_renuncia, filas


# Las dos curvas muestran cómo cambia E[n] cuando se modifica solo la frecuencia de reintento.
def graficar_reintentos(valores_nu, medias_sin, medias_con):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(valores_nu, medias_sin, "o-", label="Sin renuncia")
    ax.plot(valores_nu, medias_con, "s-", label="Con renuncia")
    # La escala logarítmica permite comparar tasas que difieren por factores de diez.
    ax.set_xscale("log")
    ax.set(xlabel="Tasa de reintento ν (min⁻¹)",
           ylabel="Usuarios medios en órbita",
           title="Efecto teórico de ν")
    ax.grid(True, which="both", alpha=.35)
    ax.legend()
    fig.tight_layout()
    return fig


# Erlang B (apuntes, pp. 6–7) da la probabilidad de bloqueo con carga A y capacidad N sin espera.
def calcular_erlang_B(N, A):
    # Parte del bloqueo total con cero servidores y aplica Erlang B al añadir cada servidor.
    B = 1.0
    for i in range(1, N + 1):
        # B pasa del bloqueo con i−1 servidores al bloqueo con i servidores sin calcular factoriales.
        B = A * B / (i + A * B)
    return B


def media_cola_limite(N, lambda_llegada, mu, theta):
    """E[cola] por las ecuaciones de balance de la CTMC de clase.

    Para k<=N, la tasa de salida es k*mu; después es N*mu. Si theta>0,
    se añade (k-N)*theta. La relación recursiva de pesos es exactamente
    pi_k = pi_(k-1) * lambda / tasa_salida(k).
    """
    if theta == 0 and lambda_llegada >= N * mu:
        return float("inf")
    # Se fija el peso del estado vacío en uno. Solo importan las proporciones hasta normalizar la suma.
    pesos = [1.0]
    for k in range(1, 10000):
        # Con k usuarios, hasta N están en servicio. Los demás esperan y cada uno puede renunciar.
        salida = min(k, N) * mu + max(0, k - N) * theta
        # El balance entre niveles vecinos iguala llegadas desde k−1 con salidas desde k.
        peso = pesos[-1] * lambda_llegada / salida
        pesos.append(peso)
        # Detiene la suma cuando el siguiente estado aporta una fracción diminuta del peso acumulado.
        if k > N and peso < 1e-14 * sum(pesos):
            break
    # Normaliza los pesos y cuenta como espera solo a los usuarios que exceden la capacidad N.
    total = sum(pesos)
    return sum(max(0, k - N) * peso for k, peso in enumerate(pesos)) / total


# Calcula el tamaño medio de la órbita al acercar ν a cero o al hacer los reintentos cada vez más rápidos.
def calcular_limites(N, lambda_llegada, mu, theta):
    """Devuelve los límites que se deben explicar en el Punto 2."""
    # Con reintentos muy lentos, Erlang B da la fracción de llegadas que encuentra el sistema lleno.
    B = calcular_erlang_B(N, lambda_llegada / mu)
    return {
        "nu_cero_sin_renuncia": float("inf"),
        # Para ν cercano a cero y θ positiva, el balance límite es λ·B = θ·E[n].
        "nu_cero_con_renuncia": lambda_llegada * B / theta if theta else float("inf"),
        # Con reintentos muy rápidos, la espera se aproxima a la de una cola que ocupa cada plaza libre.
        "nu_infinito_sin_renuncia": media_cola_limite(N, lambda_llegada, mu, 0.0),
        "nu_infinito_con_renuncia": media_cola_limite(N, lambda_llegada, mu, theta),
    }
