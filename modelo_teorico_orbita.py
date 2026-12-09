"""Modelo CTMC del sistema sin cola con órbita.

Estado (i, n): i servidores ocupados y n usuarios en la órbita. La
truncación n=M se refleja; su validez se comprueba con la probabilidad
de frontera y comparando los indicadores al aumentar M.
"""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from Funciones import Parametros_ini


parametros = Parametros_ini()


def generar_estados(N, M):
    return [(i, n) for n in range(M + 1) for i in range(N + 1)]


def generar_transiciones(i, n, N, M, lambda_llegada, mu, nu, theta):
    """Transiciones que cambian el estado de la CTMC.

    Los reintentos fallidos cuando i=N no cambian el estado y, por tanto, no
    se incluyen en Q. En n=M se reflejan llegadas bloqueadas por truncación.
    """
    transiciones = []
    if i < N:
        transiciones.append(((i + 1, n), lambda_llegada))
    elif n < M:
        transiciones.append(((i, n + 1), lambda_llegada))
    if i:
        transiciones.append(((i - 1, n), i * mu))
    if n and i < N:
        transiciones.append(((i + 1, n - 1), n * nu))
    if n and theta:
        transiciones.append(((i, n - 1), n * theta))
    return transiciones


def construir_matriz_Q(N, M, lambda_llegada, mu, nu, theta):
    estados = generar_estados(N, M)
    indice = {estado: k for k, estado in enumerate(estados)}
    Q = np.zeros((len(estados), len(estados)))

    for fila, (i, n) in enumerate(estados):
        tasa_salida = 0.0
        for destino, tasa in generar_transiciones(
            i, n, N, M, lambda_llegada, mu, nu, theta
        ):
            Q[fila, indice[destino]] += tasa
            tasa_salida += tasa
        Q[fila, fila] = -tasa_salida
    return Q, estados


def calcular_probabilidades(Q, tolerancia=1e-8):
    """Resuelve pi Q=0 y sum(pi)=1 sustituyendo una ecuación por normalización."""
    A = np.asarray(Q, dtype=float).T.copy()
    b = np.zeros(len(A))
    A[-1] = 1.0
    b[-1] = 1.0
    pi = np.linalg.solve(A, b)
    if np.min(pi) < -tolerancia:
        raise ValueError("La distribución estacionaria contiene probabilidades negativas.")
    pi = np.maximum(pi, 0.0)
    pi /= pi.sum()
    if np.max(np.abs(pi @ Q)) > tolerancia:
        raise ValueError("La distribución no satisface el equilibrio estacionario.")
    return pi


def calcular_indicadores(estados, pi, N, lambda_llegada, theta):
    """Mantiene la interfaz corta original: órbita, ocupación y renuncia."""
    n = np.fromiter((estado[1] for estado in estados), dtype=float)
    i = np.fromiter((estado[0] for estado in estados), dtype=int)
    media_orbita = float(n @ pi)
    prob_ocupacion = float(pi[i == N].sum())
    fraccion_renuncia = theta * media_orbita / lambda_llegada if lambda_llegada else 0.0
    return media_orbita, prob_ocupacion, fraccion_renuncia


def probabilidad_limite(estados, pi, M):
    return float(sum(prob for (_, n), prob in zip(estados, pi) if n == M))


def _indicadores_completos(estados, pi, N, lambda_llegada, mu, theta):
    media_orbita, prob_ocupacion, fraccion_renuncia = calcular_indicadores(
        estados, pi, N, lambda_llegada, theta
    )
    ocupados_medios = float(sum(i * prob for (i, _), prob in zip(estados, pi)))
    trafico_cursado = ocupados_medios
    tasa_cursada = mu * ocupados_medios
    tiempo_sistema = (ocupados_medios + media_orbita) / lambda_llegada
    tiempo_orbita = (
        media_orbita / (lambda_llegada * prob_ocupacion)
        if prob_ocupacion > 0 else 0.0
    )
    return {
        "media_orbita": media_orbita,
        "prob_ocupacion": prob_ocupacion,
        "fraccion_renuncia": fraccion_renuncia,
        "trafico_ofrecido": lambda_llegada / mu,
        "trafico_cursado": trafico_cursado,
        "ocupados_medios": ocupados_medios,
        "tasa_cursada": tasa_cursada,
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
    if theta == 0 and lambda_llegada >= N * mu:
        raise ValueError("Sin renuncia se requiere lambda < N*mu para estabilidad.")
    if theta == 0 and nu == 0:
        raise ValueError("Sin renuncia, nu debe ser positivo para vaciar la órbita.")

    M_actual = max(10, int(M))
    anterior = None
    claves = ("media_orbita", "prob_ocupacion", "fraccion_renuncia", "trafico_cursado")
    while M_actual <= 600:
        Q, estados = construir_matriz_Q(
            N, M_actual, lambda_llegada, mu, nu, theta
        )
        pi = calcular_probabilidades(Q, tolerancia)
        frontera = probabilidad_limite(estados, pi, M_actual)
        resultado = _indicadores_completos(estados, pi, N, lambda_llegada, mu, theta)
        diferencias = ({clave: abs(resultado[clave] - anterior[clave]) for clave in claves}
                       if anterior is not None else None)
        if (diferencias is not None and frontera <= tolerancia
                and max(diferencias.values()) <= tolerancia):
            resultado.update({
                "M": M_actual,
                "prob_limite": frontera,
                "M_comparado": M_actual - 25,
                "diferencias_truncamiento": diferencias,
                "error_equilibrio": float(np.max(np.abs(pi @ Q))),
                "estados": estados,
                "pi": pi,
            })
            return resultado
        anterior = resultado
        M_actual += 25
    raise ValueError("No convergieron frontera e indicadores al comparar truncamientos hasta M=600.")


def media_orbita_un_servidor(lambda_llegada, mu, nu):
    """Ecuación 1 de clase: Lq=rho²(1+mu/nu)/(1-rho)."""
    rho = lambda_llegada / mu
    if rho >= 1 or nu <= 0:
        return float("inf")
    return rho**2 * (1 + mu / nu) / (1 - rho)


def graficar_CTMC(N, lambda_llegada, mu, nu, theta, niveles=2):
    """Dibuja los primeros niveles de la CTMC para incluirlos en el informe."""
    estados = generar_estados(N, niveles)
    fig, ax = plt.subplots(figsize=(2.1 * (N + 1), 2.2 * (niveles + 1)))
    colores = {"llegada": "#1976d2", "servicio": "#2e7d32",
               "reintento": "#7b1fa2", "renuncia": "#c62828"}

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
            x1, y1, x2, y2 = i, -n, j, -m
            ax.annotate("", (x2, y2), (x1, y1),
                        arrowprops={"arrowstyle": "->", "color": colores[tipo],
                                    "connectionstyle": "arc3,rad=0.18",
                                    "shrinkA": 18, "shrinkB": 18})
    for i, n in estados:
        ax.scatter(i, -n, s=900, facecolor="white", edgecolor="black", zorder=3)
        ax.text(i, -n, f"({i},{n})", ha="center", va="center", zorder=4)
    ax.text(N / 2, -niveles - 0.45, "⋮  La órbita continúa", ha="center")
    ax.set_title("CTMC con órbita: primeros niveles (i, n)")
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
    sin_renuncia, con_renuncia, filas = [], [], []
    for valor_nu in valores_nu:
        sin = resolver_modelo(N, M, lambda_llegada, mu, valor_nu, 0.0, tolerancia)
        con = resolver_modelo(N, M, lambda_llegada, mu, valor_nu, theta, tolerancia)
        sin_renuncia.append(sin["media_orbita"])
        con_renuncia.append(con["media_orbita"])
        filas.append([valor_nu, sin["media_orbita"], con["media_orbita"], sin["M"], con["M"]])
    return sin_renuncia, con_renuncia, filas


def graficar_reintentos(valores_nu, medias_sin, medias_con):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(valores_nu, medias_sin, "o-", label="Sin renuncia")
    ax.plot(valores_nu, medias_con, "s-", label="Con renuncia")
    ax.set_xscale("log")
    ax.set(xlabel="Tasa de reintento ν (min⁻¹)",
           ylabel="Usuarios medios en órbita",
           title="Efecto teórico de ν")
    ax.grid(True, which="both", alpha=.35)
    ax.legend()
    fig.tight_layout()
    return fig


def calcular_erlang_B(N, A):
    B = 1.0
    for i in range(1, N + 1):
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
    pesos = [1.0]
    for k in range(1, 10000):
        salida = min(k, N) * mu + max(0, k - N) * theta
        peso = pesos[-1] * lambda_llegada / salida
        pesos.append(peso)
        if k > N and peso < 1e-14 * sum(pesos):
            break
    total = sum(pesos)
    return sum(max(0, k - N) * peso for k, peso in enumerate(pesos)) / total


def calcular_limites(N, lambda_llegada, mu, theta):
    """Devuelve los límites que se deben explicar en el Punto 2."""
    B = calcular_erlang_B(N, lambda_llegada / mu)
    return {
        "nu_cero_sin_renuncia": float("inf"),
        "nu_cero_con_renuncia": lambda_llegada * B / theta if theta else float("inf"),
        "nu_infinito_sin_renuncia": media_cola_limite(N, lambda_llegada, mu, 0.0),
        "nu_infinito_con_renuncia": media_cola_limite(N, lambda_llegada, mu, theta),
    }
