import numpy as np
import pandas as pd
from scipy import stats
'''
Definicion de funciones para el codigo principal
'''
def Parametros_ini():
    # 1. PARÁMETROS PRINCIPALES DEL SISTEMA
    g = 1                  # Número del grupo
    lambda_llegada = 0.8   # Tasa de llegada de usuarios por minuto
    mu = 1.0               # Tasa de servicio por servidor
    N = 2                  # Número de servidores
    nu = 0.5               # Tasa de reintento por usuario
    theta = 0.1            # Tasa de renuncia por usuario

    # 2. CONFIGURACIÓN DE LA SIMULACIÓN
    T = 60                 # Tiempo de simulación en minutos
    semilla = 1            # Semilla aleatoria base
    corridas = 30          # Número de corridas independientes
    confianza = 0.95       # Nivel de confianza del 95 %

    # 3. TIEMPOS MEDIOS Y TRÁFICO
    tiempo_medio_llegada = 1 / lambda_llegada
    tiempo_medio_servicio = 1 / mu
    tiempo_medio_reintento = 1 / nu
    tiempo_medio_renuncia = 1 / theta

    A = lambda_llegada / mu          # Tráfico ofrecido en Erlangs
    rho = lambda_llegada / (N * mu)  # Carga relativa del sistema

    # 4. TRAZA FIJA DEL GRUPO 1
    N_traza = 2
    cantidad_usuarios = 10

    # Tiempos entre llegadas
    a = [1 + ((3 * k + g) % 4)
        for k in range(1, cantidad_usuarios + 1)]

    # Tiempos de servicio
    s = [3 + ((2 * k + g) % 5)
        for k in range(1, cantidad_usuarios + 1)]

    # 5. TRUNCAMIENTO DE LAS CADENAS DE MARKOV
    K = 50                 # Truncamiento inicial para Erlang-C
    M = 100                # Truncamiento inicial para la órbita
    tolerancia = 1e-8      # Tolerancia numérica

    # 6. CASOS DEL SISTEMA CON ÓRBITA
    theta_sin_renuncia = 0.0
    theta_con_renuncia = theta
    N_modelo_teorico = 1

    # 7. EXPERIMENTO DE VARIACIÓN DE REINTENTOS
    valores_nu = [0.1 * mu, 0.25 * mu, 0.5 * mu, 1.0 * mu, 2.0 * mu, 5.0 * mu, 10.0 * mu]

    # 8. EXPERIMENTOS DE LA PRIMERA PARTE
    # Combinaciones de carga para la validación
    rho_validacion = [0.2, 0.4, 0.6, 0.8, 0.9]

    # Cargas para el análisis del régimen transitorio
    rho_transitorio = [0.5, 0.8, 0.95]

    # Duraciones de simulación: 1, 4 y 24 horas (minutos)
    tiempos_transitorio = [60, 240, 1440]

    CV_servicio = 2        # Coeficiente de variación del servicio
    GoS = 0.01             # Grado de servicio del 1 %
    crecimiento = 0.30     # Crecimiento del tráfico del 30 %

    # Fuentes finitas - Congestión de tiempo y llamada
    K_fuentes = 4                        # Cantidad de fuentes
    alpha = lambda_llegada / K_fuentes   # Tasa individual: 0.2 conexiones/min
    tiempo_medio_fuente = 1 / alpha      # Tiempo medio: 5 minutos

    # 9. VALIDACIÓN EN RÉGIMEN ESTACIONARIO
    T_estacionario = 10000  # Duración total en minutos
    T_calentamiento = 2000  # Periodo inicial que se descarta
    return locals()

def generar_llegadas(lam, T, rng):
    """Instantes de llegada (Poisson) hasta el tiempo T."""
    llegadas = []
    t = 0
    while True:
        t += rng.exponential(1 / lam)
        if t > T:
            break
        llegadas.append(t)
    return llegadas

def tiempo_todos_ocupados(intervalos, N, T):
    """Tiempo (dentro de [0,T]) con los N servidores ocupados.
    intervalos = lista de (inicio, fin) de cada servicio."""
    eventos = []
    for ini, fin in intervalos:
        eventos.append((ini, 1))
        eventos.append((min(fin, T), -1))
    eventos.sort()
    ocupados = 0
    t_ant = 0
    total = 0
    for t, cambio in eventos:
        if ocupados >= N:
            total += t - t_ant
        ocupados += cambio
        t_ant = t
    return total

def correr(simulador, P):
    resultados = []
    for i in range(P["corridas"]):
        rng = np.random.default_rng(P["semilla"] + i)
        resultados.append(simulador(P["lambda_llegada"], P["mu"], P["N"], P["T"], rng))
    df = pd.DataFrame(resultados)

    n = len(df)
    media = df.mean()
    error = df.std(ddof=1) / np.sqrt(n)
    t_crit = stats.t.ppf((1 + P["confianza"]) / 2, n - 1)

    return pd.DataFrame({"Media sim": media,
                         "IC inf": media - t_crit * error,
                         "IC sup": media + t_crit * error})

def comparar(teoria, sim):
    tabla = sim.copy()
    tabla.insert(0, "Teoría", teoria["Valor teórico"])
    tabla["Teoría en IC"] = (tabla["Teoría"] >= tabla["IC inf"]) & (tabla["Teoría"] <= tabla["IC sup"])
    return tabla

def preparar(lam, mu, T, rng, a=None, s=None):
    """Devuelve instantes de llegada y tiempos de servicio.
    Si se dan a y s (traza fija), se usan esos; si no, se generan al azar."""
    if a is not None:
        llegadas = list(np.cumsum(a))
        servicios = list(s)
    else:
        llegadas = generar_llegadas(lam, T, rng)
        servicios = [rng.exponential(1 / mu) for _ in llegadas]
    return llegadas, servicios

def tabla_eventos(registro):
    """Arma (instante, evento, estado) a partir del registro. La salida va antes que la llegada."""
    reg = {r["usuario"]: r for r in registro}
    eventos = []
    for r in registro:
        eventos.append((r["llegada"], 1, r["usuario"]))
        if r["inicio"] is not None:
            eventos.append((r["fin"], 0, r["usuario"]))
    eventos.sort()               # a igual instante, tipo 0 (salida) va primero

    llegaron, salieron, filas = set(), set(), []
    for t, tipo, u in eventos:
        if tipo == 1:
            llegaron.add(u)
            if reg[u]["inicio"] is None:
                nombre = f"Llega U{u} (rechazado)"
            elif reg[u]["inicio"] > t:
                nombre = f"Llega U{u} (a la cola)"
            else:
                nombre = f"Llega U{u}"
        else:
            salieron.add(u)
            nombre = f"Sale U{u}"
        en_sistema = llegaron - salieron
        servicio = sum(1 for k in en_sistema if reg[k]["inicio"] is not None and reg[k]["inicio"] <= t)
        cola = sum(1 for k in en_sistema if reg[k]["inicio"] is not None and reg[k]["inicio"] > t)
        filas.append({"t": t, "Evento": nombre, "En servicio": servicio, "En cola": cola})
    return pd.DataFrame(filas)

def verificar(resultado, esperado):
    for nombre, valor in esperado.items():
        ok = abs(resultado[nombre] - valor) < 1e-9
        print(f"{nombre:38s} simulador = {resultado[nombre]:8.4f} | a mano = {valor:8.4f} | {'OK' if ok else 'DIFERENTE'}")













