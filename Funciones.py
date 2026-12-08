import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
'''
Definicion de funciones para el codigo principal
'''

# PARÁMETROS

def Parametros_ini():
    """Reúne todos los parámetros del proyecto en un solo diccionario.
    Se usa así:  P = Funciones.Parametros_ini()  y luego  P["mu"], P["N"], ..."""
    # 1. PARÁMETROS PRINCIPALES DEL SISTEMA
    g = 1                  # Número del grupo
    lambda_llegada = 2   # Tasa de llegada de usuarios por minuto
    mu = 0.5               # Tasa de servicio por servidor
    N = 5                  # Número de servidores
    nu = 1               # Tasa de reintento por usuario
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

    # Tiempos entre llegadas: a(k) = 1 + ((3k + g) mod 4), para k = 1..10
    a = [1 + ((3 * k + g) % 4)
        for k in range(1, cantidad_usuarios + 1)]

    # Tiempos de servicio: s(k) = 3 + ((2k + g) mod 5), para k = 1..10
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
    return locals()         # locals() devuelve TODAS las variables de arriba como diccionario

# FÓRMULAS TEÓRICAS DE ERLANG

def erlang_b(A, N):
    """Probabilidad de bloqueo (Erlang-B) para tráfico A y N servidores."""
    B = 1.0                              # B(A, 0) = 1: sin servidores todo se bloquea
    for k in range(1, N + 1):
        B = A * B / (k + A * B)          # recursión: añade un servidor en cada vuelta
    return B

def erlang_c(A, N):
    """Probabilidad de espera (Erlang-C) para tráfico A y N servidores."""
    if A >= N:                           # sistema inestable: todos esperan
        return 1.0
    B = erlang_b(A, N)                   # Erlang-C se calcula a partir de Erlang-B
    return N * B / (N - A * (1 - B))

# GENERACIÓN DE LLEGADAS Y CÁLCULO DE TIEMPO OCUPADO

def generar_llegadas(lam, T, rng):
    """Instantes de llegada (Poisson) hasta el tiempo T."""
    llegadas = [] # lista de instantes de llegada
    t = 0 # tiempo actual
    while True: # generar el siguiente instante de llegada
        t += rng.exponential(1 / lam)    # tiempo entre llegadas ~ Exp(lam): así se construye un proceso de Poisson
        if t > T:                        # al pasar de T, se termina
            break
        llegadas.append(t)
    return llegadas

def tiempo_todos_ocupados(intervalos, N, T):
    """Tiempo (dentro de [0,T]) con los N servidores ocupados.
    intervalos = lista de (inicio, fin) de cada servicio."""
    # recorre los eventos en orden de tiempo, contando cuántos servicios hay a la vez.
    eventos = []
    for ini, fin in intervalos:
        eventos.append((ini, 1))                 # al inicio de un servicio, +1 ocupado
        eventos.append((min(fin, T), -1))        # al final, -1 (se corta en T)
    eventos.sort()                               # orden por tiempo; si empatan, el -1 va antes que el +1
    ocupados = 0
    t_ant = 0
    total = 0
    for t, cambio in eventos:
        if ocupados >= N:                        # durante el tramo [t_ant, t) estaban todos ocupados
            total += t - t_ant                   # se suma la duración de ese tramo
        ocupados += cambio                       # se actualiza el conteo con el evento actual
        t_ant = t
    return total

# VARIAS CORRIDAS, INTERVALO DE CONFIANZA Y COMPARACIÓN CON LA TEORÍA

def correr(simulador, P):
    """Corre el simulador P['corridas'] veces y devuelve media e IC (Intervalo de Confianza) de cada métrica."""
    resultados = []
    for i in range(P["corridas"]):
        rng = np.random.default_rng(P["semilla"] + i)    # semilla distinta por corrida => corridas independientes
        resultados.append(simulador(P["lambda_llegada"], P["mu"], P["N"], P["T"], rng))
    df = pd.DataFrame(resultados)                        # una fila por corrida, una columna por métrica

    n = len(df)
    media = df.mean()
    error = df.std(ddof=1) / np.sqrt(n)                  # error estándar = s / raíz(n)
    t_crit = stats.t.ppf((1 + P["confianza"]) / 2, n - 1)  # cuantil t de Student para el IC

    return pd.DataFrame({"Media sim": media,
                         "IC inf": media - t_crit * error,   # IC = media ± t * error
                         "IC sup": media + t_crit * error})

def comparar(teoria, sim):
    """Pega el valor teórico a la tabla de simulación y marca si cae dentro del IC."""
    tabla = sim.copy()
    tabla.insert(0, "Teoría", teoria["Valor teórico"])
    tabla["Teoría en IC"] = (tabla["Teoría"] >= tabla["IC inf"]) & (tabla["Teoría"] <= tabla["IC sup"])
    return tabla

# SIMULADORES

def preparar(lam, mu, T, rng, a=None, s=None):
    """Devuelve instantes de llegada y tiempos de servicio.
    Si se dan a y s (traza fija), se usan esos; si no, se generan al azar."""
    if a is not None:
        llegadas = list(np.cumsum(a))        # instante de llegada = suma acumulada de los tiempos entre llegadas
        servicios = list(s)
    else:
        llegadas = generar_llegadas(lam, T, rng)
        servicios = [rng.exponential(1 / mu) for _ in llegadas]   # un servicio Exp(mu) por usuario
    return llegadas, servicios

def simular_sin_cola(lam, mu, N, T, rng, a=None, s=None, registro=None):
    """Sistema con bloqueo (Erlang-B): si no hay servidor libre, el usuario se pierde."""
    llegadas, servicios = preparar(lam, mu, T, rng, a, s)
    libre_en = [0.0] * N              # libre_en[i] = instante en que se libera el servidor i
    intervalos = []                   # (inicio, fin) de cada servicio atendido
    cursadas = 0
    rechazadas = 0
    trafico_ofrecido = sum(servicios) # tráfico ofrecido: suma de TODOS los servicios (también los rechazados)

    for u in range(len(llegadas)):    # se procesa cada usuario en orden de llegada
        t = llegadas[u]
        sv = servicios[u]
        k = None
        for i in range(N):            # buscar un servidor libre
            if libre_en[i] <= t:      # si coincide con una salida, primero sale
                k = i
                break
        if k is None:                 # ningún servidor libre: rechazado (se pierde)
            rechazadas += 1
            if registro is not None:
                registro.append({"usuario": u + 1, "llegada": t, "inicio": None, "fin": None})
        else:                         # atendido de inmediato
            libre_en[k] = t + sv      # el servidor queda ocupado hasta t + sv
            intervalos.append((t, t + sv))
            cursadas += 1
            if registro is not None:
                registro.append({"usuario": u + 1, "llegada": t, "inicio": t, "fin": t + sv})

    generadas = len(llegadas)
    duracion = sum(min(fin, T) - ini for ini, fin in intervalos)  # minutos-servidor usados dentro de [0,T]
    bloqueado = tiempo_todos_ocupados(intervalos, N, T)           # tiempo con los N servidores ocupados
    trafico_ofrecido = trafico_ofrecido / T                       # minutos de servicio ofrecidos / T = Erlangs
    trafico_cursado = duracion / T

    return {
        "Conexiones generadas": generadas,
        "Conexiones cursadas": cursadas,
        "Conexiones rechazadas": rechazadas,
        "Tráfico ofrecido [Erl]": trafico_ofrecido,
        "Tráfico cursado [Erl]": trafico_cursado,
        "Tráfico rechazado [Erl]": trafico_ofrecido - trafico_cursado,
        "Tiempo bloqueado [min]": bloqueado,
        "Duración total conexiones [min]": duracion,
        "Congestión de tiempo": bloqueado / T,                    # fracción del TIEMPO con todo ocupado
        "Congestión de llamada": rechazadas / generadas,          # fracción de las LLEGADAS rechazadas
        "Congestión de tráfico": (trafico_ofrecido - trafico_cursado) / trafico_ofrecido,
        "GoS": rechazadas / generadas,                            # grado de servicio = prob. de bloqueo
    }

def simular_con_cola(lam, mu, N, T, rng, a=None, s=None, registro=None):
    """Sistema con espera (Erlang-C): cola FIFO infinita, nadie se pierde."""
    llegadas, servicios = preparar(lam, mu, T, rng, a, s)
    libre_en = [0.0] * N              # instante en que se libera cada servidor
    intervalos = []
    esperas = []
    cursadas = 0
    en_cola_final = 0
    area_cola = 0.0                   # suma de los tiempos que cada usuario pasó en cola dentro de [0,T]
    trafico_ofrecido = sum(servicios)

    for u in range(len(llegadas)):
        t = llegadas[u]
        sv = servicios[u]
        k = libre_en.index(min(libre_en))      # el servidor que se libera primero (equivale a cola FIFO)
        inicio = max(t, libre_en[k])           # si está libre empieza ya; si no, espera a que se libere
        libre_en[k] = inicio + sv
        esperas.append(inicio - t)             # espera = inicio del servicio - llegada
        if registro is not None:
            registro.append({"usuario": u + 1, "llegada": t, "inicio": inicio, "fin": inicio + sv})

        area_cola += min(inicio, T) - t        # tiempo en cola dentro de [0,T] => dividido entre T da Lq
        if inicio <= T:
            cursadas += 1                      # empezó su servicio antes de T
            intervalos.append((inicio, inicio + sv))
        else:
            en_cola_final += 1                 # seguía esperando cuando terminó la simulación

    generadas = len(llegadas)
    esperas = np.array(esperas)
    quienes_esperan = esperas[esperas > 1e-12]  # solo los que esperaron algo (se evita comparar con 0 exacto)
    duracion = sum(min(fin, T) - ini for ini, fin in intervalos)

    if len(quienes_esperan) > 0:
        media_espera_pos = quienes_esperan.mean()
        espera_min = quienes_esperan.min()
        espera_max = quienes_esperan.max()
    else:                                       # si nadie esperó, esas métricas no existen
        media_espera_pos = espera_min = espera_max = np.nan

    return {
        "Conexiones generadas": generadas,
        "Conexiones cursadas": cursadas,
        "Conexiones en espera": len(quienes_esperan),
        "Tráfico ofrecido [Erl]": trafico_ofrecido / T,
        "Tráfico cursado [Erl]": duracion / T,
        "Cola al finalizar (esperada)": en_cola_final,
        "Longitud media de la cola Lq": area_cola / T,
        "Espera media Wq [min] (todos)": esperas.mean(),            # promedio sobre TODOS los usuarios
        "Espera media | espera>0 [min]": media_espera_pos,          # promedio solo de los que esperaron
        "Espera mínima [min] (aprox.)": espera_min,
        "Espera máxima [min] (aprox.)": espera_max,
        "Tiempo todos ocupados [min]": tiempo_todos_ocupados(intervalos, N, T),
        "Duración total atenciones [min]": duracion,
        "P(espera)": len(quienes_esperan) / generadas,              # fracción de usuarios que esperaron
    }

# PUNTO 2: TABLA DE EVENTOS (TRAZA FIJA)

def tabla_eventos(registro):
    """Arma (instante, evento, estado) a partir del registro. La salida va antes que la llegada."""
    reg = {r["usuario"]: r for r in registro}        # acceso rápido a cada usuario por su número
    eventos = []
    for r in registro:
        eventos.append((r["llegada"], 1, r["usuario"]))          # tipo 1 = llegada
        if r["inicio"] is not None:                               # los rechazados nunca salen
            eventos.append((r["fin"], 0, r["usuario"]))           # tipo 0 = salida
    eventos.sort()               # a igual instante, tipo 0 (salida) va primero

    llegaron, salieron, filas = set(), set(), []
    for t, tipo, u in eventos:
        if tipo == 1:
            llegaron.add(u)
            if reg[u]["inicio"] is None:             # se etiqueta qué pasó con el usuario al llegar
                nombre = f"Llega U{u} (rechazado)"
            elif reg[u]["inicio"] > t:
                nombre = f"Llega U{u} (a la cola)"
            else:
                nombre = f"Llega U{u}"
        else:
            salieron.add(u)
            nombre = f"Sale U{u}"
        en_sistema = llegaron - salieron             # usuarios presentes justo después de este evento
        # en servicio: ya empezó su servicio; en cola: llegó pero su servicio empieza después
        servicio = sum(1 for k in en_sistema if reg[k]["inicio"] is not None and reg[k]["inicio"] <= t)
        cola = sum(1 for k in en_sistema if reg[k]["inicio"] is not None and reg[k]["inicio"] > t)
        filas.append({"t": t, "Evento": nombre, "En servicio": servicio, "En cola": cola})
    return pd.DataFrame(filas)

def verificar(resultado, esperado):
    """Compara lo que da el simulador con lo calculado a mano e imprime OK o DIFERENTE."""
    for nombre, valor in esperado.items():
        ok = abs(resultado[nombre] - valor) < 1e-9          # tolerancia para errores de punto flotante
        print(f"{nombre:38s} simulador = {resultado[nombre]:8.4f} | a mano = {valor:8.4f} | {'OK' if ok else 'DIFERENTE'}")

# PUNTO 3: MODELO CTMC

def matriz_Q(lam, mu, N, ultimo_estado):
    """Matriz generadora de la cadena con estados 0..ultimo_estado."""
    n = ultimo_estado + 1
    Q = np.zeros((n, n))
    for k in range(n):
        if k < ultimo_estado:
            Q[k, k + 1] = lam              # llegada: k -> k+1 con tasa lam
        if k > 0:
            Q[k, k - 1] = min(k, N) * mu   # salida: k -> k-1 con tasa min(k,N)*mu (solo N atienden a la vez)
        Q[k, k] = -Q[k].sum()              # cada fila suma 0
    return Q
    # Con ultimo_estado = N  => sistema sin cola (Erlang-B).
    # Con ultimo_estado = K  => sistema con cola truncado en K (Erlang-C).

def resolver_pi(Q):
    """Resuelve pi Q = 0 con suma(pi) = 1."""
    n = Q.shape[0]
    A = Q.T.copy()          # pi Q = 0  es lo mismo que  Q^T pi^T = 0
    A[-1, :] = 1.0          # la última ecuación se cambia por suma(pi) = 1 (las n de Q no son independientes)
    b = np.zeros(n)
    b[-1] = 1.0             # lado derecho: ceros, y un 1 en la ecuación de normalización
    return np.linalg.solve(A, b)

def fraccion_tiempo_estados(registro, t_ini, t_fin, n_max):
    """Fracción del tiempo en [t_ini, t_fin] con i usuarios en el sistema."""
    eventos = []
    for r in registro:
        if r["inicio"] is None:          # rechazado: nunca entra
            continue
        eventos.append((r["llegada"], +1))     # entra al sistema
        eventos.append((r["fin"], -1))         # sale del sistema
    eventos.sort()
    tiempo = np.zeros(n_max + 1)         # tiempo[i] = minutos acumulados con i usuarios
    n = 0                                # usuarios en el sistema ahora
    t_ant = 0.0
    for t, cambio in eventos:
        a = max(t_ant, t_ini)            # el tramo [t_ant, t) se recorta a la ventana [t_ini, t_fin]
        b = min(t, t_fin)
        if b > a:
            tiempo[min(n, n_max)] += b - a   # durante ese tramo había n usuarios (min por si n > n_max)
        n += cambio
        t_ant = t
    a = max(t_ant, t_ini)                # último tramo, desde el último evento hasta t_fin
    if t_fin > a:
        tiempo[min(n, n_max)] += t_fin - a
    return tiempo / (t_fin - t_ini)      # se divide entre la duración medida => fracción del tiempo

def simular_estados(simulador, P, n_max):
    """Promedio (y medio ancho del IC) de la fracción de tiempo por estado."""
    fracs = []
    for i in range(P["corridas"]):
        rng = np.random.default_rng(P["semilla"] + i)
        reg = []
        simulador(P["lambda_llegada"], P["mu"], P["N"], P["T_estacionario"], rng, registro=reg)
        # se descarta el calentamiento: solo cuenta [T_calentamiento, T_estacionario]
        fracs.append(fraccion_tiempo_estados(reg, P["T_calentamiento"], P["T_estacionario"], n_max))
    fracs = np.array(fracs)              # matriz: una fila por corrida, una columna por estado
    t_crit = stats.t.ppf((1 + P["confianza"]) / 2, len(fracs) - 1)
    medio_ancho = t_crit * fracs.std(axis=0, ddof=1) / np.sqrt(len(fracs))   # IC por estado
    return fracs.mean(axis=0), medio_ancho

def grafica_estados(pi_B, mB, pi_C, mC, n_mostrar=12):
    """Barras de pi (CTMC) frente a la fracción de tiempo simulada, para ambos sistemas."""
    fig, ejes = plt.subplots(1, 2, figsize=(14, 5))
    ancho = 0.4
    x = np.arange(len(pi_B))
    ejes[0].bar(x - ancho / 2, pi_B, ancho, label="CTMC")           # barra izquierda: teoría
    ejes[0].bar(x + ancho / 2, mB, ancho, label="Simulación")       # barra derecha: simulación
    ejes[0].set_xticks(x)
    ejes[0].set_title("Sin cola (Erlang-B)")
    x = np.arange(n_mostrar + 1)         # con cola solo se muestran los primeros estados (el resto es casi 0)
    ejes[1].bar(x - ancho / 2, pi_C[:n_mostrar + 1], ancho, label="CTMC")
    ejes[1].bar(x + ancho / 2, mC[:n_mostrar + 1], ancho, label="Simulación")
    ejes[1].set_yscale("log")            # escala log para que se vea la cola de la distribución
    ejes[1].set_title(f"Con cola (Erlang-C), K = {len(pi_C) - 1}")
    for ax in ejes:
        ax.set_xlabel("Estado i (usuarios en el sistema)")
        ax.set_ylabel("Probabilidad / fracción del tiempo")
        ax.legend()
    plt.tight_layout()
    plt.savefig("estados_ctmc.png", dpi=110)
    plt.show()

# PUNTO 4: VALIDACIÓN EN RÉGIMEN ESTACIONARIO
def metricas_sin_cola(reg, N, t_ini, t_fin):
    """Congestiones del sistema con bloqueo, medidas solo después del calentamiento."""
    ventana = [r for r in reg if r["llegada"] >= t_ini]      # llegadas tras el calentamiento
    rechazadas = sum(1 for r in ventana if r["inicio"] is None)
    fr = fraccion_tiempo_estados(reg, t_ini, t_fin, N)       # fr[N] = fracción del tiempo con N ocupados
    return {"Cong. de llamada": rechazadas / len(ventana),   # rechazadas entre llegadas
            "Cong. de tiempo": fr[N]}                        # tiempo con todos ocupados entre tiempo total

def metricas_con_cola(reg, N, t_ini, t_fin):
    """P(espera), Wq y Lq del sistema con cola, medidos solo después del calentamiento."""
    ventana = [r for r in reg if r["llegada"] >= t_ini]
    esperas = np.array([r["inicio"] - r["llegada"] for r in ventana])
    area = 0.0                                               # tiempo total en cola dentro de la ventana
    for r in reg:
        a = max(r["llegada"], t_ini)                         # un usuario está en cola entre su llegada y su inicio
        b = min(r["inicio"], t_fin)                          # se recorta a la ventana [t_ini, t_fin]
        if b > a:
            area += b - a
    return {"P(espera)": (esperas > 1e-12).mean(),           # fracción de usuarios con espera > 0
            "Wq [min]": esperas.mean(),                      # espera media de todos
            "Lq": area / (t_fin - t_ini)}                    # longitud media de la cola = área / tiempo

def intervalo(valores, confianza):
    """Media y medio ancho del IC (t de Student) de una lista de valores, uno por corrida."""
    valores = np.array(valores)
    m = len(valores)
    media = valores.mean()
    medio_ancho = stats.t.ppf((1 + confianza) / 2, m - 1) * valores.std(ddof=1) / np.sqrt(m)
    return media, medio_ancho    # el IC es [media - medio_ancho, media + medio_ancho]

def grafica_ancho(ms, anchos_B, anchos_C):
    """Muestra que el ancho del IC baja como 1/raíz(m), con m = número de corridas."""
    plt.figure(figsize=(9, 5))
    for nombre, hw in [("Cong. de llamada", anchos_B), ("$W_q$", anchos_C)]:
        hw = np.array(hw)
        plt.loglog(ms, hw / hw[0], "o-", label=nombre)       # normalizado respecto a m = 5
    plt.loglog(ms, np.sqrt(ms[0] / np.array(ms)), "k--", label=r"$\sqrt{5/m}$")   # curva teórica de referencia
    plt.xlabel("Número de corridas m")
    plt.ylabel("Medio ancho del IC / medio ancho con m = 5")
    plt.legend()
    plt.tight_layout()
    plt.savefig("ancho_ic.png", dpi=110)
    plt.show()

# PUNTO 5: RÉGIMEN TRANSITORIO

def espera_media(reg, t_ini):
    """Espera media de los usuarios que llegan después de t_ini."""
    esperas = [r["inicio"] - r["llegada"] for r in reg if r["llegada"] >= t_ini]   # t_ini = periodo descartado
    return np.mean(esperas)

def wq_por_calentamiento(N, rho, T, fracciones, P, corridas):
    """Wq por corrida, descartando el primer (fraccion * T) de cada simulación."""
    mu = P["mu"]
    lam = rho * N * mu                       # de rho = lam / (N mu) se despeja lam
    series = {f: [] for f in fracciones}     # un resultado por corrida para cada fracción descartada
    for i in range(corridas):
        rng = np.random.default_rng(P["semilla"] + i)
        reg = []
        simular_con_cola(lam, mu, N, T, rng, registro=reg)
        for f in fracciones:                 # la MISMA corrida se evalúa con distintos calentamientos
            series[f].append(espera_media(reg, f * T))
    return series

def curva_transitoria(N, rho, P, T=1440, ancho_bin=60, corridas=500):
    """Espera media según el instante de llegada, dividida entre Wq teórico."""
    mu = P["mu"]
    lam = rho * N * mu
    A = lam / mu
    wq_teo = erlang_c(A, N) / (N * mu - lam)     # Wq estacionario teórico = C / (N mu - lam)
    n_bins = int(T // ancho_bin)                 # el tiempo [0,T] se divide en intervalos de ancho_bin minutos
    suma = np.zeros(n_bins)                      # suma de esperas de los usuarios que llegan en cada intervalo
    cuenta = np.zeros(n_bins)                    # cuántos usuarios llegaron en cada intervalo
    for i in range(corridas):
        rng = np.random.default_rng(P["semilla"] + i)
        reg = []
        simular_con_cola(lam, mu, N, T, rng, registro=reg)
        for r in reg:
            b = int(r["llegada"] // ancho_bin)   # a qué intervalo pertenece la llegada
            suma[b] += r["inicio"] - r["llegada"]
            cuenta[b] += 1
    centros = (np.arange(n_bins) + 0.5) * ancho_bin    # punto medio de cada intervalo (eje x)
    return centros, suma / cuenta / wq_teo             # espera media por intervalo / valor estacionario

def grafica_transitoria(P, N):
    """Dibuja cómo la espera sube desde 0 hacia su valor estacionario (=1 en la gráfica)."""
    plt.figure(figsize=(10, 5))
    for rho in P["rho_transitorio"]:
        centros, curva = curva_transitoria(N, rho, P)
        plt.plot(centros, curva, label=f"ρ = {rho}")
    plt.axhline(1, color="k", ls="--", label="Valor estacionario")
    for t in (60, 240):                          # marcas en 1 h y 4 h
        plt.axvline(t, color="gray", ls=":")
    plt.xlabel("Instante de llegada [min]")
    plt.ylabel("Espera media / Wq teórico")
    plt.legend()
    plt.tight_layout()
    plt.savefig("transitorio_wq.png", dpi=110)
    plt.show()