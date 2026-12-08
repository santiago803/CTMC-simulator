import heapq
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
from math import comb

'''
Definicion de funciones para el codigo principal (Versión Optimizada)
'''

# PARÁMETROS

def Parametros_ini():
    """Reúne todos los parámetros del proyecto en un solo diccionario."""
    # 1. PARÁMETROS PRINCIPALES DEL SISTEMA
    g = 1                  # Número del grupo
    lambda_llegada = 2     # Tasa de llegada de usuarios por minuto
    mu = 0.5               # Tasa de servicio por servidor
    N = 5                  # Número de servidores
    nu = 1                 # Tasa de reintento por usuario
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

    a = [1 + ((3 * k + g) % 4) for k in range(1, cantidad_usuarios + 1)]
    s = [3 + ((2 * k + g) % 5) for k in range(1, cantidad_usuarios + 1)]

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
    rho_validacion = [0.2, 0.4, 0.6, 0.8, 0.9]
    rho_transitorio = [0.5, 0.8, 0.95]
    tiempos_transitorio = [60, 240, 1440]

    CV_servicio = 2        # Coeficiente de variación del servicio
    GoS = 0.01             # Grado de servicio del 1 %
    crecimiento = 0.30     # Crecimiento del tráfico del 30 %

    # Fuentes finitas
    K_fuentes = 4
    alpha = lambda_llegada / K_fuentes
    tiempo_medio_fuente = 1 / alpha

    # 9. VALIDACIÓN EN RÉGIMEN ESTACIONARIO
    T_estacionario = 10000
    T_calentamiento = 2000
    return locals()


# FÓRMULAS TEÓRICAS DE ERLANG

def erlang_b(A, N):
    """Probabilidad de bloqueo (Erlang-B) para tráfico A y N servidores."""
    B = 1.0
    for k in range(1, N + 1):
        B = A * B / (k + A * B)
    return B

def erlang_c(A, N):
    """Probabilidad de espera (Erlang-C) para tráfico A y N servidores."""
    if A >= N:
        return 1.0
    B = erlang_b(A, N)
    return N * B / (N - A * (1 - B))


# GENERACIÓN VECTORIZADA DE LLEGADAS Y SERVICIOS

def generar_llegadas(lam, T, rng):
    """Instantes de llegada (Poisson) hasta el tiempo T usando generación en bloque de NumPy."""
    esperado = max(int(lam * T * 1.15) + 32, 64)
    llegadas = np.cumsum(rng.exponential(1.0 / lam, size=esperado))
    while llegadas[-1] <= T:
        extra = np.cumsum(rng.exponential(1.0 / lam, size=max(int(lam * T * 0.25), 32))) + llegadas[-1]
        llegadas = np.concatenate((llegadas, extra))
    idx = np.searchsorted(llegadas, T, side="right")
    return llegadas[:idx]

def generar_servicios_vec(n, mu, servicio, rng, CV=2.0):
    """Genera un arreglo NumPy de n tiempos de servicio de media 1/mu."""
    if n == 0:
        return np.empty(0, dtype=np.float64)
    if servicio == "exp":
        return rng.exponential(1.0 / mu, size=n)
    if servicio == "det":
        return np.full(n, 1.0 / mu, dtype=np.float64)
    cv2 = CV ** 2
    p = 0.5 * (1.0 + np.sqrt((cv2 - 1.0) / (cv2 + 1.0)))
    u = rng.random(size=n)
    medias = np.where(u < p, 1.0 / (2.0 * p * mu), 1.0 / (2.0 * (1.0 - p) * mu))
    return rng.exponential(medias)

def tiempo_servicio(mu, servicio, rng, CV=2.0):
    """Un tiempo de servicio individual de media 1/mu."""
    if servicio == "exp":
        return rng.exponential(1.0 / mu)
    if servicio == "det":
        return 1.0 / mu
    cv2 = CV ** 2
    p = 0.5 * (1.0 + np.sqrt((cv2 - 1.0) / (cv2 + 1.0)))
    if rng.random() < p:
        return rng.exponential(1.0 / (2.0 * p * mu))
    return rng.exponential(1.0 / (2.0 * (1.0 - p) * mu))

def tiempo_todos_ocupados(intervalos, N, T):
    """Tiempo (dentro de [0,T]) con los N servidores ocupados."""
    if not intervalos:
        return 0.0
    arr = np.asarray(intervalos, dtype=np.float64)
    inis = arr[:, 0]
    fins = np.minimum(arr[:, 1], T)
    tiempos = np.concatenate((inis, fins))
    cambios = np.concatenate((np.ones(len(inis), dtype=np.int32), -np.ones(len(fins), dtype=np.int32)))
    # Ordenar por tiempo; en empates, -1 (salida) va antes que +1 (entrada)
    orden = np.lexsort((cambios, tiempos))
    tiempos = tiempos[orden]
    cambios = cambios[orden]
    ocupados = np.cumsum(cambios)
    dt = np.diff(tiempos)
    return float(np.sum(dt[ocupados[:-1] >= N]))


# VARIAS CORRIDAS, INTERVALO DE CONFIANZA Y COMPARACIÓN CON LA TEORÍA

def correr(simulador, P):
    """Corre el simulador P['corridas'] veces y devuelve media e IC."""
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
    """Pega el valor teórico a la tabla de simulación y marca si cae dentro del IC."""
    tabla = sim.copy()
    tabla.insert(0, "Teoría", teoria["Valor teórico"])
    tabla["Teoría en IC"] = (tabla["Teoría"] >= tabla["IC inf"]) & (tabla["Teoría"] <= tabla["IC sup"])
    return tabla


# SIMULADORES

def preparar(lam, mu, T, rng, a=None, s=None, servicio="exp", CV=2.0):
    """Devuelve arreglos NumPy con instantes de llegada y tiempos de servicio."""
    if a is not None:
        llegadas = np.cumsum(a, dtype=np.float64)
        servicios = np.asarray(s, dtype=np.float64)
    else:
        llegadas = generar_llegadas(lam, T, rng)
        servicios = generar_servicios_vec(len(llegadas), mu, servicio, rng, CV)
    return llegadas, servicios

def simular_sin_cola(lam, mu, N, T, rng, a=None, s=None, registro=None, servicio="exp", CV=2.0):
    """Sistema con bloqueo (Erlang-B)."""
    llegadas, servicios = preparar(lam, mu, T, rng, a, s, servicio, CV)
    libre_en = [0.0] * N
    intervalos = []
    cursadas = 0
    rechazadas = 0
    trafico_ofrecido = float(servicios.sum())

    if registro is None:
        for t, sv in zip(llegadas, servicios):
            k = None
            for i in range(N):
                if libre_en[i] <= t:
                    k = i
                    break
            if k is None:
                rechazadas += 1
            else:
                fin = t + sv
                libre_en[k] = fin
                intervalos.append((t, fin))
                cursadas += 1
    else:
        for u, (t, sv) in enumerate(zip(llegadas, servicios), start=1):
            k = None
            for i in range(N):
                if libre_en[i] <= t:
                    k = i
                    break
            if k is None:
                rechazadas += 1
                registro.append({"usuario": u, "llegada": float(t), "inicio": None, "fin": None})
            else:
                fin = float(t + sv)
                libre_en[k] = fin
                intervalos.append((t, fin))
                cursadas += 1
                registro.append({"usuario": u, "llegada": float(t), "inicio": float(t), "fin": fin})

    generadas = len(llegadas)
    duracion = sum(min(fin, T) - ini for ini, fin in intervalos)
    bloqueado = tiempo_todos_ocupados(intervalos, N, T)
    trafico_ofrecido = trafico_ofrecido / T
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
        "Congestión de tiempo": bloqueado / T,
        "Congestión de llamada": rechazadas / generadas,
        "Congestión de tráfico": (trafico_ofrecido - trafico_cursado) / trafico_ofrecido,
        "GoS": rechazadas / generadas,
    }

def simular_con_cola(lam, mu, N, T, rng, a=None, s=None, registro=None, servicio="exp", CV=2.0):
    """Sistema con espera (Erlang-C) usando cola de prioridad (heapq)."""
    llegadas, servicios = preparar(lam, mu, T, rng, a, s, servicio, CV)
    heap = [0.0] * N
    intervalos = []
    esperas = np.empty(len(llegadas), dtype=np.float64)
    cursadas = 0
    en_cola_final = 0
    area_cola = 0.0
    trafico_ofrecido = float(servicios.sum())

    if registro is None:
        for idx, (t, sv) in enumerate(zip(llegadas, servicios)):
            t_libre = heap[0]
            inicio = t if t >= t_libre else t_libre
            fin = inicio + sv
            heapq.heapreplace(heap, fin)
            esperas[idx] = inicio - t
            area_cola += (inicio if inicio < T else T) - t
            if inicio <= T:
                cursadas += 1
                intervalos.append((inicio, fin))
            else:
                en_cola_final += 1
    else:
        for idx, (t, sv) in enumerate(zip(llegadas, servicios)):
            t_libre = heap[0]
            inicio = t if t >= t_libre else t_libre
            fin = inicio + sv
            heapq.heapreplace(heap, fin)
            esperas[idx] = inicio - t
            registro.append({"usuario": idx + 1, "llegada": float(t), "inicio": float(inicio), "fin": float(fin)})
            area_cola += (inicio if inicio < T else T) - t
            if inicio <= T:
                cursadas += 1
                intervalos.append((inicio, fin))
            else:
                en_cola_final += 1

    generadas = len(llegadas)
    quienes_esperan = esperas[esperas > 1e-12]
    duracion = sum(min(fin, T) - ini for ini, fin in intervalos)

    if len(quienes_esperan) > 0:
        media_espera_pos = float(quienes_esperan.mean())
        espera_min = float(quienes_esperan.min())
        espera_max = float(quienes_esperan.max())
    else:
        media_espera_pos = espera_min = espera_max = np.nan

    return {
        "Conexiones generadas": generadas,
        "Conexiones cursadas": cursadas,
        "Conexiones en espera": len(quienes_esperan),
        "Tráfico ofrecido [Erl]": trafico_ofrecido / T,
        "Tráfico cursado [Erl]": duracion / T,
        "Cola al finalizar (esperada)": en_cola_final,
        "Longitud media de la cola Lq": area_cola / T,
        "Espera media Wq [min] (todos)": float(esperas.mean()),
        "Espera media | espera>0 [min]": media_espera_pos,
        "Espera mínima [min] (aprox.)": espera_min,
        "Espera máxima [min] (aprox.)": espera_max,
        "Tiempo todos ocupados [min]": tiempo_todos_ocupados(intervalos, N, T),
        "Duración total atenciones [min]": duracion,
        "P(espera)": len(quienes_esperan) / generadas,
    }


# KERNELS NUMPY SIN DICCIONARIOS (PARA SIMULACIONES LARGAS)

def _sim_sin_cola_arrays(lam, mu, N, T, rng, servicio="exp", CV=2.0):
    """Ejecuta simulación sin cola devolviendo solo arreglos NumPy (sin crear diccionarios)."""
    llegadas = generar_llegadas(lam, T, rng)
    servicios = generar_servicios_vec(len(llegadas), mu, servicio, rng, CV)
    n_u = len(llegadas)
    aceptado = np.zeros(n_u, dtype=bool)
    fines = np.empty(n_u, dtype=np.float64)
    libre_en = [0.0] * N

    for idx, (t, sv) in enumerate(zip(llegadas, servicios)):
        k = None
        for i in range(N):
            if libre_en[i] <= t:
                k = i
                break
        if k is not None:
            fin = t + sv
            libre_en[k] = fin
            aceptado[idx] = True
            fines[idx] = fin

    return llegadas, aceptado, fines[aceptado]

def _sim_con_cola_arrays(lam, mu, N, T, rng, servicio="exp", CV=2.0):
    """Ejecuta simulación con cola devolviendo solo arreglos NumPy."""
    llegadas = generar_llegadas(lam, T, rng)
    servicios = generar_servicios_vec(len(llegadas), mu, servicio, rng, CV)
    n_u = len(llegadas)
    inicios = np.empty(n_u, dtype=np.float64)
    fines = np.empty(n_u, dtype=np.float64)
    heap = [0.0] * N

    for idx, (t, sv) in enumerate(zip(llegadas, servicios)):
        t_libre = heap[0]
        ini = t if t >= t_libre else t_libre
        fin = ini + sv
        heapq.heapreplace(heap, fin)
        inicios[idx] = ini
        fines[idx] = fin

    return llegadas, inicios, fines

def _fraccion_estados_arrays(entradas, salidas, t_ini, t_fin, n_max):
    """Calcula la fracción de tiempo por estado usando arreglos NumPy vectorizados."""
    if len(entradas) == 0:
        tiempo = np.zeros(n_max + 1, dtype=np.float64)
        tiempo[0] = t_fin - t_ini
        return tiempo / (t_fin - t_ini)

    tiempos = np.concatenate((entradas, salidas))
    cambios = np.concatenate((np.ones(len(entradas), dtype=np.int32), -np.ones(len(salidas), dtype=np.int32)))
    orden = np.lexsort((cambios, tiempos))
    tiempos = tiempos[orden]
    cambios = cambios[orden]

    estados = np.minimum(np.cumsum(cambios), n_max)
    t_starts = tiempos
    t_ends = np.empty_like(tiempos)
    t_ends[:-1] = tiempos[1:]
    t_ends[-1] = t_fin

    a = np.maximum(t_starts, t_ini)
    b = np.minimum(t_ends, t_fin)
    dt = np.maximum(0.0, b - a)

    tiempo = np.bincount(estados, weights=dt, minlength=n_max + 1)[:n_max + 1].astype(np.float64)
    if tiempos[0] > t_ini:
        tiempo[0] += min(tiempos[0], t_fin) - t_ini
    return tiempo / (t_fin - t_ini)


# PUNTO 2: TABLA DE EVENTOS (TRAZA FIJA)

def tabla_eventos(registro):
    """Arma (instante, evento, estado) a partir del registro."""
    reg = {r["usuario"]: r for r in registro}
    eventos = []
    for r in registro:
        eventos.append((r["llegada"], 1, r["usuario"]))
        if r["inicio"] is not None:
            eventos.append((r["fin"], 0, r["usuario"]))
    eventos.sort()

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
    """Compara lo que da el simulador con lo calculado a mano."""
    for nombre, valor in esperado.items():
        ok = abs(resultado[nombre] - valor) < 1e-9
        print(f"{nombre:38s} simulador = {resultado[nombre]:8.4f} | a mano = {valor:8.4f} | {'OK' if ok else 'DIFERENTE'}")


# PUNTO 3: MODELO CTMC

def matriz_Q(lam, mu, N, ultimo_estado):
    """Matriz generadora de la cadena con estados 0..ultimo_estado."""
    n = ultimo_estado + 1
    Q = np.zeros((n, n))
    for k in range(n):
        if k < ultimo_estado:
            Q[k, k + 1] = lam
        if k > 0:
            Q[k, k - 1] = min(k, N) * mu
        Q[k, k] = -Q[k].sum()
    return Q

def resolver_pi(Q):
    """Resuelve pi Q = 0 con suma(pi) = 1."""
    n = Q.shape[0]
    A = Q.T.copy()
    A[-1, :] = 1.0
    b = np.zeros(n)
    b[-1] = 1.0
    return np.linalg.solve(A, b)

def fraccion_tiempo_estados(registro, t_ini, t_fin, n_max):
    """Fracción del tiempo en [t_ini, t_fin] con i usuarios en el sistema."""
    entradas = np.array([r["llegada"] for r in registro if r["inicio"] is not None], dtype=np.float64)
    salidas = np.array([r["fin"] for r in registro if r["inicio"] is not None], dtype=np.float64)
    return _fraccion_estados_arrays(entradas, salidas, t_ini, t_fin, n_max)

def simular_estados(simulador, P, n_max):
    """Promedio (y medio ancho del IC) de la fracción de tiempo por estado."""
    fracs = []
    es_sin_cola = (simulador is simular_sin_cola)
    for i in range(P["corridas"]):
        rng = np.random.default_rng(P["semilla"] + i)
        if es_sin_cola:
            llegadas, aceptado, fines = _sim_sin_cola_arrays(
                P["lambda_llegada"], P["mu"], P["N"], P["T_estacionario"], rng)
            fr = _fraccion_estados_arrays(llegadas[aceptado], fines, P["T_calentamiento"], P["T_estacionario"], n_max)
        else:
            llegadas, _, fines = _sim_con_cola_arrays(
                P["lambda_llegada"], P["mu"], P["N"], P["T_estacionario"], rng)
            fr = _fraccion_estados_arrays(llegadas, fines, P["T_calentamiento"], P["T_estacionario"], n_max)
        fracs.append(fr)
    fracs = np.array(fracs)
    t_crit = stats.t.ppf((1 + P["confianza"]) / 2, len(fracs) - 1)
    medio_ancho = t_crit * fracs.std(axis=0, ddof=1) / np.sqrt(len(fracs))
    return fracs.mean(axis=0), medio_ancho

def grafica_estados(pi_B, mB, pi_C, mC, n_mostrar=12):
    """Barras de pi (CTMC) frente a la fracción de tiempo simulada, para ambos sistemas."""
    fig, ejes = plt.subplots(1, 2, figsize=(14, 5))
    ancho = 0.4
    x = np.arange(len(pi_B))
    ejes[0].bar(x - ancho / 2, pi_B, ancho, label="CTMC")
    ejes[0].bar(x + ancho / 2, mB, ancho, label="Simulación")
    ejes[0].set_xticks(x)
    ejes[0].set_title("Sin cola (Erlang-B)")
    x = np.arange(n_mostrar + 1)
    ejes[1].bar(x - ancho / 2, pi_C[:n_mostrar + 1], ancho, label="CTMC")
    ejes[1].bar(x + ancho / 2, mC[:n_mostrar + 1], ancho, label="Simulación")
    ejes[1].set_yscale("log")
    ejes[1].set_title(f"Con cola (Erlang-C), K = {len(pi_C) - 1}")
    for ax in ejes:
        ax.set_xlabel("Estado i (usuarios en el sistema)")
        ax.set_ylabel("Probabilidad / fracción del tiempo")
        ax.legend()
    plt.tight_layout()
    plt.savefig("estados_ctmc.png", dpi=110)
    plt.close()


# PUNTO 4 Y 6: VALIDACIÓN EN RÉGIMEN ESTACIONARIO (OPTIMIZADA)

def correr_estacionario_combinacion(N, rho, P, corridas, servicio="exp", incluir_pi=False):
    """Ejecuta las corridas estacionarias de ambos sistemas usando arreglos NumPy."""
    mu = P["mu"]
    lam = rho * N * mu
    t_ini = P["T_calentamiento"]
    t_fin = P["T_estacionario"]
    dur = t_fin - t_ini
    CV = P["CV_servicio"]

    res_B, res_C = [], []
    for i in range(corridas):
        # Sistema sin cola
        rng = np.random.default_rng(P["semilla"] + i)
        llegadas, aceptado, fines = _sim_sin_cola_arrays(lam, mu, N, t_fin, rng, servicio=servicio, CV=CV)
        mask_v = llegadas >= t_ini
        rechazadas = np.sum(~aceptado[mask_v])
        total_v = np.sum(mask_v)
        fr = _fraccion_estados_arrays(llegadas[aceptado], fines, t_ini, t_fin, N)
        d = {
            "Cong. de llamada": float(rechazadas / total_v),
            "Cong. de tiempo": float(fr[N]),
        }
        if incluir_pi:
            for k in range(N + 1):
                d[f"pi{k}"] = float(fr[k])
        res_B.append(d)

        # Sistema con cola
        rng = np.random.default_rng(P["semilla"] + i)
        llegadas, inicios, _ = _sim_con_cola_arrays(lam, mu, N, t_fin, rng, servicio=servicio, CV=CV)
        esperas_v = inicios[llegadas >= t_ini] - llegadas[llegadas >= t_ini]
        a = np.maximum(llegadas, t_ini)
        b = np.minimum(inicios, t_fin)
        area = float(np.sum(np.maximum(0.0, b - a)))
        res_C.append({
            "P(espera)": float(np.mean(esperas_v > 1e-12)),
            "Wq [min]": float(np.mean(esperas_v)),
            "Lq": area / dur,
        })

    return pd.DataFrame(res_B), pd.DataFrame(res_C)

def metricas_sin_cola(reg, N, t_ini, t_fin):
    """Congestiones del sistema con bloqueo, medidas solo después del calentamiento."""
    ventana = [r for r in reg if r["llegada"] >= t_ini]
    rechazadas = sum(1 for r in ventana if r["inicio"] is None)
    fr = fraccion_tiempo_estados(reg, t_ini, t_fin, N)
    return {"Cong. de llamada": rechazadas / len(ventana),
            "Cong. de tiempo": fr[N]}

def metricas_con_cola(reg, N, t_ini, t_fin):
    """P(espera), Wq y Lq del sistema con cola, medidos solo después del calentamiento."""
    ventana = [r for r in reg if r["llegada"] >= t_ini]
    esperas = np.array([r["inicio"] - r["llegada"] for r in ventana])
    area = 0.0
    for r in reg:
        a = max(r["llegada"], t_ini)
        b = min(r["inicio"], t_fin)
        if b > a:
            area += b - a
    return {"P(espera)": (esperas > 1e-12).mean(),
            "Wq [min]": esperas.mean(),
            "Lq": area / (t_fin - t_ini)}

def intervalo(valores, confianza):
    """Media y medio ancho del IC (t de Student)."""
    valores = np.asarray(valores, dtype=np.float64)
    m = len(valores)
    media = valores.mean()
    medio_ancho = stats.t.ppf((1 + confianza) / 2, m - 1) * valores.std(ddof=1) / np.sqrt(m)
    return float(media), float(medio_ancho)

def grafica_ancho(ms, anchos_B, anchos_C):
    """Muestra que el ancho del IC baja como 1/raíz(m)."""
    plt.figure(figsize=(9, 5))
    for nombre, hw in [("Cong. de llamada", anchos_B), ("$W_q$", anchos_C)]:
        hw = np.array(hw)
        plt.loglog(ms, hw / hw[0], "o-", label=nombre)
    plt.loglog(ms, np.sqrt(ms[0] / np.array(ms)), "k--", label=r"$\sqrt{5/m}$")
    plt.xlabel("Número de corridas m")
    plt.ylabel("Medio ancho del IC / medio ancho con m = 5")
    plt.legend()
    plt.tight_layout()
    plt.savefig("ancho_ic.png", dpi=110)
    plt.close()


# PUNTO 5: RÉGIMEN TRANSITORIO

def espera_media(reg, t_ini):
    """Espera media de los usuarios que llegan después de t_ini."""
    esperas = [r["inicio"] - r["llegada"] for r in reg if r["llegada"] >= t_ini]
    return np.mean(esperas)

def wq_por_calentamiento(N, rho, T, fracciones, P, corridas):
    """Wq por corrida vectorizado, descartando el primer (fraccion * T)."""
    mu = P["mu"]
    lam = rho * N * mu
    series = {f: [] for f in fracciones}
    for i in range(corridas):
        rng = np.random.default_rng(P["semilla"] + i)
        llegadas, inicios, _ = _sim_con_cola_arrays(lam, mu, N, T, rng)
        esperas = inicios - llegadas
        for f in fracciones:
            series[f].append(float(np.mean(esperas[llegadas >= f * T])))
    return series

def curva_transitoria(N, rho, P, T=1440, ancho_bin=60, corridas=500):
    """Espera media según el instante de llegada, dividida entre Wq teórico."""
    mu = P["mu"]
    lam = rho * N * mu
    A = lam / mu
    wq_teo = erlang_c(A, N) / (N * mu - lam)
    n_bins = int(T // ancho_bin)
    suma = np.zeros(n_bins, dtype=np.float64)
    cuenta = np.zeros(n_bins, dtype=np.float64)
    for i in range(corridas):
        rng = np.random.default_rng(P["semilla"] + i)
        llegadas, inicios, _ = _sim_con_cola_arrays(lam, mu, N, T, rng)
        bins = (llegadas // ancho_bin).astype(np.int32)
        esperas = inicios - llegadas
        suma += np.bincount(bins, weights=esperas, minlength=n_bins)[:n_bins]
        cuenta += np.bincount(bins, minlength=n_bins)[:n_bins]
    centros = (np.arange(n_bins) + 0.5) * ancho_bin
    return centros, suma / cuenta / wq_teo

def grafica_transitoria(P, N):
    """Dibuja cómo la espera sube desde 0 hacia su valor estacionario."""
    plt.figure(figsize=(10, 5))
    for rho in P["rho_transitorio"]:
        centros, curva = curva_transitoria(N, rho, P)
        plt.plot(centros, curva, label=f"ρ = {rho}")
    plt.axhline(1, color="k", ls="--", label="Valor estacionario")
    for t in (60, 240):
        plt.axvline(t, color="gray", ls=":")
    plt.xlabel("Instante de llegada [min]")
    plt.ylabel("Espera media / Wq teórico")
    plt.legend()
    plt.tight_layout()
    plt.savefig("transitorio_wq.png", dpi=110)
    plt.close()


# PUNTO 7: FUENTES FINITAS

def simular_fuentes_finitas(alpha, mu, N, K, T, rng, registro=None):
    """Sistema con bloqueo y K fuentes finitas usando cola de prioridad (heapq)."""
    heap = [(rng.exponential(1.0 / alpha), i) for i in range(K)]
    heapq.heapify(heap)
    libre_en = [0.0] * N
    intervalos = []
    intentos = 0
    rechazados = 0

    while True:
        t, i = heap[0]
        if t > T:
            break
        intentos += 1
        k = None
        for j in range(N):
            if libre_en[j] <= t:
                k = j
                break
        if k is None:
            rechazados += 1
            heapq.heapreplace(heap, (t + rng.exponential(1.0 / alpha), i))
            if registro is not None:
                registro.append({"usuario": intentos, "llegada": t, "inicio": None, "fin": None})
        else:
            sv = rng.exponential(1.0 / mu)
            fin = t + sv
            libre_en[k] = fin
            intervalos.append((t, fin))
            heapq.heapreplace(heap, (fin + rng.exponential(1.0 / alpha), i))
            if registro is not None:
                registro.append({"usuario": intentos, "llegada": t, "inicio": t, "fin": fin})

    bloqueado = tiempo_todos_ocupados(intervalos, N, T)
    return {"Intentos": intentos, "Rechazados": rechazados,
            "Congestión de tiempo": bloqueado / T,
            "Congestión de llamada": rechazados / intentos}

def simular_fuentes_finitas_estacionario(alpha, mu, N, K, t_ini, t_fin, rng):
    """Versión rápida de fuentes finitas en régimen estacionario (sin diccionarios)."""
    heap = [(rng.exponential(1.0 / alpha), i) for i in range(K)]
    heapq.heapify(heap)
    libre_en = [0.0] * N
    entradas = []
    salidas = []
    intentos_v = 0
    rechazados_v = 0

    while True:
        t, i = heap[0]
        if t > t_fin:
            break
        k = None
        for j in range(N):
            if libre_en[j] <= t:
                k = j
                break
        if k is None:
            if t >= t_ini:
                intentos_v += 1
                rechazados_v += 1
            heapq.heapreplace(heap, (t + rng.exponential(1.0 / alpha), i))
        else:
            if t >= t_ini:
                intentos_v += 1
            sv = rng.exponential(1.0 / mu)
            fin = t + sv
            libre_en[k] = fin
            entradas.append(t)
            salidas.append(fin)
            heapq.heapreplace(heap, (fin + rng.exponential(1.0 / alpha), i))

    fr = _fraccion_estados_arrays(np.asarray(entradas, dtype=np.float64),
                                  np.asarray(salidas, dtype=np.float64),
                                  t_ini, t_fin, N)
    return {
        "Cong. de llamada": rechazados_v / intentos_v,
        "Cong. de tiempo": float(fr[N]),
    }

def engset_tiempo(K, a, N):
    pesos = [comb(K, k) * a ** k for k in range(N + 1)]
    return pesos[N] / sum(pesos)

def engset_llamada(K, a, N):
    return engset_tiempo(K - 1, a, N)

def grafica_fuentes(Ks, tiempo_sim, llamada_sim, lam, mu, N):
    plt.figure(figsize=(9, 5))
    Kc = np.arange(N + 1, 101)
    t_teo = [engset_tiempo(k, lam / k / mu, N) for k in Kc]
    l_teo = [engset_llamada(k, lam / k / mu, N) for k in Kc]
    plt.semilogx(Kc, t_teo, label="Tiempo (Engset)")
    plt.semilogx(Kc, l_teo, label="Llamada (Engset)")
    plt.semilogx(Ks, tiempo_sim, "o", color="C0", label="Tiempo (simulación)")
    plt.semilogx(Ks, llamada_sim, "s", color="C1", label="Llamada (simulación)")
    plt.axhline(erlang_b(lam / mu, N), color="k", ls="--", label="Erlang-B (Poisson)")
    plt.xlabel("Número de fuentes K")
    plt.ylabel("Congestión")
    plt.legend()
    plt.tight_layout()
    plt.savefig("fuentes_finitas.png", dpi=110)
    plt.close()


# PUNTO 8: DIMENSIONAMIENTO

def circuitos_necesarios(A, GoS):
    N = 1
    while erlang_b(A, N) > GoS:
        N += 1
    return N

def trafico_maximo(N, GoS, tol=1e-10):
    lo, hi = 0.0, 1.0
    while erlang_b(hi, N) <= GoS:
        hi *= 2
    while hi - lo > tol:
        mid = (lo + hi) / 2
        if erlang_b(mid, N) <= GoS:
            lo = mid
        else:
            hi = mid
    return lo

def gos_simulado(A, N, P, T=2000):
    """GoS simulado (rechazadas / generadas) sin calcular intervalos ocupados innecesarios."""
    mu = P["mu"]
    lam = A * mu
    gos = []
    for i in range(P["corridas"]):
        rng = np.random.default_rng(P["semilla"] + i)
        llegadas, aceptado, _ = _sim_sin_cola_arrays(lam, mu, N, T, rng)
        gos.append(float(np.mean(~aceptado)))
    return intervalo(gos, P["confianza"])

def grafica_dimensionamiento(curvas, N_grupo, A_grupo, N_crec, A_crec, GoS):
    fig, ejes = plt.subplots(1, 3, figsize=(18, 5))
    for A, (Ns, sim) in curvas.items():
        Nc = np.arange(1, Ns[-1] + 1)
        l, = ejes[0].semilogy(Nc, [erlang_b(A, n) for n in Nc], "-", label=f"A = {A:g} Erl")
        ejes[0].semilogy(Ns, sim, "o", color=l.get_color())
    ejes[0].axhline(GoS, color="k", ls="--", label="GoS = 1 %")
    ejes[0].set_xlabel("Circuitos N")
    ejes[0].set_ylabel("GoS")
    ejes[0].set_ylim(1e-4, 1)
    ejes[0].legend()

    Ac = np.linspace(0.05, 12, 300)
    for n in [1, 2, 4, 5, 8, 10]:
        ejes[1].plot(Ac, [erlang_b(a, n) for a in Ac], label=f"N = {n}")
    ejes[1].axhline(GoS, color="k", ls="--")
    ejes[1].set_xlabel("Tráfico ofrecido A [Erl]")
    ejes[1].set_ylabel("GoS")
    ejes[1].legend()

    Ar = np.linspace(0.05, 40, 400)
    ejes[2].step(Ar, [circuitos_necesarios(a, GoS) for a in Ar], where="post")
    ejes[2].plot([A_grupo], [N_grupo], "*", ms=15, label=f"Grupo: A = {A_grupo:g} → N = {N_grupo}")
    ejes[2].plot([A_crec], [N_crec], "*", ms=15, label=f"+30 %: A = {A_crec:g} → N = {N_crec}")
    ejes[2].set_xlabel("Tráfico ofrecido A [Erl]")
    ejes[2].set_ylabel("Circuitos para GoS ≤ 1 %")
    ejes[2].legend()
    plt.tight_layout()
    plt.savefig("dimensionamiento.png", dpi=110)
    plt.close()