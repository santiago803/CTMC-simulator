import Funciones              # Archivo Funciones.py (simuladores, Erlang, CTMC, gráficas...)
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

'''
1. Simulador, modelo CTMC y modelos de Erlang
'''
# TEORÍA DEL PUNTO 1.1: valores esperados en régimen estacionario

# Esta función NO simula nada: calcula con fórmulas lo que "debería" dar el simulador
# y lo devuelve como dos tablas (una para el sistema sin cola y otra con cola).
def teoria_1_1(lam, mu, N, T):
    A = lam / mu                                   # tráfico ofrecido [Erl]
    out = {}                                       # aquí se guardan las dos tablas

    #Sin cola (Erlang-B) 
    B = Funciones.erlang_b(A, N)
    out["B"] = pd.DataFrame({
        "Valor teórico": [
            lam * T,                 # conexiones generadas
            lam * T * (1 - B),       # cursadas
            lam * T * B,             # rechazadas
            A,                       # tráfico ofrecido medido [Erl]
            A,                       # tráfico ofrecido estimado [Erl]
            A * (1 - B),             # tráfico cursado medido [Erl]
            A * (1 - B),             # tráfico cursado estimado [Erl]
            A * B,                   # tráfico rechazado medido [Erl]
            A * B,                   # tráfico rechazado estimado [Erl]
            B * T,                   # tiempo bloqueado [min]
            A * (1 - B) * T,         # duración total de las conexiones [min]
            B,                       # congestión de tiempo
            B,                       # congestión de llamada (PASTA)
            B,                       # congestión de tráfico
            B,                       # grado de servicio (GoS)
        ]},
        index=["Conexiones generadas", "Conexiones cursadas", "Conexiones rechazadas",
               "Tráfico ofrecido medido [Erl]", "Tráfico ofrecido estimado [Erl]",
               "Tráfico cursado medido [Erl]", "Tráfico cursado estimado [Erl]",
               "Tráfico rechazado medido [Erl]", "Tráfico rechazado estimado [Erl]",
               "Tiempo bloqueado [min]", "Duración total conexiones [min]",
               "Congestión de tiempo", "Congestión de llamada", "Congestión de tráfico", "GoS"])

    #Con cola (Erlang-C): solo existe si λ < Nμ 
    if lam < N * mu:                               # condición de estabilidad (rho < 1)
        C =Funciones.erlang_c(A, N)                # probabilidad de que un usuario tenga que esperar
        d = N * mu - lam                       # tasa de la espera de quien espera: W | W>0 ~ Exp(Nμ-λ)
        Lq = C * A / (N - A)                   # longitud media de la cola
        n_esp = lam * T * C                    # usuarios que esperan (esperado)
        H = lambda n: sum(1.0 / k for k in range(1, int(round(n)) + 1)) if n >= 1 else 0.0   # número armónico H_n
        out["C"] = pd.DataFrame({
            "Valor teórico": [
                lam * T,                       # generadas
                lam * T - Lq,                  # cursadas (iniciaron servicio) ≈ λT - usuarios aún en cola
                n_esp,                         # puestas en espera = C·λT
                A,                             # tráfico ofrecido [Erl]
                A,                             # tráfico cursado [Erl] (estable: cursado = ofrecido)
                Lq,                            # longitud de la cola al finalizar (esperada, = Lq)
                Lq,                            # longitud media de la cola
                C / d,                         # espera media sobre todos los usuarios, Wq
                1 / d,                         # espera media de los que esperan, E[W | W>0]
                (1 / (n_esp * d)) if n_esp >= 1 else np.nan,   # espera mínima (aprox.: mín de n Exp)
                H(n_esp) / d,                  # espera máxima (aprox.: máx de n Exp = H_n/d)
                C * T,                         # tiempo con todos los servidores ocupados = P(n≥N)·T
                A * T,                         # duración total de las atenciones [min]
                C,                             # probabilidad de espera
            ]},
            index=["Conexiones generadas", "Conexiones cursadas", "Conexiones en espera",
                   "Tráfico ofrecido [Erl]", "Tráfico cursado [Erl]",
                   "Cola al finalizar (esperada)", "Longitud media de la cola Lq",
                   "Espera media Wq [min] (todos)", "Espera media | espera>0 [min]",
                   "Espera mínima [min] (aprox.)", "Espera máxima [min] (aprox.)",
                   "Tiempo todos ocupados [min]", "Duración total atenciones [min]",
                   "P(espera)"])
    else:
        # Si el sistema es inestable no hay valores estacionarios: se avisa y se devuelve None
        out["C"] = None
        print(f"⚠ Inestable: λ={lam} ≥ Nμ={N*mu}. No hay régimen estacionario ni fórmula de Erlang-C; "
              f"la cola crece ≈ (λ-Nμ)·T = {(lam - N*mu)*T:.0f} usuarios.")
    return out

# Uso de la teoría con los parámetros del grupo

P = Funciones.Parametros_ini()                     # diccionario con todos los parámetros
teo = teoria_1_1(P["lambda_llegada"], P["mu"], P["N"], P["T"])   # tablas teóricas (T = 60 min)

print(f"A = λ/μ = {P['A']:.3f} Erl | ρ = A/N = {P['rho']:.3f} | T = {P['T']:g} min\n")

print("=== TEORÍA: sistema SIN cola (Erlang-B) ===")
print(teo["B"].to_string(float_format=lambda x: f"{x:.5g}"))   # to_string en vez de display (funciona fuera de Jupyter)

if teo["C"] is not None:                           # solo si el sistema con cola es estable
    print("\n=== TEORÍA: sistema CON cola (Erlang-C) ===")
    print(teo["C"].to_string(float_format=lambda x: f"{x:.5g}"))


#1. Simule de forma general el sistema de la figura durante un tiempo de operación T configurable (por defecto, una hora).
#a. Sin cola (sistema con bloqueo, Erlang-B)
#b. Con cola (sistema de espera, Erlang-C)

# correr() ejecuta 30 veces el simulador (semillas distintas) y devuelve media e IC al 95 % de cada métrica.
# comparar() pega la columna "Teoría" y marca con True/False si la teoría cae dentro del IC.

sim_B = Funciones.correr(Funciones.simular_sin_cola, P)
print("=== SIN COLA (Erlang-B) ===")
print(Funciones.comparar(teo["B"], sim_B).to_string(float_format=lambda x: f"{x:.4g}"))

sim_C = Funciones.correr(Funciones.simular_con_cola, P)
print("\n=== CON COLA (Erlang-C) ===")
print(Funciones.comparar(teo["C"], sim_C).to_string(float_format=lambda x: f"{x:.4g}"))

Funciones.grafica_evolucion_temporal(P)      # guarda evolucion_temporal.png
teoria_1_1(1.2 * P["N"] * P["mu"], P["mu"], P["N"], 120) # imprime advertencia de inestabilidad
Funciones.grafica_inestabilidad(P, rho_inestable=1.2, T_inestable=120) # guarda inestabilidad_cola.png


#2. Prueba con traza fija.

# Aquí no hay azar: el simulador usa los tiempos entre llegadas a(k) y de servicio s(k) del grupo 1.
a, s, N, T = P["a"], P["s"], P["N_traza"], P["T"]

# ---- Sin cola ----
reg_B = []                                         # el simulador llena esta lista con (llegada, inicio, fin) de cada usuario
res_B = Funciones.simular_sin_cola(None, None, N, T, None, a=a, s=s, registro=reg_B)   # lam, mu y rng no se usan con traza
print("=== TRAZA: SIN COLA ===")
print(Funciones.tabla_eventos(reg_B).to_string(index=False))   # tabla de eventos para comparar con la hecha a mano
Funciones.verificar(res_B, {                       # valores calculados a mano: debe decir OK en cada fila
    "Conexiones generadas": 10,
    "Conexiones cursadas": 8,
    "Conexiones rechazadas": 2,
    "Tiempo bloqueado [min]": 13,
    "Duración total conexiones [min]": 41,
})

# ---- Con cola ----
reg_C = []
res_C = Funciones.simular_con_cola(None, None, N, T, None, a=a, s=s, registro=reg_C)
print("\n=== TRAZA: CON COLA ===")
print(Funciones.tabla_eventos(reg_C).to_string(index=False))
Funciones.verificar(res_C, {
    "Conexiones generadas": 10,
    "Conexiones cursadas": 10,
    "Conexiones en espera": 5,
    "Cola al finalizar (esperada)": 0,
    "Espera media Wq [min] (todos)": 0.8,
    "Espera media | espera>0 [min]": 1.6,
    "Espera mínima [min] (aprox.)": 1,
    "Espera máxima [min] (aprox.)": 2,
    "Tiempo todos ocupados [min]": 21,
    "Duración total atenciones [min]": 50,
    "Longitud media de la cola Lq": 8 / 60,
})

#3. Modelo CTMC.

lam, mu, N, A, K = P["lambda_llegada"], P["mu"], P["N"], P["A"], P["K"]

# ---- Sin cola: cadena con estados 0..N ----
Q_B = Funciones.matriz_Q(lam, mu, N, N)            # matriz generadora (tasas de transición)
pi_B = Funciones.resolver_pi(Q_B)                  # distribución estacionaria: pi Q = 0, suma(pi) = 1
print("Q (sin cola):\n", Q_B)
print("pi:", pi_B, "| suma =", pi_B.sum(), "| residuo =", np.abs(pi_B @ Q_B).max())   # comprobaciones numéricas
print("Bloqueo CTMC:", pi_B[N], "| Erlang-B:", Funciones.erlang_b(A, N))   # bloqueo = prob. del estado N

# ---- Con cola: cadena con estados 0..K (truncada en K) ----
Q_C = Funciones.matriz_Q(lam, mu, N, K)
pi_C = Funciones.resolver_pi(Q_C)
P_espera = pi_C[N:].sum()                          # espera = prob. de que haya N o más usuarios
Lq = sum((i - N) * pi_C[i] for i in range(N + 1, K + 1))   # longitud media de cola: sum (i - N) * pi_i
print("\nP(espera) CTMC:", P_espera, "| Erlang-C:", Funciones.erlang_c(A, N))
print("Lq CTMC:", Lq, "| fórmula:", Funciones.erlang_c(A, N) * A / (N - A))

# ---- Justificación de K: se resuelve la cadena con distintos K y se mira que los resultados dejen de cambiar ----
filas = []
for k in [3, 5, 10, 15, 20, 30, 50]:
    p = Funciones.resolver_pi(Funciones.matriz_Q(lam, mu, N, k))
    # abs(p[k]) porque con K grande aparece ruido numérico (~1e-17) que puede salir negativo
    filas.append([k, abs(p[k]), p[N:].sum(), sum((i - N) * p[i] for i in range(N + 1, k + 1))])
print("\n", pd.DataFrame(filas, columns=["K", "pi_K", "P(espera)", "Lq"]).to_string(index=False))

# K mínimo: el primer K cuya probabilidad en el último estado ya es menor que la tolerancia (1e-8)
K_min = N + 1
while abs(Funciones.resolver_pi(Funciones.matriz_Q(lam, mu, N, K_min))[K_min]) >= P["tolerancia"]:
    K_min += 1
print("K mínimo con pi_K <", P["tolerancia"], ":", K_min)

# ---- Comparación con la simulación: fracción del tiempo que el simulador pasa en cada estado ----
mB, hB = Funciones.simular_estados(Funciones.simular_sin_cola, P, N)   # media y medio ancho del IC por estado
mC, hC = Funciones.simular_estados(Funciones.simular_con_cola, P, K)
print("\nBloqueo sim:", mB[N], "| P(espera) sim:", mC[N:].sum(),
      "| Lq sim:", sum((i - N) * mC[i] for i in range(N + 1, K + 1)))
Funciones.grafica_estados(pi_B, mB, pi_C, mC)      # barras CTMC vs simulación (guarda estados_ctmc.png)


#4. Validación.

# Corre ambos simuladores 'corridas' veces para una combinación (N, rho), en régimen estacionario
# (T_estacionario con calentamiento descartado) y devuelve dos tablas: una por sistema, una fila por corrida.
def correr_combinacion(N, rho, P, corridas):
    return Funciones.correr_estacionario_combinacion(N, rho, P, corridas)

# Valores teóricos (estacionarios) de las cinco métricas que se validan
def teoria_validacion(N, rho, mu):
    lam = rho * N * mu
    A = lam / mu
    B = Funciones.erlang_b(A, N)
    C = Funciones.erlang_c(A, N)
    return {"Cong. de llamada": B, "Cong. de tiempo": B,
            "P(espera)": C, "Wq [min]": C / (N * mu - lam), "Lq": C * A / (N - A)}

# 1) Contraste con tablas clásicas de Erlang-B (GoS 1 %): cada línea debe dar B ≈ 0.0100
# (ojo: este bucle reasigna N y A; más abajo se vuelven a definir donde hace falta)
for N, A in [(2, 0.153), (5, 1.36), (10, 4.46)]:
    print(f"N={N}, A={A}: B = {Funciones.erlang_b(A, N):.4f}")

# 2) Cinco combinaciones (N, rho), usando rho_validacion de Parametros_ini
N_validacion = [1, 2, 5, 8, 10]                    # N de cada combinación; se emparejan con rho = 0.2, 0.4, 0.6, 0.8, 0.9
filas = []
for N, rho in zip(N_validacion, P["rho_validacion"]):
    dfB, dfC = correr_combinacion(N, rho, P, P["corridas"])
    teo = teoria_validacion(N, rho, P["mu"])       # (reasigna 'teo'; ya no se necesita el del punto 1)
    for df in (dfB, dfC):                          # se recorre cada métrica de ambos sistemas
        for col in df.columns:
            media, hw = Funciones.intervalo(df[col], P["confianza"])   # media e IC de las 30 corridas
            filas.append([N, rho, col, teo[col], media, media - hw, media + hw,
                          media - hw <= teo[col] <= media + hw,     # ¿la teoría cae dentro del IC?
                          abs(media - teo[col]) / teo[col]])        # error relativo
tabla = pd.DataFrame(filas, columns=["N", "rho", "Métrica", "Teoría", "Media sim",
                                     "IC inf", "IC sup", "Dentro", "Error rel"])
print(tabla.to_string(index=False, float_format=lambda x: f"{x:.5g}"))
print("Dentro del IC:", tabla["Dentro"].sum(), "de", len(tabla))

# 3) Ancho del IC vs número de corridas (N=2, rho=0.4)
# Se corren 200 corridas una sola vez y luego se calcula el IC con las primeras m de ellas.
dfB, dfC = correr_combinacion(2, 0.4, P, 200)
ms = [5, 10, 20, 30, 50, 100, 200]
anchos_B, anchos_C, filas = [], [], []
for m in ms:
    _, hB = Funciones.intervalo(dfB["Cong. de llamada"][:m], P["confianza"])
    _, hC = Funciones.intervalo(dfC["Wq [min]"][:m], P["confianza"])
    anchos_B.append(hB)
    anchos_C.append(hC)
    filas.append([m, hB, hB * np.sqrt(m), hC, hC * np.sqrt(m)])
print(pd.DataFrame(filas, columns=["m", "h llamada", "h*sqrt(m)", "h Wq", "h*sqrt(m) Wq"])
      .to_string(index=False, float_format=lambda x: f"{x:.4g}"))

Funciones.grafica_ancho(ms, anchos_B, anchos_C)    # ancho del IC (normalizado) vs m, frente a la curva 1/raíz(m)


#5. Régimen transitorio.

P = Funciones.Parametros_ini()                     # se recarga P y se restablece N (el punto 4 lo había cambiado)
N, mu = P["N"], P["mu"]
corridas_transitorio = 200                         # 200 corridas (en vez de 30) para ver el sesgo con poco ruido

filas = []
for rho in P["rho_transitorio"]:                   # 0.5, 0.8, 0.95
    lam = rho * N * mu
    A = lam / mu
    teo = Funciones.erlang_c(A, N) / (N * mu - lam)       # Wq estacionario teórico: es la referencia
    for T in P["tiempos_transitorio"]:                    # 60, 240, 1440 min
        # una misma corrida se evalúa sin descartar (0), descartando 25 % y 50 % del tiempo inicial
        series = Funciones.wq_por_calentamiento(N, rho, T, [0.0, 0.25, 0.5], P, corridas_transitorio)
        for f, serie in series.items():
            media, hw = Funciones.intervalo(serie, P["confianza"])
            filas.append([rho, T, f"{int(f * 100)} %", teo, media, media - hw, media + hw,
                          media - hw <= teo <= media + hw,            # ¿teoría dentro del IC?
                          100 * (media - teo) / teo])                 # sesgo relativo en %: negativo = subestima
tabla = pd.DataFrame(filas, columns=["rho", "T [min]", "Descartado", "Wq teórico", "Media sim",
                                     "IC inf", "IC sup", "Dentro", "Sesgo [%]"])
print(tabla.to_string(index=False, float_format=lambda x: f"{x:.4g}"))

Funciones.grafica_transitoria(P, N)                # espera media según el instante de llegada, entre Wq teórico

#6. Insensibilidad.

# Se repiten ambos sistemas cambiando SOLO la distribución del servicio (misma media 1/mu):
# exponencial ("exp"), determinística ("det") e hiperexponencial con CV = 2 ("hiper").
# Corre las 30 corridas de ambos sistemas con un tipo de servicio, en régimen estacionario
# (T_estacionario con calentamiento descartado), y devuelve dos tablas: una por sistema, una fila por corrida.
def correr_servicio(N, rho, P, servicio):
    return Funciones.correr_estacionario_combinacion(
        N, rho, P, P["corridas"], servicio=servicio, incluir_pi=True
    )

P = Funciones.Parametros_ini()                     # se recarga P y se restablece N (el punto 4 lo había cambiado)
N, mu = P["N"], P["mu"]

# a) Comprobar que los tres servicios tienen media 1/mu y el CV pedido (se generan muchas muestras y se miden)
rng = np.random.default_rng(0)
for tipo in ["exp", "det", "hiper"]:
    x = Funciones.generar_servicios_vec(400000, mu, tipo, rng, P["CV_servicio"])
    print(tipo, "media =", round(x.mean(), 4), "| CV =", round(x.std() / x.mean(), 3))

# b) Resultados para dos cargas (rho = 0.4 es la del grupo; rho = 0.8 hace más visibles las diferencias)
for rho in [0.4, 0.8]:
    lam = rho * N * mu
    A = lam / mu
    C = Funciones.erlang_c(A, N)
    wq = C / (N * mu - lam)                        # Wq teórico para servicio exponencial (M/M/N)
    print(f"\n=== rho = {rho} | Erlang-B = {Funciones.erlang_b(A, N):.4f} | "
          f"Erlang-C = {C:.4f} | Wq M/M/N = {wq:.4f} ===")
    resumen = {}
    for servicio in ["exp", "det", "hiper"]:
        dfB, dfC = correr_servicio(N, rho, P, servicio)
        resumen[servicio] = pd.concat([dfB.mean(), dfC.mean()])     # media de las corridas, métrica por métrica
    # Qué mirar: sin cola (congestiones y pi_i) NO debe cambiar entre columnas; con cola (Wq, Lq) SÍ.
    print(pd.DataFrame(resumen).to_string(float_format=lambda x: f"{x:.4g}"))
    # Aproximación de Allen-Cunneen: Wq(M/G/N) ≈ (1 + CV^2)/2 * Wq(M/M/N)
    # factor 0.5 para determinístico (CV = 0) y 2.5 para CV = 2
    print("Wq aprox. determinístico:", round(0.5 * wq, 4),
          "| Wq aprox. hiperexp.:", round((1 + P["CV_servicio"] ** 2) / 2 * wq, 4))


#7. Congestión de tiempo y de llamada.

P = Funciones.Parametros_ini()                     # se recarga P y se restablecen N y mu
N, mu = P["N"], P["mu"]

# a) Llegadas de Poisson: las dos congestiones coinciden

# Para cada combinación (N, rho) se mide, corrida por corrida, la DIFERENCIA (tiempo - llamada)
# y se calcula su IC al 95 %: si el IC contiene al 0, no hay evidencia de que sean distintas.
N_poisson = [1, 2, 5, 8, 10]
filas = []
for Nn, rho in zip(N_poisson, P["rho_validacion"]):
    dfB, _ = Funciones.correr_estacionario_combinacion(Nn, rho, P, P["corridas"])
    tiempos = dfB["Cong. de tiempo"].to_numpy()
    llamadas = dfB["Cong. de llamada"].to_numpy()
    difs = tiempos - llamadas
    mt, _ = Funciones.intervalo(tiempos, P["confianza"])
    ml, _ = Funciones.intervalo(llamadas, P["confianza"])
    md, hd = Funciones.intervalo(difs, P["confianza"])
    lam = rho * Nn * mu
    filas.append([Nn, rho, Funciones.erlang_b(lam / mu, Nn), mt, ml, md, md - hd, md + hd,
                  md - hd <= 0 <= md + hd])
print("=== POISSON: congestión de tiempo vs de llamada ===")
print(pd.DataFrame(filas, columns=["N", "rho", "Erlang-B", "Tiempo", "Llamada", "Dif.",
                                   "IC inf", "IC sup", "0 dentro"]).to_string(index=False, float_format=lambda x: f"{x:.4g}"))

# b) K fuentes finitas: ahora las dos congestiones son distintas

K, alpha = P["K_fuentes"], P["alpha"]
a = alpha / mu
tiempos, llamadas, difs = [], [], []
for i in range(P["corridas"]):
    rng = np.random.default_rng(P["semilla"] + i)
    d = Funciones.simular_fuentes_finitas_estacionario(
        alpha, mu, N, K, P["T_calentamiento"], P["T_estacionario"], rng
    )
    tiempos.append(d["Cong. de tiempo"])
    llamadas.append(d["Cong. de llamada"])
    difs.append(d["Cong. de tiempo"] - d["Cong. de llamada"])
print(f"\n=== FUENTES FINITAS: K = {K}, alpha = {alpha}, N = {N} ===")
for nombre, serie, teo in [("Congestión de tiempo", tiempos, Funciones.engset_tiempo(K, a, N)),
                           ("Congestión de llamada", llamadas, Funciones.engset_llamada(K, a, N)),
                           ("Diferencia (tiempo - llamada)", difs,
                            Funciones.engset_tiempo(K, a, N) - Funciones.engset_llamada(K, a, N))]:
    media, hw = Funciones.intervalo(serie, P["confianza"])
    print(f"{nombre:30s} teoría (Engset) = {teo:.5f} | sim = {media:.5f} | "
          f"IC = [{media - hw:.5f}, {media + hw:.5f}] | dentro: {media - hw <= teo <= media + hw}")
print("Con Poisson y el mismo lambda = K*alpha, Erlang-B daría:", round(Funciones.erlang_b(K * alpha / mu, N), 5))


# c) Variando K con el tráfico total lambda = K*alpha fijo: con K grande se parece cada vez más a Poisson

Ks = [3, 4, 8, 20, 100]
filas, t_sim, l_sim = [], [], []
for Kk in Ks:
    al = P["lambda_llegada"] / Kk
    tt, ll = [], []
    for i in range(P["corridas"]):
        rng = np.random.default_rng(P["semilla"] + i)
        d = Funciones.simular_fuentes_finitas_estacionario(
            al, mu, N, Kk, P["T_calentamiento"], P["T_estacionario"], rng
        )
        tt.append(d["Cong. de tiempo"])
        ll.append(d["Cong. de llamada"])
    mt, _ = Funciones.intervalo(tt, P["confianza"])
    ml, _ = Funciones.intervalo(ll, P["confianza"])
    t_sim.append(mt)
    l_sim.append(ml)
    filas.append([Kk, al, Funciones.engset_tiempo(Kk, al / mu, N), mt,
                  Funciones.engset_llamada(Kk, al / mu, N), ml])
print("\n=== VARIANDO K (lambda = K*alpha = 0.8 fijo) ===")
print(pd.DataFrame(filas, columns=["K", "alpha", "Tiempo teo", "Tiempo sim", "Llamada teo", "Llamada sim"])
      .to_string(index=False, float_format=lambda x: f"{x:.4g}"))
Funciones.grafica_fuentes(Ks, t_sim, l_sim, P["lambda_llegada"], mu, N)    # curvas Engset + puntos simulados

#8. Dimensionamiento.

P = Funciones.Parametros_ini()
A_grupo = P["A"]                                   # tráfico del grupo
A_crec = A_grupo * (1 + P["crecimiento"])          # tráfico con +30 %
GoS = P["GoS"]                                     # objetivo: 1 %

# a) Curvas GoS vs N: para cada A se aumenta N hasta que el GoS teórico baja de 2e-4
traficos = [0.5, A_grupo, A_crec, 2, 4, 8]
curvas, filas = {}, []
for A in traficos:
    Ns, sim = [], []
    N = 1
    while True:
        m, hw = Funciones.gos_simulado(A, N, P)    # 30 corridas de T = 2000 min
        Ns.append(N)
        sim.append(m)
        filas.append([A, N, Funciones.erlang_b(A, N), m, m - hw, m + hw])
        if Funciones.erlang_b(A, N) < 2e-4:
            break
        N += 1
    curvas[A] = (Ns, sim)
tabla = pd.DataFrame(filas, columns=["A", "N", "GoS Erlang-B", "GoS sim", "IC inf", "IC sup"])
print(tabla[tabla["A"].isin([A_grupo, A_crec])].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

# b) Circuitos necesarios para GoS <= 1 %: teoría (Erlang-B) vs simulación
print("\nA [Erl]   N teórico   N simulado")
for A in traficos:
    Nt = Funciones.circuitos_necesarios(A, GoS)
    Ns, sim = curvas[A]
    Nsim = next(n for n, g in zip(Ns, sim) if g <= GoS)    # primer N cuyo GoS simulado cumple
    print(f"{A:<10g}{Nt:<12d}{Nsim}")
N_grupo = Funciones.circuitos_necesarios(A_grupo, GoS)
N_crec = Funciones.circuitos_necesarios(A_crec, GoS)
print(f"\nGrupo: A = {A_grupo:g} -> N = {N_grupo} | +30 %: A = {A_crec:g} -> N = {N_crec}")

# c) Economía de escala: tráfico máximo por circuito con GoS = 1 %
print("\n N    A_max   A_max/N")
for n in [1, 2, 4, 5, 8, 10, 20, 50, 100]:
    a = Funciones.trafico_maximo(n, GoS)
    print(f"{n:>3d}  {a:7.3f}  {a / n:.3f}")

# d) Sensibilidad: se parte del punto de operación (A_grupo, N_grupo) y se cambia una magnitud a la vez
B0 = Funciones.erlang_b(A_grupo, N_grupo)
m0, _ = Funciones.gos_simulado(A_grupo, N_grupo, P)
print(f"\nBase: A = {A_grupo:g}, N = {N_grupo}: GoS sim = {m0:.4f} | Erlang-B = {B0:.4f}")
for nombre, A, N in [("Tráfico +30 %", A_crec, N_grupo),
                     ("Un circuito menos", A_grupo, N_grupo - 1),
                     ("Un circuito más", A_grupo, N_grupo + 1)]:
    m, hw = Funciones.gos_simulado(A, N, P)
    b = Funciones.erlang_b(A, N)
    print(f"{nombre:20s} sim = {m:.4f} ± {hw:.4f} (x{m / m0:.2f}) | Erlang-B = {b:.4f} (x{b / B0:.2f})")
# elasticidad exacta: d ln B / d ln A = N - A(1 - B)
print("Elasticidad al tráfico:", N_grupo - A_grupo * (1 - B0))

Funciones.grafica_dimensionamiento(curvas, N_grupo, A_grupo, N_crec, A_crec, GoS)   # guarda dimensionamiento.png


'''
2. Sistema con órbita
'''

