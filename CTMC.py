import Funciones
import heapq
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

'''
1. Simulador, modelo CTMC y modelos de Erlang
'''
#0. Analisis teorico

# fórmulas de Erlang 

# valores teóricos del punto 1.1 (régimen estacionario)
def teoria_1_1(lam, mu, N, T):
    A = lam / mu
    out = {}

    #Sin cola (Erlang-B) 
    B = Funciones.erlang_b(A, N)
    out["B"] = pd.DataFrame({
        "Valor teórico": [
            lam * T,                 # conexiones generadas
            lam * T * (1 - B),       # cursadas
            lam * T * B,             # rechazadas
            A,                       # tráfico ofrecido [Erl]
            A * (1 - B),             # tráfico cursado [Erl]
            A * B,                   # tráfico rechazado [Erl]
            B * T,                   # tiempo bloqueado [min]
            A * (1 - B) * T,         # duración total de las conexiones [min]
            B,                       # congestión de tiempo
            B,                       # congestión de llamada (PASTA)
            B,                       # congestión de tráfico
            B,                       # grado de servicio (GoS)
        ]},
        index=["Conexiones generadas", "Conexiones cursadas", "Conexiones rechazadas",
               "Tráfico ofrecido [Erl]", "Tráfico cursado [Erl]", "Tráfico rechazado [Erl]",
               "Tiempo bloqueado [min]", "Duración total conexiones [min]",
               "Congestión de tiempo", "Congestión de llamada", "Congestión de tráfico", "GoS"])

    #Con cola (Erlang-C): solo existe si λ < Nμ 
    if lam < N * mu:
        C =Funciones.erlang_c(A, N)
        d = N * mu - lam                       # tasa de la espera de quien espera: W | W>0 ~ Exp(Nμ-λ)
        Lq = C * A / (N - A)                   # longitud media de la cola
        n_esp = lam * T * C                    # usuarios que esperan (esperado)
        H = lambda n: sum(1.0 / k for k in range(1, int(round(n)) + 1)) if n >= 1 else 0.0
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
        out["C"] = None
        print(f"⚠ Inestable: λ={lam} ≥ Nμ={N*mu}. No hay régimen estacionario ni fórmula de Erlang-C; "
              f"la cola crece ≈ (λ-Nμ)·T = {(lam - N*mu)*T:.0f} usuarios.")
    return out

P = Funciones.Parametros_ini()
teo = teoria_1_1(P["lambda_llegada"], P["mu"], P["N"], P["T"])

print(f"A = λ/μ = {P['A']:.3f} Erl | ρ = A/N = {P['rho']:.3f} | T = {P['T']:g} min\n")

print("=== TEORÍA: sistema SIN cola (Erlang-B) ===")
print(teo["B"].to_string(float_format=lambda x: f"{x:.5g}"))

if teo["C"] is not None:
    print("\n=== TEORÍA: sistema CON cola (Erlang-C) ===")
    print(teo["C"].to_string(float_format=lambda x: f"{x:.5g}"))


#1. Simule de forma general el sistema de la figura durante un tiempo de operación T configurable (por defecto, una hora).
#a. Sin cola (sistema con bloqueo, Erlang-B)
#b. Con cola (sistema de espera, Erlang-C)

sim_B = Funciones.correr(Funciones.simular_sin_cola, P)
print("=== SIN COLA (Erlang-B) ===")
print(Funciones.comparar(teo["B"], sim_B).to_string(float_format=lambda x: f"{x:.4g}"))

sim_C = Funciones.correr(Funciones.simular_con_cola, P)
print("\n=== CON COLA (Erlang-C) ===")
print(Funciones.comparar(teo["C"], sim_C).to_string(float_format=lambda x: f"{x:.4g}"))

#2. Prueba con traza fija.


a, s, N, T = P["a"], P["s"], P["N_traza"], P["T"]

# ---- Sin cola ----
reg_B = []
res_B = Funciones.simular_sin_cola(None, None, N, T, None, a=a, s=s, registro=reg_B)
print("=== TRAZA: SIN COLA ===")
print(Funciones.tabla_eventos(reg_B).to_string(index=False))
Funciones.verificar(res_B, {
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

# ---- Sin cola ----
Q_B = Funciones.matriz_Q(lam, mu, N, N)
pi_B = Funciones.resolver_pi(Q_B)
print("Q (sin cola):\n", Q_B)
print("pi:", pi_B, "| suma =", pi_B.sum(), "| residuo =", np.abs(pi_B @ Q_B).max())
print("Bloqueo CTMC:", pi_B[N], "| Erlang-B:", Funciones.erlang_b(A, N))

# ---- Con cola ----
Q_C = Funciones.matriz_Q(lam, mu, N, K)
pi_C = Funciones.resolver_pi(Q_C)
P_espera = pi_C[N:].sum()
Lq = sum((i - N) * pi_C[i] for i in range(N + 1, K + 1))
print("\nP(espera) CTMC:", P_espera, "| Erlang-C:", Funciones.erlang_c(A, N))
print("Lq CTMC:", Lq, "| fórmula:", Funciones.erlang_c(A, N) * A / (N - A))

# ---- Justificación de K ----
filas = []
for k in [3, 5, 10, 15, 20, 30, 50]:
    p = Funciones.resolver_pi(Funciones.matriz_Q(lam, mu, N, k))
    filas.append([k, abs(p[k]), p[N:].sum(), sum((i - N) * p[i] for i in range(N + 1, k + 1))])
print("\n", pd.DataFrame(filas, columns=["K", "pi_K", "P(espera)", "Lq"]).to_string(index=False))

K_min = N + 1
while abs(Funciones.resolver_pi(Funciones.matriz_Q(lam, mu, N, K_min))[K_min]) >= P["tolerancia"]:
    K_min += 1
print("K mínimo con pi_K <", P["tolerancia"], ":", K_min)

# ---- Comparación con la simulación ----
mB, hB = Funciones.simular_estados(Funciones.simular_sin_cola, P, N)
mC, hC = Funciones.simular_estados(Funciones.simular_con_cola, P, K)
print("\nBloqueo sim:", mB[N], "| P(espera) sim:", mC[N:].sum(),
      "| Lq sim:", sum((i - N) * mC[i] for i in range(N + 1, K + 1)))
Funciones.grafica_estados(pi_B, mB, pi_C, mC)


#4. Validación.

def correr_combinacion(N, rho, P, corridas):
    mu = P["mu"]
    lam = rho * N * mu
    res_B, res_C = [], []
    for i in range(corridas):
        rng = np.random.default_rng(P["semilla"] + i)
        reg = []
        Funciones.simular_sin_cola(lam, mu, N, P["T_estacionario"], rng, registro=reg)
        res_B.append(Funciones.metricas_sin_cola(reg, N, P["T_calentamiento"], P["T_estacionario"]))

        rng = np.random.default_rng(P["semilla"] + i)
        reg = []
        Funciones.simular_con_cola(lam, mu, N, P["T_estacionario"], rng, registro=reg)
        res_C.append(Funciones.metricas_con_cola(reg, N, P["T_calentamiento"], P["T_estacionario"]))
    return pd.DataFrame(res_B), pd.DataFrame(res_C)

def teoria_validacion(N, rho, mu):
    lam = rho * N * mu
    A = lam / mu
    B = Funciones.erlang_b(A, N)
    C = Funciones.erlang_c(A, N)
    return {"Cong. de llamada": B, "Cong. de tiempo": B,
            "P(espera)": C, "Wq [min]": C / (N * mu - lam), "Lq": C * A / (N - A)}

# 1) Contraste con tablas clásicas de Erlang-B (GoS 1 %)
for N, A in [(2, 0.153), (5, 1.36), (10, 4.46)]:
    print(f"N={N}, A={A}: B = {Funciones.erlang_b(A, N):.4f}")

# 2) Cinco combinaciones (N, rho), usando rho_validacion de Parametros_ini
N_validacion = [1, 2, 5, 8, 10]
filas = []
for N, rho in zip(N_validacion, P["rho_validacion"]):
    dfB, dfC = correr_combinacion(N, rho, P, P["corridas"])
    teo = teoria_validacion(N, rho, P["mu"])
    for df in (dfB, dfC):
        for col in df.columns:
            media, hw = Funciones.intervalo(df[col], P["confianza"])
            filas.append([N, rho, col, teo[col], media, media - hw, media + hw,
                          media - hw <= teo[col] <= media + hw,
                          abs(media - teo[col]) / teo[col]])
tabla = pd.DataFrame(filas, columns=["N", "rho", "Métrica", "Teoría", "Media sim",
                                     "IC inf", "IC sup", "Dentro", "Error rel"])
print(tabla.to_string(index=False, float_format=lambda x: f"{x:.5g}"))
print("Dentro del IC:", tabla["Dentro"].sum(), "de", len(tabla))

# 3) Ancho del IC vs número de corridas (N=2, rho=0.4)
dfB, dfC = correr_combinacion(2, 0.4, P, 200)
ms = [5, 10, 20, 30, 50, 100, 200]
filas = []
for m in ms:
    _, hB = Funciones.intervalo(dfB["Cong. de llamada"][:m], P["confianza"])
    _, hC = Funciones.intervalo(dfC["Wq [min]"][:m], P["confianza"])
    filas.append([m, hB, hB * np.sqrt(m), hC, hC * np.sqrt(m)])
print(pd.DataFrame(filas, columns=["m", "h llamada", "h*sqrt(m)", "h Wq", "h*sqrt(m) Wq"])
      .to_string(index=False, float_format=lambda x: f"{x:.4g}"))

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

Funciones.grafica_ancho(ms, anchos_B, anchos_C)
#5. Régimen transitorio.

P = Funciones.Parametros_ini()
N, mu = P["N"], P["mu"]
corridas_transitorio = 200

filas = []
for rho in P["rho_transitorio"]:
    lam = rho * N * mu
    A = lam / mu
    teo = Funciones.erlang_c(A, N) / (N * mu - lam)
    for T in P["tiempos_transitorio"]:
        series = Funciones.wq_por_calentamiento(N, rho, T, [0.0, 0.25, 0.5], P, corridas_transitorio)
        for f, serie in series.items():
            media, hw = Funciones.intervalo(serie, P["confianza"])
            filas.append([rho, T, f"{int(f * 100)} %", teo, media, media - hw, media + hw,
                          media - hw <= teo <= media + hw, 100 * (media - teo) / teo])
tabla = pd.DataFrame(filas, columns=["rho", "T [min]", "Descartado", "Wq teórico", "Media sim",
                                     "IC inf", "IC sup", "Dentro", "Sesgo [%]"])
print(tabla.to_string(index=False, float_format=lambda x: f"{x:.4g}"))

Funciones.grafica_transitoria(P, N)

#6. Insensibilidad.

#7. Congestión de tiempo y de llamada.

#8. Dimensionamiento.

'''
2. Sistema con órbita
'''