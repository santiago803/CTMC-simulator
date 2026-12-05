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
def erlang_b(A, N):
    B = 1.0
    for k in range(1, N + 1):
        B = A * B / (k + A * B)
    return B

def erlang_c(A, N):
    if A >= N:
        return 1.0
    B = erlang_b(A, N)
    return N * B / (N - A * (1 - B))

# valores teóricos del punto 1.1 (régimen estacionario)
def teoria_1_1(lam, mu, N, T):
    A = lam / mu
    out = {}

    #Sin cola (Erlang-B) 
    B = erlang_b(A, N)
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
        C = erlang_c(A, N)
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

def simular_sin_cola(lam, mu, N, T, rng, a=None, s=None, registro=None):
    llegadas, servicios = Funciones.preparar(lam, mu, T, rng, a, s)
    libre_en = [0.0] * N
    intervalos = []
    cursadas = 0
    rechazadas = 0
    trafico_ofrecido = sum(servicios)

    for u in range(len(llegadas)):
        t = llegadas[u]
        sv = servicios[u]
        k = None
        for i in range(N):
            if libre_en[i] <= t:      # si coincide con una salida, primero sale
                k = i
                break
        if k is None:
            rechazadas += 1
            if registro is not None:
                registro.append({"usuario": u + 1, "llegada": t, "inicio": None, "fin": None})
        else:
            libre_en[k] = t + sv
            intervalos.append((t, t + sv))
            cursadas += 1
            if registro is not None:
                registro.append({"usuario": u + 1, "llegada": t, "inicio": t, "fin": t + sv})

    generadas = len(llegadas)
    duracion = sum(min(fin, T) - ini for ini, fin in intervalos)
    bloqueado = Funciones.tiempo_todos_ocupados(intervalos, N, T)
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

#b. Con cola (sistema de espera, Erlang-C)

def simular_con_cola(lam, mu, N, T, rng, a=None, s=None, registro=None):
    llegadas, servicios = Funciones.preparar(lam, mu, T, rng, a, s)
    libre_en = [0.0] * N
    intervalos = []
    esperas = []
    cursadas = 0
    en_cola_final = 0
    area_cola = 0.0
    trafico_ofrecido = sum(servicios)

    for u in range(len(llegadas)):
        t = llegadas[u]
        sv = servicios[u]
        k = libre_en.index(min(libre_en))
        inicio = max(t, libre_en[k])
        libre_en[k] = inicio + sv
        esperas.append(inicio - t)
        if registro is not None:
            registro.append({"usuario": u + 1, "llegada": t, "inicio": inicio, "fin": inicio + sv})

        area_cola += min(inicio, T) - t
        if inicio <= T:
            cursadas += 1
            intervalos.append((inicio, inicio + sv))
        else:
            en_cola_final += 1

    generadas = len(llegadas)
    esperas = np.array(esperas)
    quienes_esperan = esperas[esperas > 1e-12]
    duracion = sum(min(fin, T) - ini for ini, fin in intervalos)

    if len(quienes_esperan) > 0:
        media_espera_pos = quienes_esperan.mean()
        espera_min = quienes_esperan.min()
        espera_max = quienes_esperan.max()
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
        "Espera media Wq [min] (todos)": esperas.mean(),
        "Espera media | espera>0 [min]": media_espera_pos,
        "Espera mínima [min] (aprox.)": espera_min,
        "Espera máxima [min] (aprox.)": espera_max,
        "Tiempo todos ocupados [min]": Funciones.tiempo_todos_ocupados(intervalos, N, T),
        "Duración total atenciones [min]": duracion,
        "P(espera)": len(quienes_esperan) / generadas,
    }

sim_B = Funciones.correr(simular_sin_cola, P)
print("=== SIN COLA (Erlang-B) ===")
print(Funciones.comparar(teo["B"], sim_B).to_string(float_format=lambda x: f"{x:.4g}"))

sim_C = Funciones.correr(simular_con_cola, P)
print("\n=== CON COLA (Erlang-C) ===")
print(Funciones.comparar(teo["C"], sim_C).to_string(float_format=lambda x: f"{x:.4g}"))

#2. Prueba con traza fija.

P = Funciones.Parametros_ini()
a, s, N, T = P["a"], P["s"], P["N_traza"], P["T"]

# ---- Sin cola ----
reg_B = []
res_B = simular_sin_cola(None, None, N, T, None, a=a, s=s, registro=reg_B)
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
res_C = simular_con_cola(None, None, N, T, None, a=a, s=s, registro=reg_C)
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

#4. Validación.

#5. Régimen transitorio.

#6. Insensibilidad.

#7. Congestión de tiempo y de llamada.

#8. Dimensionamiento.

'''
2. Sistema con órbita
'''