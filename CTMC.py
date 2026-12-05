import Funciones
import heapq
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

plt.rcParams.update({"font.size": 14, "axes.titlesize": 16, "axes.labelsize": 14,
                     "legend.fontsize": 12, "figure.figsize": (11, 5), "axes.grid": True})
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

'''
uso con los parámetros 
teo = teoria_1_1(LAM, MU, N, T_DEF)
print(f"A = λ/μ = {LAM/MU:.3f} Erl | ρ = A/N = {LAM/(MU*N):.3f} | T = {T_DEF:g} min\n")
print("=== TEORÍA: sistema SIN cola (Erlang-B) ===");  display(teo["B"].style.format("{:.5g}"))
if teo["C"] is not None:
    print("=== TEORÍA: sistema CON cola (Erlang-C) ==="); display(teo["C"].style.format("{:.5g}"))
'''

#1. Simule de forma general el sistema de la figura durante un tiempo de operación T configurable (por defecto, una hora).
#a. Sin cola (sistema con bloqueo, Erlang-B)


#b. Con cola (sistema de espera, Erlang-C)

#2. Prueba con traza fija.

#3. Modelo CTMC.

#4. Validación.

#5. Régimen transitorio.

#6. Insensibilidad.

#7. Congestión de tiempo y de llamada.

#8. Dimensionamiento.

'''
2. Sistema con órbita
'''