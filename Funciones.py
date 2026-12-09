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
