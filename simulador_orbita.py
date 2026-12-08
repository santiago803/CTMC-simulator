# Simulador de eventos discretos del sistema con orbita.
import random
import numpy as np
import matplotlib.pyplot as plt

from Funciones import Parametros_ini

from modelo_teorico_orbita import (
    resolver_modelo,
    media_orbita_un_servidor,
    imprimir_tabla
)

# Obtenemos los parametros generales.
parametros = Parametros_ini()

# 1. INICIALIZACION DEL SIMULADOR

def simular_orbita(N, lambda_llegada, mu, nu, theta,
                   T, semilla):

    # Generador de numeros aleatorios.
    rng = random.Random(semilla)

    # Reloj de simulacion.
    reloj = 0.0

    # Estado inicial del sistema.
    servidores = []
    orbita = []

    # Contadores de usuarios.
    generados = 0
    cursados = 0
    enviados_orbita = 0
    renunciados = 0
    servicios_terminados = 0

    # Contadores de reintentos.
    reintentos_exitosos = 0
    reintentos_fallidos = 0

    # Acumuladores de tiempo.
    tiempo_ocupacion_completa = 0.0
    area_servidores = 0.0
    area_orbita = 0.0

    # Tiempos individuales de los usuarios.
    tiempos_sistema = []
    tiempos_orbita = []

    # Historial para las graficas.
    historial_tiempo = [0.0]
    historial_servidores = [0]
    historial_orbita = [0]

    # Prueba temporal de inicializacion.
    return {
        "reloj": reloj,
        "servidores_ocupados": len(servidores),
        "usuarios_orbita": len(orbita),
        "generados": generados,
        "cursados": cursados,
        "renunciados": renunciados
    }



# 2. GENERACION DE TIEMPOS ALEATORIOS
def generar_tiempo(rng, tasa):

    if tasa > 0:
        return rng.expovariate(tasa)

    return float("inf")



# 3. SELECCION DEL PROXIMO EVENTO
def seleccionar_evento(rng, i, n, lambda_llegada,
                       mu, nu, theta):

    # Tiempo hasta una nueva llegada.
    tiempo_llegada = generar_tiempo(
        rng, lambda_llegada
    )

    # Tiempo hasta la finalizacion de un servicio.
    tiempo_servicio = generar_tiempo(
        rng, i * mu
    )

    # Tiempo hasta un reintento desde la orbita.
    tiempo_reintento = generar_tiempo(
        rng, n * nu
    )

    # Tiempo hasta una renuncia.
    tiempo_renuncia = generar_tiempo(
        rng, n * theta
    )

    # Asociamos los eventos con sus tiempos.
    eventos = {
        "llegada": tiempo_llegada,
        "servicio": tiempo_servicio,
        "reintento": tiempo_reintento,
        "renuncia": tiempo_renuncia
    }

    # Seleccionamos el evento con menor tiempo.
    evento = min(eventos, key=eventos.get)
    tiempo_evento = eventos[evento]
    return evento, tiempo_evento



# 4. PROCESAMIENTO DE LLEGADAS

def procesar_llegada(servidores, orbita, N, reloj, id_usuario):

    # Creamos un nuevo usuario.
    usuario = {
        "id": id_usuario,
        "llegada": reloj,
        "entrada_orbita": None,
        "inicio_servicio": None
    }

    # Verificamos si existe un servidor libre.
    if len(servidores) < N:

        usuario["inicio_servicio"] = reloj

        servidores.append(usuario)

        return "servicio"

    # Si todos estan ocupados, ingresa a la orbita.
    else:

        usuario["entrada_orbita"] = reloj

        orbita.append(usuario)

        return "orbita"



# 5. FINALIZACION DE SERVICIOS
def procesar_servicio(rng, servidores, reloj):

    # Verificamos que existan usuarios en servicio.
    if len(servidores) == 0:
        return None

    # Seleccionamos aleatoriamente un usuario.
    posicion = rng.randrange(len(servidores))

    # Retiramos al usuario del servidor.
    usuario = servidores.pop(posicion)

    # Registramos el instante de salida.
    usuario["salida"] = reloj

    # Calculamos el tiempo total en el sistema.
    usuario["tiempo_sistema"] = (
        reloj - usuario["llegada"]
    )

    # Calculamos la duracion del servicio.
    usuario["tiempo_servicio"] = (
        reloj - usuario["inicio_servicio"]
    )

    return usuario


# Prueba de funcionamiento.
if __name__ == "__main__":

    resultado = simular_orbita(
        parametros["N"],
        parametros["lambda_llegada"],
        parametros["mu"],
        parametros["nu"],
        parametros["theta"],
        parametros["T"],
        parametros["semilla"]
    )

    imprimir_tabla(
        "ESTADO INICIAL DEL SIMULADOR",
        ["Variable", "Valor"],
        [
            [nombre, valor]
            for nombre, valor in resultado.items()
        ]
    )


    # PRUEBA DE SELECCION DE EVENTOS

    rng = random.Random(parametros["semilla"])

    estados_prueba = [
        (0, 0),
        (3, 0),
        (3, 2),
        (5, 4)
    ]

    filas = []

    for i, n in estados_prueba:

        evento, tiempo = seleccionar_evento(
            rng,
            i,
            n,
            parametros["lambda_llegada"],
            parametros["mu"],
            parametros["nu"],
            parametros["theta"]
        )

        filas.append([
            i,
            n,
            evento,
            f"{tiempo:.6f}"
        ])

    imprimir_tabla(
        "PRUEBA DE SELECCION DE EVENTOS",
        [
            "Servidores ocupados",
            "Usuarios orbita",
            "Evento",
            "Tiempo (min)"
        ],
        filas
    )


    # PRUEBA DE PROCESAMIENTO DE LLEGADAS

    servidores_prueba = []
    orbita_prueba = []

    N_prueba = parametros["N"]

    filas = []

    # Generamos N + 2 llegadas consecutivas.
    for k in range(1, N_prueba + 3):

        destino = procesar_llegada(
            servidores_prueba,
            orbita_prueba,
            N_prueba,
            float(k),
            k
        )

        filas.append([
            k,
            destino,
            len(servidores_prueba),
            len(orbita_prueba)
        ])

    imprimir_tabla(
        "PRUEBA DE PROCESAMIENTO DE LLEGADAS",
        [
            "Usuario",
            "Destino",
            "Servidores ocupados",
            "Usuarios orbita"
        ],
        filas
    )



    # PRUEBA DE FINALIZACION DE SERVICIOS
    rng_servicio = random.Random(parametros["semilla"])
    filas_servicio = []
    # Simulamos dos finalizaciones de servicio.
    for reloj_prueba in [8.0, 10.0]:

        usuario = procesar_servicio(
            rng_servicio,
            servidores_prueba,
            reloj_prueba
        )

        filas_servicio.append([
            usuario["id"],
            usuario["llegada"],
            usuario["salida"],
            usuario["tiempo_sistema"],
            usuario["tiempo_servicio"],
            len(servidores_prueba),
            len(orbita_prueba)
        ])

    imprimir_tabla(
        "PRUEBA DE FINALIZACION DE SERVICIOS",
        [
            "Usuario",
            "Llegada",
            "Salida",
            "T. sistema",
            "T. servicio",
            "Ocupados",
            "Orbita"
        ],
        filas_servicio
    )