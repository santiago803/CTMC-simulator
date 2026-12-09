"""Simulador de eventos discretos para el sistema sin cola con órbita."""
from __future__ import annotations

import random
from statistics import fmean

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from Funciones import Parametros_ini


parametros = Parametros_ini()


def generar_tiempo(rng, tasa):
    return rng.expovariate(tasa) if tasa > 0 else float("inf")


def seleccionar_evento(rng, i, n, lambda_llegada, mu, nu, theta):
    """Selecciona el próximo evento de las tasas agregadas de la CTMC."""
    tasas = {
        "llegada": lambda_llegada,
        "servicio": i * mu,
        "reintento": n * nu,
        "renuncia": n * theta,
    }
    total = sum(tasas.values())
    if total <= 0:
        return None, float("inf")
    u = rng.random() * total
    acumulada = 0.0
    for evento, tasa in tasas.items():
        acumulada += tasa
        if u <= acumulada:
            return evento, generar_tiempo(rng, total)
    return "renuncia", generar_tiempo(rng, total)


def procesar_llegada(servidores, orbita, N, reloj, id_usuario):
    usuario = {
        "id": id_usuario,
        "llegada": reloj,
        "entrada_orbita": None,
        "inicio_servicio": None,
        "tiempo_orbita": 0.0,
    }
    if len(servidores) < N:
        usuario["inicio_servicio"] = reloj
        servidores.append(usuario)
        return "servicio"
    usuario["entrada_orbita"] = reloj
    orbita.append(usuario)
    return "orbita"


def procesar_servicio(rng, servidores, reloj):
    if not servidores:
        return None
    usuario = servidores.pop(rng.randrange(len(servidores)))
    usuario["salida"] = reloj
    usuario["tiempo_sistema"] = reloj - usuario["llegada"]
    usuario["tiempo_servicio"] = reloj - usuario["inicio_servicio"]
    return usuario


def procesar_reintento(rng, servidores, orbita, N, reloj):
    if not orbita:
        return "sin_usuarios", None
    if len(servidores) == N:
        return "fallido", None
    usuario = orbita.pop(rng.randrange(len(orbita)))
    usuario["inicio_servicio"] = reloj
    usuario["tiempo_orbita"] = reloj - usuario["entrada_orbita"]
    servidores.append(usuario)
    return "exitoso", usuario


def procesar_renuncia(rng, orbita, reloj):
    if not orbita:
        return None
    usuario = orbita.pop(rng.randrange(len(orbita)))
    usuario["salida"] = reloj
    usuario["tiempo_sistema"] = reloj - usuario["llegada"]
    usuario["tiempo_orbita"] = reloj - usuario["entrada_orbita"]
    return usuario


def _media(valores):
    return fmean(valores) if valores else 0.0


def simular_orbita(N, lambda_llegada, mu, nu, theta, T, semilla,
                   calentamiento=0.0, registrar_historial=True):
    """Simula una corrida.

    El calentamiento solo afecta la medición estacionaria en observacion; la
    trayectoria y los contadores generales cubren todo el intervalo T.
    """
    if N <= 0 or T <= 0 or mu <= 0 or lambda_llegada < 0 or nu < 0 or theta < 0:
        raise ValueError("Parámetros inválidos.")
    if not 0 <= calentamiento < T:
        raise ValueError("El calentamiento debe cumplir 0 <= calentamiento < T.")

    rng, reloj = random.Random(semilla), 0.0
    servidores, orbita = [], []
    generados = cursados = enviados_orbita = renunciados = servicios_terminados = 0
    reintentos_exitosos = reintentos_fallidos = 0
    area_servidores = area_orbita = tiempo_ocupacion_completa = 0.0
    tiempos_sistema, tiempos_orbita, tiempos_orbita_todos, duraciones_servicio = [], [], [], []

    historial_tiempo, historial_servidores, historial_orbita = [0.0], [0], [0]
    obs = {
        "generados": 0, "cursados": 0, "enviados_orbita": 0, "renunciados": 0,
        "servicios_terminados": 0, "area_servidores": 0.0, "area_orbita": 0.0,
        "tiempo_ocupacion_completa": 0.0, "tiempos_sistema": [],
        "tiempos_orbita": [],
    }
    # Estas comprobaciones se actualizan en cada evento, sin almacenar
    # toda la trayectoria durante las simulaciones largas.
    comprobaciones = {
        "Capacidad": True,
        "Órbita no negativa": True,
        "Historial cronológico": True,
        "Balances durante la corrida": True,
    }

    while reloj < T:
        ocupados, en_orbita = len(servidores), len(orbita)
        evento, espera = seleccionar_evento(
            rng, ocupados, en_orbita, lambda_llegada, mu, nu, theta
        )
        siguiente = min(T, reloj + espera)
        comprobaciones["Historial cronológico"] &= siguiente >= reloj
        intervalo = siguiente - reloj
        area_servidores += ocupados * intervalo
        area_orbita += en_orbita * intervalo
        if ocupados == N:
            tiempo_ocupacion_completa += intervalo

        observado = max(0.0, siguiente - max(reloj, calentamiento))
        obs["area_servidores"] += ocupados * observado
        obs["area_orbita"] += en_orbita * observado
        if ocupados == N:
            obs["tiempo_ocupacion_completa"] += observado

        if siguiente >= T or evento is None:
            reloj = T
            break
        reloj = siguiente

        if evento == "llegada":
            generados += 1
            destino = procesar_llegada(servidores, orbita, N, reloj, generados)
            if destino == "servicio":
                cursados += 1
            else:
                enviados_orbita += 1
            if reloj >= calentamiento:
                obs["generados"] += 1
                if destino == "servicio":
                    obs["cursados"] += 1
                else:
                    obs["enviados_orbita"] += 1

        elif evento == "servicio":
            usuario = procesar_servicio(rng, servidores, reloj)
            servicios_terminados += 1
            tiempos_sistema.append(usuario["tiempo_sistema"])
            tiempos_orbita_todos.append(usuario["tiempo_orbita"])
            duraciones_servicio.append(usuario["tiempo_servicio"])
            if usuario["entrada_orbita"] is not None:
                tiempos_orbita.append(usuario["tiempo_orbita"])
            if reloj >= calentamiento:
                obs["servicios_terminados"] += 1
                obs["tiempos_sistema"].append(usuario["tiempo_sistema"])
                if usuario["entrada_orbita"] is not None:
                    obs["tiempos_orbita"].append(usuario["tiempo_orbita"])

        elif evento == "reintento":
            estado, _ = procesar_reintento(rng, servidores, orbita, N, reloj)
            if estado == "exitoso":
                reintentos_exitosos += 1
                cursados += 1
                if reloj >= calentamiento:
                    obs["cursados"] += 1
            elif estado == "fallido":
                reintentos_fallidos += 1

        else:
            usuario = procesar_renuncia(rng, orbita, reloj)
            renunciados += 1
            tiempos_sistema.append(usuario["tiempo_sistema"])
            tiempos_orbita.append(usuario["tiempo_orbita"])
            tiempos_orbita_todos.append(usuario["tiempo_orbita"])
            if reloj >= calentamiento:
                obs["renunciados"] += 1
                obs["tiempos_sistema"].append(usuario["tiempo_sistema"])
                obs["tiempos_orbita"].append(usuario["tiempo_orbita"])

        ocupados_actuales, orbita_actual = len(servidores), len(orbita)
        comprobaciones["Capacidad"] &= 0 <= ocupados_actuales <= N
        comprobaciones["Órbita no negativa"] &= orbita_actual >= 0
        comprobaciones["Balances durante la corrida"] &= (
            generados == servicios_terminados + renunciados + ocupados_actuales + orbita_actual
            and enviados_orbita == reintentos_exitosos + renunciados + orbita_actual
            and cursados == servicios_terminados + ocupados_actuales
        )

        if registrar_historial:
            historial_tiempo.append(reloj)
            historial_servidores.append(len(servidores))
            historial_orbita.append(len(orbita))

    if registrar_historial and historial_tiempo[-1] != T:
        historial_tiempo.append(T)
        historial_servidores.append(len(servidores))
        historial_orbita.append(len(orbita))

    duracion_observada = T - calentamiento
    obs.update({
        "usuarios_orbita": len(orbita),
        "trafico_ofrecido": obs["generados"] / (duracion_observada * mu),
        "trafico_cursado": obs["area_servidores"] / duracion_observada,
        "media_orbita": obs["area_orbita"] / duracion_observada,
        "prob_ocupacion": obs["tiempo_ocupacion_completa"] / duracion_observada,
        "fraccion_renuncia": (
            obs["renunciados"] / obs["generados"] if obs["generados"] else 0.0
        ),
        "tiempo_medio_sistema": _media(obs["tiempos_sistema"]),
        "tiempo_medio_orbita": _media(obs["tiempos_orbita"]),
        "duracion_total_atenciones": obs["area_servidores"],
    })

    return {
        "reloj": reloj,
        "generados": generados,
        "cursados": cursados,
        "enviados_orbita": enviados_orbita,
        "renunciados": renunciados,
        "servicios_terminados": servicios_terminados,
        "reintentos_exitosos": reintentos_exitosos,
        "reintentos_fallidos": reintentos_fallidos,
        "servidores_ocupados": len(servidores),
        "usuarios_orbita": len(orbita),
        "tiempo_ocupacion_completa": tiempo_ocupacion_completa,
        "area_servidores": area_servidores,
        "area_orbita": area_orbita,
        "duracion_total_atenciones": area_servidores,
        "duracion_servicios_terminados": sum(duraciones_servicio),
        "tiempos_sistema": tiempos_sistema,
        "tiempos_orbita": tiempos_orbita,
        "tiempos_orbita_todos": tiempos_orbita_todos,
        "historial_tiempo": historial_tiempo,
        "historial_servidores": historial_servidores,
        "historial_orbita": historial_orbita,
        "comprobaciones_eventos": comprobaciones,
        "observacion": obs,
    }


def validar_simulacion(resultado, N, T, theta, tolerancia=1e-9):
    tiempo = resultado["historial_tiempo"]
    ocupados = resultado["historial_servidores"]
    orbita = resultado["historial_orbita"]
    comprobaciones = resultado.get("comprobaciones_eventos", {})
    return {
        "Balance de usuarios": resultado["generados"] == (
            resultado["servicios_terminados"] + resultado["renunciados"]
            + resultado["servidores_ocupados"] + resultado["usuarios_orbita"]
        ),
        "Balance de órbita": resultado["enviados_orbita"] == (
            resultado["reintentos_exitosos"] + resultado["renunciados"]
            + resultado["usuarios_orbita"]
        ),
        "Balance de servicios": resultado["cursados"] == (
            resultado["servicios_terminados"] + resultado["servidores_ocupados"]
        ),
        "Capacidad": comprobaciones.get("Capacidad", True) and all(0 <= i <= N for i in ocupados),
        "Órbita no negativa": comprobaciones.get("Órbita no negativa", True) and all(n >= 0 for n in orbita),
        "Reloj": abs(resultado["reloj"] - T) <= tolerancia,
        "Historial cronológico": comprobaciones.get("Historial cronológico", True) and all(b >= a for a, b in zip(tiempo, tiempo[1:])),
        "Balances durante la corrida": comprobaciones.get("Balances durante la corrida", True),
        "Sin renuncias si theta=0": theta > 0 or resultado["renunciados"] == 0,
    }


def calcular_indicadores_simulados(resultado, N, lambda_llegada, mu):
    T = resultado["reloj"]
    return {
        "trafico_ofrecido_teorico": lambda_llegada / mu,
        "trafico_ofrecido": resultado["generados"] / (T * mu),
        "trafico_cursado": resultado["area_servidores"] / T,
        "media_orbita": resultado["area_orbita"] / T,
        "prob_ocupacion": resultado["tiempo_ocupacion_completa"] / T,
        "utilizacion": resultado["area_servidores"] / (N * T),
        "fraccion_renuncia": resultado["renunciados"] / resultado["generados"] if resultado["generados"] else 0.0,
        "fraccion_orbita": resultado["enviados_orbita"] / resultado["generados"] if resultado["generados"] else 0.0,
        "tiempo_medio_sistema": _media(resultado["tiempos_sistema"]),
        "tiempo_medio_orbita": _media(resultado["tiempos_orbita"]),
        "tiempo_medio_orbita_todos": _media(resultado["tiempos_orbita_todos"]),
        "tiempo_medio_servicio": (
            resultado["duracion_servicios_terminados"] / resultado["servicios_terminados"]
            if resultado["servicios_terminados"] else 0.0
        ),
    }


def graficar_simulacion(resultado, N, titulo):
    fig, ejes = plt.subplots(2, 1, figsize=(9, 5.5), sharex=True)
    tiempo = resultado["historial_tiempo"]
    ejes[0].step(tiempo, resultado["historial_servidores"], where="post",
                 label="Servidores ocupados")
    ejes[0].axhline(N, color="tab:red", ls="--", label="Capacidad")
    ejes[0].set(ylabel="Ocupados", ylim=(-0.2, N + .5), title=titulo)
    ejes[0].grid(alpha=.35)
    ejes[0].legend()
    ejes[1].step(tiempo, resultado["historial_orbita"], where="post",
                 color="tab:orange", label="Usuarios en órbita")
    ejes[1].set(xlabel="Tiempo (min)", ylabel="Órbita")
    ejes[1].yaxis.set_major_locator(MaxNLocator(integer=True))
    ejes[1].grid(alpha=.35)
    ejes[1].legend()
    fig.tight_layout()
    return fig
