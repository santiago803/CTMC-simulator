"""Simulador de eventos discretos para el sistema sin cola con órbita."""
from __future__ import annotations

# random genera los sorteos de cada corrida y fmean promedia los tiempos medidos.
import random
from statistics import fmean

# Matplotlib dibuja la trayectoria. MaxNLocator marca cantidades enteras de usuarios.
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from Funciones import Parametros_ini


# Carga los parámetros comunes del proyecto.
parametros = Parametros_ini()


# Para una tasa r positiva, la espera tiene media 1/r minutos. La falta de memoria permite volver a sortear tras cada evento.
def generar_tiempo(rng, tasa):
    # Sortea una espera exponencial. Una tasa cero deja ese reloj inactivo.
    return rng.expovariate(tasa) if tasa > 0 else float("inf")


# Método directo de Gillespie: entre relojes exponenciales independientes, el primero en sonar tiene tasa igual a la suma.
def seleccionar_evento(rng, i, n, lambda_llegada, mu, nu, theta):
    """Selecciona el próximo evento de las tasas agregadas de la CTMC."""
    # Multiplica cada tasa individual por el número de usuarios que pueden producir ese evento.
    tasas = {
        # Una llegada externa tiene tasa λ aun cuando los servidores estén ocupados.
        "llegada": lambda_llegada,
        # i servicios en paralelo producen una tasa total de terminaciones i·μ.
        "servicio": i * mu,
        # Los n usuarios reintentan individualmente a tasa ν, incluso si el intento va a fallar.
        "reintento": n * nu,
        # Cada usuario en órbita puede abandonar a tasa θ. Con θ=0 se desactiva ese evento.
        "renuncia": n * theta,
    }
    # total cuenta todos los tipos de evento posibles por minuto, incluidos reintentos fallidos.
    total = sum(tasas.values())
    if total <= 0:
        return None, float("inf")
    # Elige el evento con probabilidad proporcional a su tasa. La tasa total fija el tiempo hasta el evento.
    # u es un punto al azar entre cero y la tasa total. Cada evento ocupa un tramo proporcional a su tasa.
    u = rng.random() * total
    # acumulada marca el extremo del tramo que se está examinando.
    acumulada = 0.0
    for evento, tasa in tasas.items():
        acumulada += tasa
        if u <= acumulada:
            return evento, generar_tiempo(rng, total)
    return "renuncia", generar_tiempo(rng, total)


# Una conexión conserva la misma ficha al pasar de la órbita al servicio (sistema de reintentos, apuntes, p. 8).
def procesar_llegada(servidores, orbita, N, reloj, id_usuario):
    # La ficha conserva los tiempos del usuario desde la llegada hasta su salida.
    usuario = {
        # Identificador único de esta llegada externa. Un reintento conserva el mismo identificador.
        "id": id_usuario,
        # Instante de llegada al sistema en minutos, origen para calcular la estancia total.
        "llegada": reloj,
        # Se rellena cuando la conexión encuentra todos los servidores ocupados.
        "entrada_orbita": None,
        # Se rellena al entrar efectivamente a un servidor, de inmediato o después de un reintento.
        "inicio_servicio": None,
        # Parte de cero para que también estén representados quienes reciben servicio inmediato.
        "tiempo_orbita": 0.0,
    }
    # Si hay capacidad, inicia el servicio ahora. En caso contrario, registra cuándo entró en órbita.
    if len(servidores) < N:
        usuario["inicio_servicio"] = reloj
        servidores.append(usuario)
        return "servicio"
    # Marca el comienzo de la espera antes de guardar la ficha entre los usuarios en órbita.
    usuario["entrada_orbita"] = reloj
    orbita.append(usuario)
    return "orbita"


# Una terminación retira una ficha de servidores y deja una plaza disponible para eventos futuros.
def procesar_servicio(rng, servidores, reloj):
    if not servidores:
        return None
    # Como todos tienen la misma tasa de servicio, cualquiera de los ocupados puede terminar primero.
    usuario = servidores.pop(rng.randrange(len(servidores)))
    usuario["salida"] = reloj
    # La estancia incluye la espera previa, mientras que la duración de atención empieza en inicio_servicio.
    usuario["tiempo_sistema"] = reloj - usuario["llegada"]
    usuario["tiempo_servicio"] = reloj - usuario["inicio_servicio"]
    return usuario


# El intento pertenece a una conexión ya existente. Con una plaza libre cambia de lista y conserva su historial.
def procesar_reintento(rng, servidores, orbita, N, reloj):
    if not orbita:
        return "sin_usuarios", None
    # Si todo sigue ocupado, el usuario permanece en órbita para otro intento.
    if len(servidores) == N:
        return "fallido", None
    # El usuario que logra entrar deja la órbita y acumula la espera hasta este instante.
    usuario = orbita.pop(rng.randrange(len(orbita)))
    usuario["inicio_servicio"] = reloj
    # Mide la espera desde la entrada original a órbita, incluidos los intentos fallidos.
    usuario["tiempo_orbita"] = reloj - usuario["entrada_orbita"]
    servidores.append(usuario)
    return "exitoso", usuario


# Una renuncia termina la estancia de alguien que todavía esperaba obtener servicio.
def procesar_renuncia(rng, orbita, reloj):
    if not orbita:
        return None
    # Retira a quien abandona y registra cuánto esperó antes de salir del sistema.
    usuario = orbita.pop(rng.randrange(len(orbita)))
    # Guarda el instante de abandono. Para quien nunca inició servicio, toda su estancia transcurrió en órbita.
    usuario["salida"] = reloj
    usuario["tiempo_sistema"] = reloj - usuario["llegada"]
    usuario["tiempo_orbita"] = reloj - usuario["entrada_orbita"]
    return usuario


def _media(valores):
    # Usa cero cuando todavía no hay duraciones registradas para promediar.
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

    # Cada corrida empieza vacía y usa su propia semilla para poder reproducir los eventos.
    rng, reloj = random.Random(semilla), 0.0
    # servidores contiene las fichas en atención. orbita contiene las que esperan para reintentar.
    servidores, orbita = [], []
    # generados cuenta llegadas, cursados cuenta inicios y enviados_orbita cuenta bloqueos iniciales.
    # renunciados y servicios_terminados distinguen las dos formas de salir del sistema.
    generados = cursados = enviados_orbita = renunciados = servicios_terminados = 0
    # Los intentos se cuentan por separado porque un usuario puede fallar varias veces.
    reintentos_exitosos = reintentos_fallidos = 0
    # Las dos áreas se miden en usuario·minutos. El tiempo con ocupación completa se mide en minutos.
    area_servidores = area_orbita = tiempo_ocupacion_completa = 0.0
    # tiempos_sistema registra estancias hasta la salida y duraciones_servicio recoge atenciones terminadas.
    # tiempos_orbita incluye a quienes pasaron por la órbita y salieron. tiempos_orbita_todos incluye las esperas cero.
    tiempos_sistema, tiempos_orbita, tiempos_orbita_todos, duraciones_servicio = [], [], [], []

    # Las tres listas describen el mismo instante inicial para poder dibujar las dos trayectorias.
    historial_tiempo, historial_servidores, historial_orbita = [0.0], [0], [0]
    # Estos acumuladores miden solo la ventana posterior al calentamiento.
    obs = {
        "generados": 0, "cursados": 0, "enviados_orbita": 0, "renunciados": 0,
        "servicios_terminados": 0, "area_servidores": 0.0, "area_orbita": 0.0,
        "tiempo_ocupacion_completa": 0.0, "tiempos_sistema": [],
        "tiempos_orbita": [],
    }
    # Estas comprobaciones se actualizan en cada evento, sin almacenar
    # toda la trayectoria durante las simulaciones largas.
    # Cada bandera empieza verdadera y permanece falsa desde el primer incumplimiento.
    comprobaciones = {
        "Capacidad": True,
        "Órbita no negativa": True,
        "Historial cronológico": True,
        "Balances durante la corrida": True,
    }

    while reloj < T:
        # Cuenta las fichas en ambas listas justo antes de sortear el evento siguiente.
        ocupados, en_orbita = len(servidores), len(orbita)
        # evento indica qué ocurre y espera indica cuántos minutos transcurren hasta entonces.
        evento, espera = seleccionar_evento(
            rng, ocupados, en_orbita, lambda_llegada, mu, nu, theta
        )
        # Limita el último intervalo al tiempo final T, aunque el siguiente evento ocurra después.
        siguiente = min(T, reloj + espera)
        comprobaciones["Historial cronológico"] &= siguiente >= reloj
        # intervalo es el tiempo durante el cual se mantuvieron las poblaciones anteriores.
        intervalo = siguiente - reloj
        # Entre eventos la población es constante. Multiplicarla por los minutos da el área de ese tramo.
        area_servidores += ocupados * intervalo
        area_orbita += en_orbita * intervalo
        if ocupados == N:
            tiempo_ocupacion_completa += intervalo

        # Si el tramo cruza el fin del calentamiento, cuenta solo los minutos posteriores.
        observado = max(0.0, siguiente - max(reloj, calentamiento))
        obs["area_servidores"] += ocupados * observado
        obs["area_orbita"] += en_orbita * observado
        if ocupados == N:
            # Solo los tramos posteriores al calentamiento y con N ocupados aportan minutos a esta métrica.
            obs["tiempo_ocupacion_completa"] += observado

        if siguiente >= T or evento is None:
            reloj = T
            break
        # Avanza al instante del evento antes de cambiar el estado de sus usuarios.
        reloj = siguiente

        # Clasifica cada llegada externa según consiga servicio inmediato o entre en órbita.
        if evento == "llegada":
            generados += 1
            # destino distingue una atención inmediata de una entrada en órbita. generados sirve de identificador.
            destino = procesar_llegada(servidores, orbita, N, reloj, generados)
            if destino == "servicio":
                cursados += 1
            else:
                enviados_orbita += 1
            if reloj >= calentamiento:
                # Cuenta la llegada en la ventana estadística si ocurrió después del calentamiento.
                obs["generados"] += 1
                if destino == "servicio":
                    obs["cursados"] += 1
                else:
                    obs["enviados_orbita"] += 1

        elif evento == "servicio":
            # usuario es ahora la ficha de la conexión que terminó, con su hora de salida y sus duraciones.
            usuario = procesar_servicio(rng, servidores, reloj)
            servicios_terminados += 1
            # Al terminar un servicio, registra la estancia total y la duración de la atención.
            tiempos_sistema.append(usuario["tiempo_sistema"])
            tiempos_orbita_todos.append(usuario["tiempo_orbita"])
            duraciones_servicio.append(usuario["tiempo_servicio"])
            # Para la espera media en órbita, incluye solo a quienes pasaron por ella.
            if usuario["entrada_orbita"] is not None:
                tiempos_orbita.append(usuario["tiempo_orbita"])
            if reloj >= calentamiento:
                # La terminación se asigna a la ventana por su hora de salida, aunque el usuario haya llegado antes.
                obs["servicios_terminados"] += 1
                obs["tiempos_sistema"].append(usuario["tiempo_sistema"])
                if usuario["entrada_orbita"] is not None:
                    obs["tiempos_orbita"].append(usuario["tiempo_orbita"])

        elif evento == "reintento":
            # Un reintento exitoso inicia servicio para un usuario que ya figuraba entre las llegadas.
            # estado indica el resultado del intento. El guion bajo descarta la ficha porque aquí solo se cuentan eventos.
            estado, _ = procesar_reintento(rng, servidores, orbita, N, reloj)
            if estado == "exitoso":
                reintentos_exitosos += 1
                cursados += 1
                if reloj >= calentamiento:
                    obs["cursados"] += 1
            elif estado == "fallido":
                # El intento fallido suma un evento, pero deja las poblaciones tal como estaban.
                reintentos_fallidos += 1

        else:
            # La renuncia cuenta como salida del sistema y aporta una espera observada.
            # usuario contiene la ficha que abandonó. Su espera sí cuenta para el promedio de quienes pasaron por órbita.
            usuario = procesar_renuncia(rng, orbita, reloj)
            renunciados += 1
            tiempos_sistema.append(usuario["tiempo_sistema"])
            tiempos_orbita.append(usuario["tiempo_orbita"])
            tiempos_orbita_todos.append(usuario["tiempo_orbita"])
            if reloj >= calentamiento:
                obs["renunciados"] += 1
                obs["tiempos_sistema"].append(usuario["tiempo_sistema"])
                obs["tiempos_orbita"].append(usuario["tiempo_orbita"])

        # Comprueba después de cada evento que los usuarios estén contabilizados y se respete la capacidad.
        # Los tamaños posteriores al evento permiten cotejar las listas con los contadores acumulados.
        ocupados_actuales, orbita_actual = len(servidores), len(orbita)
        comprobaciones["Capacidad"] &= 0 <= ocupados_actuales <= N
        comprobaciones["Órbita no negativa"] &= orbita_actual >= 0
        comprobaciones["Balances durante la corrida"] &= (
            generados == servicios_terminados + renunciados + ocupados_actuales + orbita_actual
            and enviados_orbita == reintentos_exitosos + renunciados + orbita_actual
            and cursados == servicios_terminados + ocupados_actuales
        )

        # Guarda una muestra por evento cuando se necesita dibujar la trayectoria.
        if registrar_historial:
            historial_tiempo.append(reloj)
            historial_servidores.append(len(servidores))
            historial_orbita.append(len(orbita))

    # Extiende el último estado hasta T para que la gráfica cubra toda la corrida.
    if registrar_historial and historial_tiempo[-1] != T:
        historial_tiempo.append(T)
        historial_servidores.append(len(servidores))
        historial_orbita.append(len(orbita))

    # Divide las áreas por los minutos observados para obtener promedios temporales.
    duracion_observada = T - calentamiento
    obs.update({
        # El tamaño al finalizar es una fotografía del último instante. El promedio temporal usa el área acumulada.
        "usuarios_orbita": len(orbita),
        # Estima la carga ofrecida con llegadas por minuto multiplicadas por la duración media de servicio 1/μ.
        "trafico_ofrecido": obs["generados"] / (duracion_observada * mu),
        "trafico_cursado": obs["area_servidores"] / duracion_observada,
        "media_orbita": obs["area_orbita"] / duracion_observada,
        "prob_ocupacion": obs["tiempo_ocupacion_completa"] / duracion_observada,
        # Divide renuncias observadas por llegadas observadas en la misma ventana.
        "fraccion_renuncia": (
            obs["renunciados"] / obs["generados"] if obs["generados"] else 0.0
        ),
        "tiempo_medio_sistema": _media(obs["tiempos_sistema"]),
        "tiempo_medio_orbita": _media(obs["tiempos_orbita"]),
        # Suma minutos de ocupación de todos los servidores, incluso si la atención cruza un extremo de la ventana.
        "duracion_total_atenciones": obs["area_servidores"],
    })

    # Devuelve los totales de la corrida y, en observacion, las métricas posteriores al calentamiento.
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
        # Esta suma solo incluye servicios terminados. El área anterior también puede incluir servicios en curso.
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
    # tiempo recoge los instantes registrados. ocupados y orbita son las dos poblaciones en esos instantes.
    tiempo = resultado["historial_tiempo"]
    ocupados = resultado["historial_servidores"]
    orbita = resultado["historial_orbita"]
    # Recupera las banderas verificadas evento por evento durante la simulación.
    comprobaciones = resultado.get("comprobaciones_eventos", {})
    # Verifica que cada llegada corresponda a una salida o a un usuario que aún sigue en el sistema.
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


# Cada indicador usa como denominador la población o el tiempo al que se refiere.
def calcular_indicadores_simulados(resultado, N, lambda_llegada, mu):
    # Estos indicadores usan la corrida completa, incluido el calentamiento.
    T = resultado["reloj"]
    return {
        "trafico_ofrecido_teorico": lambda_llegada / mu,
        "trafico_ofrecido": resultado["generados"] / (T * mu),
        "trafico_cursado": resultado["area_servidores"] / T,
        "media_orbita": resultado["area_orbita"] / T,
        "prob_ocupacion": resultado["tiempo_ocupacion_completa"] / T,
        # La utilización es la fracción de los N·T minutos disponibles que los servidores estuvieron ocupados.
        "utilizacion": resultado["area_servidores"] / (N * T),
        "fraccion_renuncia": resultado["renunciados"] / resultado["generados"] if resultado["generados"] else 0.0,
        "fraccion_orbita": resultado["enviados_orbita"] / resultado["generados"] if resultado["generados"] else 0.0,
        "tiempo_medio_sistema": _media(resultado["tiempos_sistema"]),
        "tiempo_medio_orbita": _media(resultado["tiempos_orbita"]),
        # Aquí se incluyen ceros de usuarios que salieron tras obtener servicio inmediato.
        "tiempo_medio_orbita_todos": _media(resultado["tiempos_orbita_todos"]),
        "tiempo_medio_servicio": (
            resultado["duracion_servicios_terminados"] / resultado["servicios_terminados"]
            if resultado["servicios_terminados"] else 0.0
        ),
    }


def graficar_simulacion(resultado, N, titulo):
    # fig agrupa dos paneles. Ambos usan el mismo reloj para comparar la ocupación con la órbita.
    fig, ejes = plt.subplots(2, 1, figsize=(9, 5.5), sharex=True)
    # Cada instante del historial se empareja con las poblaciones registradas en esa misma posición.
    tiempo = resultado["historial_tiempo"]
    # Los escalones mantienen la ocupación hasta el siguiente evento. La línea horizontal marca el tope N.
    ejes[0].step(tiempo, resultado["historial_servidores"], where="post",
                 label="Servidores ocupados")
    ejes[0].axhline(N, color="tab:red", ls="--", label="Capacidad")
    ejes[0].set(ylabel="Ocupados", ylim=(-0.2, N + .5), title=titulo)
    ejes[0].grid(alpha=.35)
    ejes[0].legend()
    # El panel inferior muestra cuántos usuarios esperan para reintentar en esos mismos instantes.
    ejes[1].step(tiempo, resultado["historial_orbita"], where="post",
                 color="tab:orange", label="Usuarios en órbita")
    ejes[1].set(xlabel="Tiempo (min)", ylabel="Órbita")
    ejes[1].yaxis.set_major_locator(MaxNLocator(integer=True))
    ejes[1].grid(alpha=.35)
    ejes[1].legend()
    fig.tight_layout()
    return fig
