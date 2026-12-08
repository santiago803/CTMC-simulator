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

# 1. FUNCION PRINCIPAL DEL SIMULADOR
def simular_orbita(N, lambda_llegada, mu, nu, theta,
                   T, semilla):

    # Validacion de parametros.
    if N <= 0 or T <= 0 or mu <= 0:
        raise ValueError("Parametros invalidos")

    if lambda_llegada < 0 or nu < 0 or theta < 0:
        raise ValueError("Las tasas no pueden ser negativas")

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
    duracion_total_atenciones = 0.0

    # Tiempos individuales de los usuarios.
    tiempos_sistema = []
    tiempos_orbita = []
    tiempos_orbita_todos = []

    # Historial para las graficas.
    historial_tiempo = [0.0]
    historial_servidores = [0]
    historial_orbita = [0]

    # CICLO PRINCIPAL DE SIMULACION
    while reloj < T:

        # Estado actual del sistema.
        i = len(servidores)
        n = len(orbita)

        # Seleccionamos el siguiente evento.
        evento, tiempo_evento = seleccionar_evento(
            rng, i, n, lambda_llegada,
            mu, nu, theta
        )

        # Instante en que ocurriria el siguiente evento.
        siguiente_reloj = reloj + tiempo_evento

        # Evitamos superar el tiempo de simulacion.
        intervalo = min(siguiente_reloj, T) - reloj

        # Acumulamos las areas del estado actual.
        area_servidores += i * intervalo
        area_orbita += n * intervalo

        # Acumulamos el tiempo de ocupacion completa.
        if i == N:
            tiempo_ocupacion_completa += intervalo

        # Si el siguiente evento queda fuera del
        # periodo de simulacion, terminamos.
        if siguiente_reloj >= T:

            reloj = T
            break

        # Avanzamos el reloj.
        reloj = siguiente_reloj

        # 1. LLEGADA DE UN USUARIO
        if evento == "llegada":

            generados += 1

            destino = procesar_llegada(
                servidores,
                orbita,
                N,
                reloj,
                generados
            )

            if destino == "servicio":
                cursados += 1

            else:
                enviados_orbita += 1

        # 2. FINALIZACION DE UN SERVICIO
        elif evento == "servicio":

            usuario = procesar_servicio(
                rng, servidores, reloj
            )

            servicios_terminados += 1

            tiempos_sistema.append(
                usuario["tiempo_sistema"]
            )

            duracion_total_atenciones += (
                usuario["tiempo_servicio"]
            )

            tiempos_orbita_todos.append(
                usuario.get("tiempo_orbita", 0.0)
            )

        # 3. REINTENTO DESDE LA ORBITA
        elif evento == "reintento":

            estado, usuario = procesar_reintento(
                rng,
                servidores,
                orbita,
                N,
                reloj
            )

            if estado == "exitoso":

                reintentos_exitosos += 1
                cursados += 1

                tiempos_orbita.append(
                    usuario["tiempo_orbita"]
                )

            elif estado == "fallido":

                reintentos_fallidos += 1

        # 4. RENUNCIA DE UN USUARIO
        elif evento == "renuncia":

            usuario = procesar_renuncia(
                rng, orbita, reloj
            )

            renunciados += 1

            tiempos_sistema.append(
                usuario["tiempo_sistema"]
            )

            tiempos_orbita.append(
                usuario["tiempo_orbita"]
            )

            tiempos_orbita_todos.append(
                usuario["tiempo_orbita"]
            )

        # Actualizamos el historial del sistema.
        historial_tiempo.append(reloj)

        historial_servidores.append(
            len(servidores)
        )

        historial_orbita.append(
            len(orbita)
        )

    # Registramos el estado al finalizar la simulacion.
    historial_tiempo.append(T)
    historial_servidores.append(len(servidores))
    historial_orbita.append(len(orbita))

    # RESULTADOS DEL SIMULADOR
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
        "duracion_total_atenciones": duracion_total_atenciones,

        "tiempos_sistema": tiempos_sistema,
        "tiempos_orbita": tiempos_orbita,
        "tiempos_orbita_todos": tiempos_orbita_todos,

        "historial_tiempo": historial_tiempo,
        "historial_servidores": historial_servidores,
        "historial_orbita": historial_orbita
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



# 6. PROCESAMIENTO DE REINTENTOS
def procesar_reintento(rng, servidores, orbita, N, reloj):

    # Verificamos que existan usuarios en la orbita.
    if len(orbita) == 0:
        return "sin_usuarios", None

    # Si todos los servidores estan ocupados,
    # el usuario permanece en la orbita.
    if len(servidores) >= N:
        return "fallido", None

    # Seleccionamos aleatoriamente un usuario.
    posicion = rng.randrange(len(orbita))

    usuario = orbita.pop(posicion)

    # Registramos el inicio del servicio.
    usuario["inicio_servicio"] = reloj

    # Calculamos el tiempo de permanencia en la orbita.
    usuario["tiempo_orbita"] = (
        reloj - usuario["entrada_orbita"]
    )

    # El usuario ocupa un servidor.
    servidores.append(usuario)

    return "exitoso", usuario



# 7. PROCESAMIENTO DE RENUNCIAS
def procesar_renuncia(rng, orbita, reloj):

    # Verificamos que existan usuarios en la orbita.
    if len(orbita) == 0:
        return None

    # Seleccionamos aleatoriamente un usuario.
    posicion = rng.randrange(len(orbita))

    usuario = orbita.pop(posicion)

    # Registramos el instante de salida.
    usuario["salida"] = reloj

    # Calculamos el tiempo total en el sistema.
    usuario["tiempo_sistema"] = (
        reloj - usuario["llegada"]
    )

    # Calculamos el tiempo de permanencia en la orbita.
    usuario["tiempo_orbita"] = (
        reloj - usuario["entrada_orbita"]
    )

    return usuario



# 8. VALIDACION DE RESULTADOS DEL SIMULADOR
def validar_simulacion(resultado, N, T, theta):

    # Conservacion general de usuarios.
    balance_usuarios = (
        resultado["generados"]
        ==
        resultado["servicios_terminados"]
        + resultado["renunciados"]
        + resultado["servidores_ocupados"]
        + resultado["usuarios_orbita"]
    )

    # Conservacion de usuarios enviados a la orbita.
    balance_orbita = (
        resultado["enviados_orbita"]
        ==
        resultado["reintentos_exitosos"]
        + resultado["renunciados"]
        + resultado["usuarios_orbita"]
    )

    # Conservacion de usuarios cursados.
    balance_servicios = (
        resultado["cursados"]
        ==
        resultado["servicios_terminados"]
        + resultado["servidores_ocupados"]
    )

    # Verificamos la capacidad de los servidores.
    capacidad_correcta = all(
        0 <= i <= N
        for i in resultado["historial_servidores"]
    )

    # Verificamos que la orbita no sea negativa.
    orbita_correcta = all(
        n >= 0
        for n in resultado["historial_orbita"]
    )

    # Verificamos el reloj.
    reloj_correcto = resultado["reloj"] == T

    # Verificamos las renuncias.
    renuncias_correctas = (
        theta > 0 or resultado["renunciados"] == 0
    )

    return {
        "Balance de usuarios": balance_usuarios,
        "Balance de orbita": balance_orbita,
        "Balance de servicios": balance_servicios,
        "Capacidad de servidores": capacidad_correcta,
        "Cantidad de usuarios en orbita": orbita_correcta,
        "Reloj de simulacion": reloj_correcto,
        "Condicion de renuncias": renuncias_correctas
    }



# 9. CALCULO DE INDICADORES DE TELETRAFICO

def calcular_indicadores_simulados(resultado, N, lambda_llegada, mu):

    T = resultado["reloj"]

    generados = resultado["generados"]

    # Trafico ofrecido teorico.
    trafico_ofrecido_teorico = lambda_llegada / mu

    # Trafico ofrecido estimado.
    trafico_ofrecido = generados / (T * mu)

    # Trafico cursado medido.
    trafico_cursado = resultado["area_servidores"] / T

    # Numero medio de usuarios en la orbita.
    media_orbita = resultado["area_orbita"] / T

    # Probabilidad de ocupacion completa.
    prob_ocupacion = (
        resultado["tiempo_ocupacion_completa"] / T
    )

    # Utilizacion media de los servidores.
    utilizacion = trafico_cursado / N

    # Fraccion de usuarios que renuncian.
    fraccion_renuncia = (
        resultado["renunciados"] / generados
        if generados > 0 else None
    )

    # Fraccion de usuarios enviados a la orbita.
    fraccion_orbita = (
        resultado["enviados_orbita"] / generados
        if generados > 0 else None
    )

    # Tiempo medio en el sistema de usuarios que salieron.
    tiempo_medio_sistema = (
        np.mean(resultado["tiempos_sistema"])
        if resultado["tiempos_sistema"] else None
    )

    # Tiempo medio de quienes finalizaron su paso por la orbita.
    tiempo_medio_orbita = (
        np.mean(resultado["tiempos_orbita"])
        if resultado["tiempos_orbita"] else None
    )

    # Tiempo medio en orbita de todos los usuarios que salieron.
    # Incluye tiempos iguales a cero para servicios directos.
    tiempo_medio_orbita_todos = (
        np.mean(resultado["tiempos_orbita_todos"])
        if resultado["tiempos_orbita_todos"] else None
    )

    # Tiempo medio de los servicios terminados.
    tiempo_medio_servicio = (
        resultado["duracion_total_atenciones"]
        / resultado["servicios_terminados"]
        if resultado["servicios_terminados"] > 0 else None
    )

    return {
        "trafico_ofrecido_teorico": trafico_ofrecido_teorico,
        "trafico_ofrecido": trafico_ofrecido,
        "trafico_cursado": trafico_cursado,
        "media_orbita": media_orbita,
        "prob_ocupacion": prob_ocupacion,
        "utilizacion": utilizacion,
        "fraccion_renuncia": fraccion_renuncia,
        "fraccion_orbita": fraccion_orbita,
        "tiempo_medio_sistema": tiempo_medio_sistema,
        "tiempo_medio_orbita": tiempo_medio_orbita,
        "tiempo_medio_orbita_todos": tiempo_medio_orbita_todos,
        "tiempo_medio_servicio": tiempo_medio_servicio
    }



# 10. GRAFICAS DE EVOLUCION TEMPORAL

def graficar_simulacion(resultado, N, titulo):

    tiempo = resultado["historial_tiempo"]
    servidores = resultado["historial_servidores"]
    orbita = resultado["historial_orbita"]

    fig, ejes = plt.subplots(
        2, 1, figsize=(12, 7), sharex=True
    )

    # Evolucion de los servidores ocupados.
    ejes[0].step(
        tiempo,
        servidores,
        where="post",
        color="blue",
        label="Servidores ocupados"
    )

    # Capacidad maxima del sistema.
    ejes[0].axhline(
        N,
        color="red",
        linestyle="--",
        label="Capacidad maxima"
    )

    ejes[0].set_ylabel("Servidores ocupados")
    ejes[0].set_ylim(-0.2, N + 0.5)
    ejes[0].set_yticks(range(N + 1))
    ejes[0].grid(True)
    ejes[0].legend()

    # Evolucion de los usuarios en la orbita.
    ejes[1].step(
        tiempo,
        orbita,
        where="post",
        color="orange",
        label="Usuarios en orbita"
    )

    ejes[1].set_xlabel("Tiempo (minutos)")
    ejes[1].set_ylabel("Usuarios en orbita")
    ejes[1].set_xlim(0, resultado["reloj"])
    ejes[1].grid(True)
    ejes[1].legend()

    fig.suptitle(titulo)

    plt.tight_layout()



# 11. PRESENTACION DE INDICADORES SIMULADOS

def mostrar_indicadores(indicadores_sin, indicadores_con):

    indicadores = [
        ("Trafico ofrecido teorico (E)",
         "trafico_ofrecido_teorico", False),

        ("Trafico ofrecido estimado (E)",
         "trafico_ofrecido", False),

        ("Trafico cursado (E)",
         "trafico_cursado", False),

        ("Usuarios medios en orbita",
         "media_orbita", False),

        ("Probabilidad ocupacion completa",
         "prob_ocupacion", True),

        ("Utilizacion de servidores",
         "utilizacion", True),

        ("Fraccion de renuncias",
         "fraccion_renuncia", True),

        ("Fraccion enviada a orbita",
         "fraccion_orbita", True),

        ("Tiempo medio sistema (min)",
         "tiempo_medio_sistema", False),

        ("Tiempo medio en orbita (min)",
         "tiempo_medio_orbita", False),

        ("Tiempo orbita de todos (min)",
         "tiempo_medio_orbita_todos", False),

        ("Tiempo medio servicio (min)",
         "tiempo_medio_servicio", False)
    ]

    filas = []

    for nombre, clave, porcentaje in indicadores:

        valor_sin = indicadores_sin[clave]
        valor_con = indicadores_con[clave]

        valores = []

        for valor in [valor_sin, valor_con]:

            if valor is None:
                valores.append("No disponible")

            elif porcentaje:
                valores.append(f"{valor * 100:.6f}%")

            else:
                valores.append(f"{valor:.6f}")

        filas.append([
            nombre,
            valores[0],
            valores[1]
        ])

    imprimir_tabla(
        "INDICADORES SIMULADOS DE TELETRAFICO",
        ["Indicador", "Sin renuncia", "Con renuncia"],
        filas
    )



# 12. VALIDACION DE INDICADORES SIMULADOS

def validar_indicadores(resultado, indicadores, N, tolerancia):

    T = resultado["reloj"]

    # Convertimos los historiales en arreglos de NumPy.
    tiempo = np.array(resultado["historial_tiempo"])
    servidores = np.array(resultado["historial_servidores"])
    orbita = np.array(resultado["historial_orbita"])

    # Duracion entre eventos consecutivos.
    intervalos = np.diff(tiempo)

    # Reconstruimos las areas desde el historial.
    area_servidores = np.sum(
        servidores[:-1] * intervalos
    )

    area_orbita = np.sum(
        orbita[:-1] * intervalos
    )

    # Reconstruimos el tiempo de ocupacion completa.
    tiempo_completo = np.sum(
        intervalos[servidores[:-1] == N]
    )

    return {
        "Historial cronologico":
            bool(np.all(intervalos >= 0)),

        "Duracion total":
            abs(np.sum(intervalos) - T) < tolerancia,

        "Area de servidores":
            abs(area_servidores
                - resultado["area_servidores"]) < tolerancia,

        "Area de orbita":
            abs(area_orbita
                - resultado["area_orbita"]) < tolerancia,

        "Tiempo ocupacion completa":
            abs(tiempo_completo
                - resultado["tiempo_ocupacion_completa"])
            < tolerancia,

        "Trafico cursado valido":
            0 <= indicadores["trafico_cursado"] <= N + tolerancia,

        "Media orbita valida":
            indicadores["media_orbita"] >= 0,

        "Probabilidad ocupacion valida":
            0 <= indicadores["prob_ocupacion"] <= 1 + tolerancia,

        "Utilizacion valida":
            0 <= indicadores["utilizacion"] <= 1 + tolerancia,

        "Duracion de servicios valida":
            0 <= resultado["duracion_total_atenciones"]
            <= resultado["area_servidores"] + tolerancia
    }



# Prueba de funcionamiento.
if __name__ == "__main__":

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



    # PRUEBA DE REINTENTOS Y RENUNCIAS
    rng_orbita = random.Random(parametros["semilla"])

    filas_orbita = []

    # 1. Reintento exitoso.
    estado, usuario = procesar_reintento(
        rng_orbita,
        servidores_prueba,
        orbita_prueba,
        N_prueba,
        11.0
    )

    filas_orbita.append([
        11.0,
        "Reintento " + estado,
        len(servidores_prueba),
        len(orbita_prueba)
    ])

    # 2. Llegada para ocupar el servidor libre.
    destino = procesar_llegada(
        servidores_prueba,
        orbita_prueba,
        N_prueba,
        12.0,
        8
    )

    filas_orbita.append([
        12.0,
        "Llegada a " + destino,
        len(servidores_prueba),
        len(orbita_prueba)
    ])

    # 3. Reintento fallido.
    estado, usuario = procesar_reintento(
        rng_orbita,
        servidores_prueba,
        orbita_prueba,
        N_prueba,
        13.0
    )

    filas_orbita.append([
        13.0,
        "Reintento " + estado,
        len(servidores_prueba),
        len(orbita_prueba)
    ])

    # 4. Renuncia.
    usuario = procesar_renuncia(
        rng_orbita,
        orbita_prueba,
        14.0
    )

    filas_orbita.append([
        14.0,
        "Renuncia",
        len(servidores_prueba),
        len(orbita_prueba)
    ])

    imprimir_tabla(
        "PRUEBA DE REINTENTOS Y RENUNCIAS",
        ["Reloj", "Evento", "Ocupados", "Orbita"],
        filas_orbita
    )

    # PRUEBA DE SIMULACION COMPLETA
    resultado_sin = simular_orbita(
        parametros["N"],
        parametros["lambda_llegada"],
        parametros["mu"],
        parametros["nu"],
        parametros["theta_sin_renuncia"],
        parametros["T"],
        parametros["semilla"]
    )

    resultado_con = simular_orbita(
        parametros["N"],
        parametros["lambda_llegada"],
        parametros["mu"],
        parametros["nu"],
        parametros["theta_con_renuncia"],
        parametros["T"],
        parametros["semilla"]
    )

    indicadores_prueba = [
        ("Tiempo de simulacion", "reloj"),
        ("Usuarios generados", "generados"),
        ("Usuarios cursados", "cursados"),
        ("Enviados a orbita", "enviados_orbita"),
        ("Servicios terminados", "servicios_terminados"),
        ("Renunciados", "renunciados"),
        ("Reintentos exitosos", "reintentos_exitosos"),
        ("Reintentos fallidos", "reintentos_fallidos"),
        ("Servidores ocupados al final", "servidores_ocupados"),
        ("Usuarios orbita al final", "usuarios_orbita"),
        ("Tiempo ocupacion completa", "tiempo_ocupacion_completa"),
        ("Area servidores", "area_servidores"),
        ("Area orbita", "area_orbita"),
        ("Duracion atenciones terminadas", "duracion_total_atenciones")
    ]

    filas_simulacion = []

    for nombre, clave in indicadores_prueba:

        valor_sin = resultado_sin[clave]
        valor_con = resultado_con[clave]

        filas_simulacion.append([
            nombre,
            round(valor_sin, 6),
            round(valor_con, 6)
        ])

    imprimir_tabla(
        "PRIMERA SIMULACION COMPLETA",
        ["Indicador", "Sin renuncia", "Con renuncia"],
        filas_simulacion
    )



    # VALIDACION DE AMBOS ESCENARIOS
    validacion_sin = validar_simulacion(
        resultado_sin,
        parametros["N"],
        parametros["T"],
        parametros["theta_sin_renuncia"]
    )

    validacion_con = validar_simulacion(
        resultado_con,
        parametros["N"],
        parametros["T"],
        parametros["theta_con_renuncia"]
    )

    filas_validacion = []

    for nombre in validacion_sin:

        filas_validacion.append([
            nombre,
            "Correcto" if validacion_sin[nombre] else "Error",
            "Correcto" if validacion_con[nombre] else "Error"
        ])

    imprimir_tabla(
        "VALIDACION DEL SIMULADOR",
        ["Prueba", "Sin renuncia", "Con renuncia"],
        filas_validacion
    )

    if all(validacion_sin.values()) and all(validacion_con.values()):

        print("\nSimulador validado correctamente")

    else:

        print("\nSe encontraron errores en la simulacion")



    # CALCULO DE INDICADORES SIMULADOS

    indicadores_sin = calcular_indicadores_simulados(
        resultado_sin,
        parametros["N"],
        parametros["lambda_llegada"],
        parametros["mu"]
    )

    indicadores_con = calcular_indicadores_simulados(
        resultado_con,
        parametros["N"],
        parametros["lambda_llegada"],
        parametros["mu"]
    )

    # Presentacion de resultados.
    mostrar_indicadores(
        indicadores_sin,
        indicadores_con
    )

    # VALIDACION DE LOS INDICADORES

    pruebas_sin = validar_indicadores(
        resultado_sin,
        indicadores_sin,
        parametros["N"],
        parametros["tolerancia"]
    )

    pruebas_con = validar_indicadores(
        resultado_con,
        indicadores_con,
        parametros["N"],
        parametros["tolerancia"]
    )

    filas_pruebas = []

    for nombre in pruebas_sin:

        filas_pruebas.append([
            nombre,
            "Correcto" if pruebas_sin[nombre] else "Error",
            "Correcto" if pruebas_con[nombre] else "Error"
        ])

    imprimir_tabla(
        "VALIDACION DE INDICADORES SIMULADOS",
        ["Prueba", "Sin renuncia", "Con renuncia"],
        filas_pruebas
    )

    # Verificamos todas las pruebas.
    if all(pruebas_sin.values()) and all(pruebas_con.values()):

        print("\nIndicadores validados correctamente")

    else:

        print("\nSe encontraron errores en los indicadores")

    # GRAFICAS DE EVOLUCION TEMPORAL

    graficar_simulacion(
        resultado_sin,
        parametros["N"],
        "Sistema con orbita sin renuncia"
    )

    graficar_simulacion(
        resultado_con,
        parametros["N"],
        "Sistema con orbita con renuncia"
    )

    plt.show()