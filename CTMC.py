import matplotlib
matplotlib.use("Agg")
import Funciones              # Archivo Funciones.py (simuladores, Erlang, CTMC, gráficas...)
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from scipy.sparse import bmat, csr_matrix, eye
from scipy.sparse.linalg import expm_multiply


from pathlib import Path
from html import escape
import os


def ejecutar_punto_1(carpeta_resultados=None):
    """Ejecuta el punto 1 y escribe tablas y gráficas en un HTML independiente."""
    carpeta = Path(carpeta_resultados or Path(__file__).resolve().parent / "Resultados" / "Punto_1").resolve()
    carpeta.mkdir(parents=True, exist_ok=True)
    partes = []
    def seccion(titulo):
        partes.append("<h2>" + escape(str(titulo)) + "</h2>")
    def registrar(*valores, **opciones):
        if len(valores) > 1 and not any(isinstance(v, (pd.DataFrame, pd.Series, np.ndarray)) for v in valores):
            partes.append('<p>' + escape(' '.join(str(v) for v in valores)).replace('\n', '<br>') + '</p>')
            return
        for valor in valores:
            if isinstance(valor, (pd.DataFrame, pd.Series)):
                tabla = valor.to_frame() if isinstance(valor, pd.Series) else valor
                partes.append('<div class="tabla">' + tabla.to_html(border=0, float_format=lambda x: f"{x:.6g}", na_rep="No aplica") + '</div>')
            elif isinstance(valor, np.ndarray) and valor.ndim == 2:
                partes.append('<div class="tabla">' + pd.DataFrame(valor).to_html(border=0, float_format=lambda x: f"{x:.6g}") + '</div>')
            else:
                partes.append('<p>' + escape(str(valor)).replace('\n', '<br>') + '</p>')
    def verificar(resultado, esperado):
        return pd.DataFrame([{"Indicador": nombre, "Simulado": resultado[nombre], "Referencia codificada": valor,
                              "Coincide": abs(resultado[nombre]-valor) < 1e-9}
                             for nombre, valor in esperado.items()]).set_index("Indicador")
    def figura(nombre, ejecutar):
        ejecutar()
        partes.append('<figure><img src="' + escape(nombre, quote=True) + '" alt="' + escape(nombre, quote=True) + '"></figure>')
    anterior = Path.cwd()
    try:
        os.chdir(carpeta)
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
                registrar(f"⚠ Inestable: λ={lam} ≥ Nμ={N*mu}. No hay régimen estacionario ni fórmula de Erlang-C; "
                      f"la cola crece ≈ (λ-Nμ)·T = {(lam - N*mu)*T:.0f} usuarios.")
            return out

        # Uso de la teoría con los parámetros del grupo

        P = Funciones.Parametros_ini()                     # diccionario con todos los parámetros
        teo = teoria_1_1(P["lambda_llegada"], P["mu"], P["N"], P["T"])   # tablas teóricas (T = 60 min)

        registrar(f"A = λ/μ = {P['A']:.3f} Erl | ρ = A/N = {P['rho']:.3f} | T = {P['T']:g} min\n")
        registrar("Las fórmulas siguientes son referencias estacionarias; las simulaciones de 60 minutos empiezan vacías. Sus diferencias incluyen el efecto transitorio y no constituyen por sí solas una prueba de error. En el sistema con cola se calculan las esperas completas de llegadas anteriores al cierre, aunque algunas superen T; no es el promedio solo de esperas completadas antes de T. En el sistema sin cola, el tráfico ofrecido medido suma la ocupación atendida en [0,T] y la demanda hipotética de llamadas efectivamente rechazadas recortada al horizonte; el estimado por conteos usa el servicio medio completo.")

        registrar("=== TEORÍA: sistema SIN cola (Erlang-B) ===")
        registrar(teo["B"])   # to_string en vez de display (funciona fuera de Jupyter)

        if teo["C"] is not None:                           # solo si el sistema con cola es estable
            registrar("\n=== TEORÍA: sistema CON cola (Erlang-C) ===")
            registrar(teo["C"])


        seccion('1.1 Simulación: sistemas con y sin cola')
        #1. Simule de forma general el sistema de la figura durante un tiempo de operación T configurable (por defecto, una hora).
        #a. Sin cola (sistema con bloqueo, Erlang-B)
        #b. Con cola (sistema de espera, Erlang-C)

        # correr() ejecuta 30 veces el simulador (semillas distintas) y devuelve media e IC al 95 % de cada métrica.
        # comparar() pega la columna "Teoría" y marca con True/False si la teoría cae dentro del IC.

        sim_B = Funciones.correr(Funciones.simular_sin_cola, P)
        registrar("=== SIN COLA (Erlang-B) ===")
        registrar(Funciones.comparar(teo["B"], sim_B))

        sim_C = Funciones.correr(Funciones.simular_con_cola, P)
        registrar("\n=== CON COLA (Erlang-C) ===")
        registrar(Funciones.comparar(teo["C"], sim_C))

        # Integramos simultáneamente la distribución de estados y sus áreas.
        # El sistema empieza vacío, igual que cada corrida de 60 minutos.
        def predecir_horizonte(lam, mu, N, T, K, con_cola):
            Q = Funciones.matriz_Q(lam, mu, N, K)
            cantidad = K + 1
            cero = csr_matrix((cantidad, cantidad))
            sistema = bmat([[csr_matrix(Q.T), cero], [eye(cantidad, format="csr"), cero]], format="csr")
            inicial = np.zeros(2*cantidad)
            inicial[0] = 1.0
            final = expm_multiply(sistema*T, inicial)
            medio = expm_multiply(sistema*(T/2), inicial)
            dos_pasos = expm_multiply(sistema*(T/2), medio)
            diferencia_paso = float(np.max(np.abs(final-dos_pasos)))
            prob, area = final[:cantidad], final[cantidad:]
            if abs(prob.sum()-1) > 1e-9 or prob.min() < -1e-10 or diferencia_paso > 1e-7:
                raise ValueError("No convergió la integración transitoria del punto 1.")
            estados = np.arange(cantidad, dtype=float)
            ocupacion = float(np.minimum(estados, N) @ area)
            llenos = float(area[N:].sum())
            generadas = lam*T
            if con_cola:
                cola_final = float(np.maximum(estados-N, 0) @ prob)
                return {
                    "Conexiones generadas": generadas,
                    "Conexiones cursadas": generadas-cola_final,
                    "Conexiones en espera": lam*llenos,
                    "Tráfico cursado [Erl]": ocupacion/T,
                    "Cola al finalizar (esperada)": cola_final,
                    "Longitud media de la cola Lq": float(np.maximum(estados-N, 0) @ area)/T,
                    "Tiempo todos ocupados [min]": llenos,
                    "Duración total atenciones [min]": ocupacion,
                }, diferencia_paso, float(prob[-1])
            rechazadas = lam*llenos
            return {
                "Conexiones generadas": generadas,
                "Conexiones cursadas": generadas-rechazadas,
                "Conexiones rechazadas": rechazadas,
                "Tráfico cursado medido [Erl]": ocupacion/T,
                "Tiempo bloqueado [min]": llenos,
                "Duración total conexiones [min]": ocupacion,
                "Congestión de tiempo": llenos/T,
            }, diferencia_paso, float(prob[-1])

        lam, mu, N, T = P["lambda_llegada"], P["mu"], P["N"], P["T"]
        trans_B, paso_B, _ = predecir_horizonte(lam, mu, N, T, N, False)
        K_trans = max(N+1, int(P["K"]))
        while K_trans <= 500:
            t1, paso_1, frontera_1 = predecir_horizonte(lam, mu, N, T, K_trans, True)
            trans_C, paso_C, frontera_C = predecir_horizonte(lam, mu, N, T, K_trans+25, True)
            diferencia_K = max(abs(t1[k]-trans_C[k]) for k in trans_C)
            if diferencia_K <= 1e-7 and abs(frontera_1) <= 1e-8:
                break
            K_trans += 25
        else:
            raise ValueError("No convergió el truncamiento transitorio de la cola.")

        def tabla_transitoria(teorico, simulados, ocupacion_total=None):
            filas = []
            for nombre, valor in teorico.items():
                fila = simulados.loc[nombre]
                filas.append([nombre, valor, fila["Media sim"], fila["IC inf"], fila["IC sup"],
                              fila["IC inf"] <= valor <= fila["IC sup"]])
            if ocupacion_total is not None:
                fila = simulados.loc["Tiempo todos ocupados [min]"]
                valor = ocupacion_total/T
                filas.append(["Proporción temporal con todos ocupados", valor, fila["Media sim"]/T,
                              fila["IC inf"]/T, fila["IC sup"]/T,
                              fila["IC inf"]/T <= valor <= fila["IC sup"]/T])
            return pd.DataFrame(filas, columns=["Indicador", "Teoría transitoria", "Media simulada",
                                                "IC inf", "IC sup", "Teoría en IC"])

        registrar(f"Comparación transitoria desde el sistema vacío durante {T:g} minutos. La teoría se obtiene integrando la CTMC por exponencial de matriz y se contrasta con las mismas corridas de la tabla anterior. En cola se comprobó K={K_trans} frente a K={K_trans+25}, con diferencia máxima {diferencia_K:.3g}; la propagación en dos etapas difiere a lo sumo {max(paso_B, paso_1, paso_C):.3g}. Estar fuera de un IC no prueba por sí solo un error.")
        registrar("SIN COLA: teoría y simulación transitorias")
        registrar(tabla_transitoria(trans_B, sim_B))
        registrar("CON COLA: teoría y simulación transitorias")
        registrar(tabla_transitoria(trans_C, sim_C, trans_C["Tiempo todos ocupados [min]"]))

        figura('evolucion_temporal.png', lambda: Funciones.grafica_evolucion_temporal(P))      # guarda evolucion_temporal.png
        teoria_1_1(1.2 * P["N"] * P["mu"], P["mu"], P["N"], 120) # imprime advertencia de inestabilidad
        figura('inestabilidad_cola.png', lambda: Funciones.grafica_inestabilidad(P, rho_inestable=1.2, T_inestable=120)) # guarda inestabilidad_cola.png


        seccion('1.2 Prueba con traza fija')
        registrar("Las tablas muestran la secuencia reproducida y la comparación con valores de referencia codificados. Es necesario conservar y presentar por separado la solución manual independiente; el programa no sustituye esa entrega.")
        #2. Prueba con traza fija.

        # Aquí no hay azar: el simulador usa los tiempos entre llegadas a(k) y de servicio s(k) del grupo 1.
        a, s, N, T = P["a"], P["s"], P["N_traza"], P["T"]

        # ---- Sin cola ----
        reg_B = []                                         # el simulador llena esta lista con (llegada, inicio, fin) de cada usuario
        res_B = Funciones.simular_sin_cola(None, None, N, T, None, a=a, s=s, registro=reg_B)   # lam, mu y rng no se usan con traza
        registrar("=== TRAZA: SIN COLA ===")
        registrar(Funciones.tabla_eventos(reg_B))   # tabla de eventos para comparar con la hecha a mano
        registrar(verificar(res_B, {                       # valores calculados a mano: debe decir OK en cada fila
            "Conexiones generadas": 10,
            "Conexiones cursadas": 8,
            "Conexiones rechazadas": 2,
            "Tiempo bloqueado [min]": 13,
            "Duración total conexiones [min]": 41,
        }))

        # ---- Con cola ----
        reg_C = []
        res_C = Funciones.simular_con_cola(None, None, N, T, None, a=a, s=s, registro=reg_C)
        registrar("\n=== TRAZA: CON COLA ===")
        registrar(Funciones.tabla_eventos(reg_C))
        registrar(verificar(res_C, {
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
        }))

        # Referencia explícita por usuario para la traza fija del grupo 1.
        # Debe cotejarse con el desarrollo manual independiente de los estudiantes.
        if (N == 2 and T >= 30 and list(a) == [1, 4, 3, 2, 1, 4, 3, 2, 1, 4]
                and list(s) == [6, 3, 5, 7, 4, 6, 3, 5, 7, 4]):
            llegadas_ref = [1, 5, 8, 10, 11, 15, 18, 20, 21, 25]
            inicios_B = [1, 5, 8, 10, None, 15, 18, None, 21, 25]
            fines_B = [7, 8, 13, 17, None, 21, 21, None, 28, 29]
            inicios_C = [1, 5, 8, 10, 13, 17, 18, 21, 23, 26]
            fines_C = [7, 8, 13, 17, 17, 23, 21, 26, 30, 30]
            def cotejar_usuarios(registro, inicios, fines):
                filas = []
                for k, (r, llegada, inicio, fin) in enumerate(
                        zip(registro, llegadas_ref, inicios, fines), start=1):
                    coincide = (r['usuario'] == k and r['llegada'] == llegada
                                and r['inicio'] == inicio and r['fin'] == fin)
                    filas.append({'Usuario': k, 'Llegada referencia': llegada,
                        'Inicio referencia': inicio, 'Fin referencia': fin,
                        'Llegada simulada': r['llegada'], 'Inicio simulado': r['inicio'],
                        'Fin simulado': r['fin'], 'Coincide': coincide})
                if len(registro) != len(llegadas_ref):
                    raise ValueError('La traza no tiene los diez usuarios esperados.')
                return pd.DataFrame(filas).set_index('Usuario')
            registrar('Comparación por usuario con la referencia de la traza del grupo 1; No aplica indica rechazo. Las salidas simultáneas se procesan antes de las llegadas.')
            registrar('Sin cola'); registrar(cotejar_usuarios(reg_B, inicios_B, fines_B))
            registrar('Con cola'); registrar(cotejar_usuarios(reg_C, inicios_C, fines_C))
        else:
            registrar('La comparación por usuario precalculada corresponde a la traza del grupo 1 con dos servidores; debe adaptarse para otra configuración.')

        seccion('1.3 Modelo CTMC')
        #3. Modelo CTMC.

        lam, mu, N, A, K = P["lambda_llegada"], P["mu"], P["N"], P["A"], P["K"]

        # ---- Sin cola: cadena con estados 0..N ----
        Q_B = Funciones.matriz_Q(lam, mu, N, N)            # matriz generadora (tasas de transición)
        pi_B = Funciones.resolver_pi(Q_B)                  # distribución estacionaria: pi Q = 0, suma(pi) = 1
        registrar("Q (sin cola):\n", Q_B)
        registrar("pi:", pi_B, "| suma =", pi_B.sum(), "| residuo =", np.abs(pi_B @ Q_B).max())   # comprobaciones numéricas
        registrar("Bloqueo CTMC:", pi_B[N], "| Erlang-B:", Funciones.erlang_b(A, N))   # bloqueo = prob. del estado N

        # Aumentar K hasta controlar tanto la frontera como el cambio en indicadores.
        tol = P["tolerancia"]
        if lam >= N * mu:
            raise ValueError("La CTMC estacionaria con cola requiere lambda < N*mu.")
        def indicadores_cola(k):
            q = Funciones.matriz_Q(lam, mu, N, k)
            prob = Funciones.resolver_pi(q)
            espera = float(prob[N:].sum())
            cola = float(sum((j-N)*prob[j] for j in range(N+1, k+1)))
            return q, prob, espera, cola

        filas_convergencia = []
        K = max(int(K), N + 1)
        while K <= 500:
            q_k, pi_k, espera_k, cola_k = indicadores_cola(K)
            _, _, espera_mayor, cola_mayor = indicadores_cola(K + 25)
            diferencia = max(abs(espera_k-espera_mayor), abs(cola_k-cola_mayor))
            filas_convergencia.append([K, abs(pi_k[K]), espera_k, cola_k, K+25, diferencia])
            if abs(pi_k[K]) <= tol and diferencia <= tol:
                break
            K += 10
        else:
            raise ValueError("No convergió el truncamiento de la CTMC con cola hasta K=500.")
        registrar(f"K seleccionado = {K}; se comparó con K = {K+25}. La frontera y la variación máxima de P(espera) y Lq son menores o iguales a {tol:g}; es una comprobación numérica, no una cota exacta del error.")
        registrar(pd.DataFrame(filas_convergencia, columns=["K", "Probabilidad frontera", "P(espera)", "Lq", "K ampliado", "Diferencia máxima"]))

        # ---- Con cola: cadena con estados 0..K (truncada en K) ----
        Q_C = Funciones.matriz_Q(lam, mu, N, K)
        pi_C = Funciones.resolver_pi(Q_C)
        partes.append('<details><summary>Matriz Q completa con cola (estados 0 a K)</summary><div class="tabla">' + pd.DataFrame(Q_C).to_html(border=0, float_format=lambda x: f"{x:.6g}") + '</div></details>')
        P_espera = pi_C[N:].sum()                          # espera = prob. de que haya N o más usuarios
        Lq = sum((i - N) * pi_C[i] for i in range(N + 1, K + 1))   # longitud media de cola: sum (i - N) * pi_i
        registrar("\nP(espera) CTMC:", P_espera, "| Erlang-C:", Funciones.erlang_c(A, N))
        registrar("Lq CTMC:", Lq, "| fórmula:", Funciones.erlang_c(A, N) * A / (N - A))

        # ---- Justificación de K: se resuelve la cadena con distintos K y se mira que los resultados dejen de cambiar ----
        filas = []
        for k in [3, 5, 10, 15, 20, 30, 50]:
            p = Funciones.resolver_pi(Funciones.matriz_Q(lam, mu, N, k))
            # abs(p[k]) porque con K grande aparece ruido numérico (~1e-17) que puede salir negativo
            filas.append([k, abs(p[k]), p[N:].sum(), sum((i - N) * p[i] for i in range(N + 1, k + 1))])
        registrar("\n", pd.DataFrame(filas, columns=["K", "pi_K", "P(espera)", "Lq"]))

        # K mínimo: el primer K cuya probabilidad en el último estado ya es menor que la tolerancia (1e-8)
        K_min = N + 1
        while abs(Funciones.resolver_pi(Funciones.matriz_Q(lam, mu, N, K_min))[K_min]) >= P["tolerancia"]:
            K_min += 1
        registrar("K mínimo con pi_K <", P["tolerancia"], ":", K_min)

        # ---- Comparación con la simulación: fracción del tiempo que el simulador pasa en cada estado ----
        mB, hB = Funciones.simular_estados(Funciones.simular_sin_cola, P, N)   # media y medio ancho del IC por estado
        mC, hC = Funciones.simular_estados(Funciones.simular_con_cola, P, K)
        registrar("Comparación por estado: el último intervalo simulado reúne los estados mayores o iguales que K; la probabilidad teórica en K corresponde a la frontera de la cadena truncada. La gráfica representa solo los primeros 12 estados; la tabla contiene todos.")
        registrar(pd.DataFrame({"Estado": range(N+1), "CTMC": pi_B, "Simulación": mB, "IC inferior": mB-hB, "IC superior": mB+hB}))
        registrar(pd.DataFrame({"Estado": list(range(K))+[f"≥{K}"], "CTMC truncada": pi_C, "Simulación": mC, "IC inferior": mC-hC, "IC superior": mC+hC}))
        registrar("\nBloqueo sim:", mB[N], "| P(espera) sim:", mC[N:].sum(),
              "| Lq sim:", sum((i - N) * mC[i] for i in range(N + 1, K + 1)))
        figura('estados_ctmc.png', lambda: Funciones.grafica_estados(pi_B, mB, pi_C, mC))      # barras CTMC vs simulación (guarda estados_ctmc.png)


        seccion('1.4 Validación estadística')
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
            registrar(f"N={N}, A={A}: B = {Funciones.erlang_b(A, N):.4f}")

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
        registrar(tabla)
        registrar("Dentro del IC:", tabla["Dentro"].sum(), "de", len(tabla))
        registrar(f"El mayor error relativo observado es {100*tabla['Error rel'].max():.3g} %. El error relativo de la tabla es una proporción; multiplíquese por 100 para expresarlo en porcentaje. Los intervalos de Student describen la variación entre corridas independientes; no garantizan cobertura simultánea y un valor fuera del IC no demuestra por sí solo una falla.")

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
        registrar(pd.DataFrame(filas, columns=["m", "h llamada", "h*sqrt(m)", "h Wq", "h*sqrt(m) Wq"]))

        figura('ancho_ic.png', lambda: Funciones.grafica_ancho(ms, anchos_B, anchos_C))    # ancho del IC (normalizado) vs m, frente a la curva 1/raíz(m)


        seccion('1.5 Régimen transitorio')
        registrar("El sistema inicia vacío: cada horizonte finito se contrasta con una referencia estacionaria, no con una predicción transitoria exacta. A cargas elevadas puede tardar más en acercarse al régimen estacionario; descartar un período inicial también reduce los datos observados. Los intervalos no son independientes cuando reutilizan las mismas trayectorias.")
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
        registrar(tabla)

        figura('transitorio_wq.png', lambda: Funciones.grafica_transitoria(P, N))                # espera media según el instante de llegada, entre Wq teórico

        seccion('1.6 Distribución del servicio')
        registrar("Con llegadas Poisson, capacidad finita y la misma media de servicio, el bloqueo Erlang-B es insensible a la forma de la distribución del servicio bajo los supuestos del modelo. En el sistema con espera, su variabilidad sí puede afectar Wq y Lq. Allen-Cunneen es una aproximación, no un resultado exacto; se deben considerar los intervalos, no solo las medias.")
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
            registrar(tipo, "media =", round(x.mean(), 4), "| CV =", round(x.std() / x.mean(), 3))

        # b) Resultados para dos cargas (rho = 0.4 es la del grupo; rho = 0.8 hace más visibles las diferencias)
        for rho in [0.4, 0.8]:
            lam = rho * N * mu
            A = lam / mu
            C = Funciones.erlang_c(A, N)
            wq = C / (N * mu - lam)                        # Wq teórico para servicio exponencial (M/M/N)
            registrar(f"\n=== rho = {rho} | Erlang-B = {Funciones.erlang_b(A, N):.4f} | "
                  f"Erlang-C = {C:.4f} | Wq M/M/N = {wq:.4f} ===")
            resumen = {}
            incertidumbre = []
            for servicio in ["exp", "det", "hiper"]:
                dfB, dfC = correr_servicio(N, rho, P, servicio)
                resumen[servicio] = pd.concat([dfB.mean(), dfC.mean()])     # media de las corridas, métrica por métrica
                for sistema, df in (("Sin cola", dfB), ("Con cola", dfC)):
                    for metrica in df.columns:
                        media, hw = Funciones.intervalo(df[metrica], P["confianza"])
                        incertidumbre.append([sistema, servicio, metrica, media, media-hw, media+hw])
            # Qué mirar: sin cola (congestiones y pi_i) NO debe cambiar entre columnas; con cola (Wq, Lq) SÍ.
            registrar(pd.DataFrame(resumen))
            registrar(pd.DataFrame(incertidumbre, columns=["Sistema", "Servicio", "Métrica", "Media", "IC inf", "IC sup"]))
            # Aproximación de Allen-Cunneen: Wq(M/G/N) ≈ (1 + CV^2)/2 * Wq(M/M/N)
            # factor 0.5 para determinístico (CV = 0) y 2.5 para CV = 2
            registrar("Wq aprox. determinístico:", round(0.5 * wq, 4),
                  "| Wq aprox. hiperexp.:", round((1 + P["CV_servicio"] ** 2) / 2 * wq, 4))


        seccion('1.7 Congestión de tiempo y de llamada')
        registrar("Con llegadas Poisson independientes, PASTA relaciona la congestión vista por las llegadas con la fracción de tiempo de ocupación completa. En fuentes finitas, las fuentes ocupadas no generan llamadas, por lo que las llegadas observan el sistema con una ponderación distinta. Un IC que excluya cero puede ocurrir por variabilidad y debe analizarse; no prueba que PASTA sea falso.")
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
        registrar("=== POISSON: congestión de tiempo vs de llamada ===")
        registrar(pd.DataFrame(filas, columns=["N", "rho", "Erlang-B", "Tiempo", "Llamada", "Dif.",
                                           "IC inf", "IC sup", "0 dentro"]))

        # b) K fuentes finitas: ahora las dos congestiones son distintas

        K, alpha = P["K_fuentes"], P["alpha"]
        if K <= N:
            registrar(f"Caso compartido del grupo: K={K} fuentes y N={N} servidores. Como K≤N, no puede haber bloqueo; se conserva este parámetro y se añade un caso ilustrativo con más fuentes que servidores.")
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
        registrar(f"\n=== FUENTES FINITAS: K = {K}, alpha = {alpha}, N = {N} ===")
        for nombre, serie, teo in [("Congestión de tiempo", tiempos, Funciones.engset_tiempo(K, a, N)),
                                   ("Congestión de llamada", llamadas, Funciones.engset_llamada(K, a, N)),
                                   ("Diferencia (tiempo - llamada)", difs,
                                    Funciones.engset_tiempo(K, a, N) - Funciones.engset_llamada(K, a, N))]:
            media, hw = Funciones.intervalo(serie, P["confianza"])
            registrar(f"{nombre:30s} teoría (Engset) = {teo:.5f} | sim = {media:.5f} | "
                  f"IC = [{media - hw:.5f}, {media + hw:.5f}] | dentro: {media - hw <= teo <= media + hw}")
        registrar("Con Poisson y el mismo lambda = K*alpha, Erlang-B daría:", round(Funciones.erlang_b(K * alpha / mu, N), 5))

        K_ejemplo = N + 3
        alpha_ejemplo = P["lambda_llegada"] / K_ejemplo
        t_ej, l_ej = [], []
        for i in range(P["corridas"]):
            d = Funciones.simular_fuentes_finitas_estacionario(
                alpha_ejemplo, mu, N, K_ejemplo, P["T_calentamiento"],
                P["T_estacionario"], np.random.default_rng(P["semilla"] + 50000 + i))
            t_ej.append(d["Cong. de tiempo"])
            l_ej.append(d["Cong. de llamada"])
        registrar(f"Ejemplo ilustrativo: K={K_ejemplo}>N={N}, alpha={alpha_ejemplo:g}; se mantiene K·alpha={P['lambda_llegada']:g} sin modificar los parámetros compartidos. Este caso muestra la diferencia entre congestiones.")
        filas_ejemplo = []
        teo_t = Funciones.engset_tiempo(K_ejemplo, alpha_ejemplo/mu, N)
        teo_l = Funciones.engset_llamada(K_ejemplo, alpha_ejemplo/mu, N)
        for nombre, muestras, teo in (
            ("Tiempo", t_ej, teo_t),
            ("Llamada", l_ej, teo_l),
            ("Diferencia tiempo − llamada", np.asarray(t_ej)-np.asarray(l_ej), teo_t-teo_l),
        ):
            media, hw = Funciones.intervalo(muestras, P["confianza"])
            filas_ejemplo.append([nombre, teo, media, media-hw, media+hw])
        registrar(pd.DataFrame(filas_ejemplo, columns=["Congestión", "Engset", "Simulación", "IC inf", "IC sup"]))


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
        registrar(f"=== VARIANDO K (lambda = K*alpha = {P['lambda_llegada']:g} fijo) ===")
        registrar(pd.DataFrame(filas, columns=["K", "alpha", "Tiempo teo", "Tiempo sim", "Llamada teo", "Llamada sim"]))
        figura('fuentes_finitas.png', lambda: Funciones.grafica_fuentes(Ks, t_sim, l_sim, P["lambda_llegada"], mu, N))    # curvas Engset + puntos simulados

        seccion('1.8 Dimensionamiento')
        registrar("El dimensionamiento teórico selecciona el menor número de circuitos con Erlang-B menor o igual al GoS objetivo; el resultado simulado es una estimación finita y su incertidumbre se muestra en la tabla.")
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
        registrar(tabla[tabla["A"].isin([A_grupo, A_crec])])

        # b) Circuitos necesarios para GoS <= 1 %: teoría (Erlang-B) vs simulación
        filas_dimensionamiento = []
        for A in traficos:
            Nt = Funciones.circuitos_necesarios(A, GoS)
            Ns, sim = curvas[A]
            Nsim = next(n for n, g in zip(Ns, sim) if g <= GoS)    # primer N cuyo GoS simulado cumple
            filas_dimensionamiento.append([A, Nt, Nsim])
        registrar(pd.DataFrame(filas_dimensionamiento, columns=["A [Erl]", "N teórico", "N simulado"]))
        N_grupo = Funciones.circuitos_necesarios(A_grupo, GoS)
        N_crec = Funciones.circuitos_necesarios(A_crec, GoS)
        registrar(f"\nGrupo: A = {A_grupo:g} -> N = {N_grupo} | +30 %: A = {A_crec:g} -> N = {N_crec}")

        # c) Economía de escala: tráfico máximo por circuito con GoS = 1 %
        filas_economia = []
        for n in [1, 2, 4, 5, 8, 10, 20, 50, 100]:
            a = Funciones.trafico_maximo(n, GoS)
            filas_economia.append([n, a, a / n])
        registrar(pd.DataFrame(filas_economia, columns=["N", "A máximo", "A máximo/N"]))

        # d) Sensibilidad: se parte del punto de operación (A_grupo, N_grupo) y se cambia una magnitud a la vez
        B0 = Funciones.erlang_b(A_grupo, N_grupo)
        m0, _ = Funciones.gos_simulado(A_grupo, N_grupo, P)
        registrar(f"\nBase: A = {A_grupo:g}, N = {N_grupo}: GoS sim = {m0:.4f} | Erlang-B = {B0:.4f}")
        for nombre, A, N in [("Tráfico +30 %", A_crec, N_grupo),
                             ("Un circuito menos", A_grupo, N_grupo - 1),
                             ("Un circuito más", A_grupo, N_grupo + 1)]:
            m, hw = Funciones.gos_simulado(A, N, P)
            b = Funciones.erlang_b(A, N)
            registrar(f"{nombre:20s} sim = {m:.4f} ± {hw:.4f} (x{m / m0:.2f}) | Erlang-B = {b:.4f} (x{b / B0:.2f})")
        # elasticidad exacta: d ln B / d ln A = N - A(1 - B)
        registrar("Elasticidad al tráfico:", N_grupo - A_grupo * (1 - B0))

        figura('dimensionamiento.png', lambda: Funciones.grafica_dimensionamiento(curvas, N_grupo, A_grupo, N_crec, A_crec, GoS))   # guarda dimensionamiento.png


        '''
        2. Sistema con órbita
        '''


        html = """<!doctype html><html lang="es"><head><meta charset="utf-8"><title>Punto 1 - Sistemas de teletráfico</title><style>body{font-family:Arial,sans-serif;color:#182434;line-height:1.45;max-width:1280px;margin:32px auto;padding:0 24px}h1,h2{color:#123d68}h2{margin-top:38px;border-bottom:2px solid #dbe6f1}table{border-collapse:collapse;font-size:13px;margin:14px 0 24px}th,td{border:1px solid #cfdae5;padding:7px;text-align:right}th{background:#123d68;color:white}.tabla{overflow-x:auto}img{width:100%;height:auto}figure{margin:24px 0}</style></head><body><h1>Punto 1 - Sistemas con y sin cola</h1>""" + "\n".join(partes) + "</body></html>"
        ruta = carpeta / "reporte_punto_1.html"
        ruta.write_text(html, encoding="utf-8")
        return ruta
    finally:
        os.chdir(anterior)


if __name__ == "__main__":
    ejecutar_punto_1()
    from experimentos_orbita import ejecutar_experimentos
    ejecutar_experimentos()
