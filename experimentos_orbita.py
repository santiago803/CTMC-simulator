"""Experimentos reproducibles y reporte breve del Punto 2."""
from __future__ import annotations

# csv exporta las métricas y json prepara los datos de la matriz para el visor HTML.
import csv
import json
# math aporta raíces, redondeos y comprobaciones de valores finitos.
import math
# Path construye las rutas de salida y escape permite insertar etiquetas como texto en el HTML.
from pathlib import Path
from html import escape

# El backend de Matplotlib permite guardar figuras en archivos durante una ejecución sin ventanas.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
# NumPy opera sobre todas las probabilidades de estado a la vez.
import numpy as np

from Funciones import Parametros_ini
from modelo_teorico_orbita import (
    construir_matriz_Q,
    calcular_limites,
    graficar_CTMC,
    media_orbita_un_servidor,
    resolver_modelo,
)
from simulador_orbita import (
    graficar_simulacion,
    simular_orbita,
    validar_simulacion,
)


# La simulación y la teoría parten del mismo conjunto de parámetros de Funciones.py.
parametros = Parametros_ini()
# Cuantil 0,975 de Student con 29 grados de libertad: queda un 2,5 % a cada lado del intervalo bilateral.
T_CRITICO_95_N30 = 2.045229642

# Relaciona los nombres internos de las métricas con las etiquetas que verá el lector.
CLAVES_OPERATIVAS = [
    ("generados", "Conexiones generadas"),
    ("cursados", "Conexiones que inician servicio"),
    ("enviados_orbita", "Conexiones enviadas a la órbita"),
    ("renunciados", "Conexiones que renuncian"),
    ("servicios_terminados", "Servicios terminados"),
    ("trafico_ofrecido", "Tráfico ofrecido (E)"),
    ("trafico_cursado", "Tráfico cursado (E)"),
    ("usuarios_orbita", "Usuarios en órbita al finalizar"),
    ("media_orbita", "Usuarios medios en órbita"),
    ("prob_ocupacion", "Probabilidad de ocupación completa"),
    ("fraccion_renuncia", "Fracción de renuncias"),
    ("tiempo_medio_sistema", "Tiempo medio en sistema (min)"),
    ("tiempo_medio_orbita", "Tiempo medio en órbita (min)"),
    ("tiempo_ocupacion_completa", "Tiempo de ocupación completa (min)"),
    ("duracion_total_atenciones", "Duración total de atenciones (min)"),
]
# Estos cuatro indicadores se usan en la comparación principal entre la CTMC y la simulación.
CLAVES_CTMC = [
    ("media_orbita", "Usuarios medios en órbita"),
    ("prob_ocupacion", "Probabilidad de ocupación completa"),
    ("fraccion_renuncia", "Fracción de renuncias"),
    ("trafico_cursado", "Tráfico cursado (E)"),
]
# Selecciona las magnitudes para las que se calcula una predicción desde el sistema vacío.
CLAVES_TRANSITORIAS = [
    (clave, etiqueta) for clave, etiqueta in CLAVES_OPERATIVAS
    if clave in {"generados", "cursados", "enviados_orbita", "renunciados",
                 "servicios_terminados", "trafico_ofrecido", "trafico_cursado",
                 "usuarios_orbita", "media_orbita", "prob_ocupacion",
                 "tiempo_ocupacion_completa", "duracion_total_atenciones"}
]


# Un cuantil es el valor bajo el cual cae una fracción dada de la distribución. Los cuartiles son el caso 25 %, 50 % y 75 %.
# Aquí se usa el cuantil 97,5 % de Student porque se estima la desviación a partir de las mismas corridas.
def calcular_intervalo(datos, confianza=0.95):
    """IC de Student para 30 o más corridas independientes."""
    # valores contiene una medida por corrida independiente. n cuenta corridas, no eventos individuales.
    valores = np.asarray(datos, dtype=float)
    n = len(valores)
    if n < 30:
        raise ValueError("El enunciado exige al menos 30 corridas independientes.")
    if confianza != 0.95:
        raise ValueError("Este reporte está configurado para IC del 95%.")
    # Aproximación de Cornish-Fisher al cuantil t de Student (n >= 30).
    # z es el cuantil 0,975 de la normal estándar. gl=n−1 porque estimar la media impone una restricción a las desviaciones.
    z, gl = 1.959963984540054, n - 1
    # Para n=30 se usa el valor tabulado. Para n mayor se corrige z con potencias de 1/gl.
    # Los términos de Cornish–Fisher aproximan el cuantil de Student. Al crecer gl, la corrección disminuye.
    t_critico = T_CRITICO_95_N30 if n == 30 else (
        z + (z**3 + z)/(4*gl)
        + (5*z**5 + 16*z**3 + 3*z)/(96*gl**2)
        + (3*z**7 + 19*z**5 + 17*z**3 - 15*z)/(384*gl**3)
        + (79*z**9 + 776*z**7 + 1482*z**5 - 1920*z**3 - 945*z)/(92160*gl**4)
    )
    # El margen del IC es el cuantil de Student por el error estándar de la media entre corridas.
    # media es el centro del intervalo. ddof=1 usa n−1 en la varianza muestral.
    media = float(valores.mean())
    # s/√n estima la variación de la media entre muestras. El cuantil convierte ese error estándar en un margen bilateral.
    margen = float(t_critico * valores.std(ddof=1) / math.sqrt(n))
    return {
        "n": n,
        "media": media,
        "desviacion": float(valores.std(ddof=1)),
        "margen": margen,
        "inferior": media - margen,
        "superior": media + margen,
    }


# El simulador ya acumuló las medidas en la ventana solicitada y las guardó en observacion.
def medir_estacionario(resultado, N, calentamiento):
    """Compatibilidad con la interfaz anterior: devuelve la ventana observada."""
    return resultado["observacion"]


def ejecutar_corridas(N, lambda_llegada, mu, nu, theta, T, calentamiento,
                      corridas, semilla):
    """Corre semillas consecutivas e independientes y calcula IC95% por métrica."""
    # Cada corrida aporta un valor por indicador, medido después del calentamiento.
    muestras = {clave: [] for clave, _ in CLAVES_OPERATIVAS}
    # k desplaza la semilla para que cada repetición tenga una trayectoria propia y reproducible.
    for k in range(corridas):
        # resultado contiene los conteos y áreas de una corrida. Se omite el historial para reducir el uso de memoria.
        resultado = simular_orbita(
            N, lambda_llegada, mu, nu, theta, T, semilla + k,
            calentamiento=calentamiento, registrar_historial=False
        )
        # Comprueba los balances de la corrida antes de incluir sus medidas en los intervalos.
        # validacion guarda una comprobación por regla de conservación o capacidad.
        validacion = validar_simulacion(resultado, N, T, theta)
        if not all(validacion.values()):
            raise RuntimeError(f"Falló la validación de la corrida {k + 1}: {validacion}")
        for clave in muestras:
            muestras[clave].append(resultado["observacion"][clave])
    return {clave: calcular_intervalo(datos) for clave, datos in muestras.items()}


def prediccion_operativa(modelo, lambda_llegada, mu, theta, duracion):
    """Predicciones estacionarias derivadas de pi antes de ejecutar el simulador."""
    # L_n es el número esperado en órbita y L_s es el número esperado en servicio.
    L_n = modelo["media_orbita"]
    L_s = modelo["ocupados_medios"]
    # p_lleno es la probabilidad estacionaria de que los N servidores estén ocupados.
    p_lleno = modelo["prob_ocupacion"]
    # En equilibrio, la tasa media de servicios terminados se obtiene de los servidores ocupados.
    tasa_cursada = mu * L_s
    # Multiplica las tasas por los minutos observados para predecir conteos en esa ventana.
    return {
        "generados": lambda_llegada * duracion,
        "cursados": tasa_cursada * duracion,
        # Las llegadas de Poisson encuentran el sistema lleno con probabilidad p_lleno. λ·p_lleno da los bloqueos por minuto.
        "enviados_orbita": lambda_llegada * p_lleno * duracion,
        # θ·L_n es el ritmo medio de abandonos. En equilibrio, inicios y terminaciones tienen la misma tasa media.
        "renunciados": theta * L_n * duracion,
        "servicios_terminados": tasa_cursada * duracion,
        "trafico_ofrecido": lambda_llegada / mu,
        "trafico_cursado": L_s,
        "usuarios_orbita": L_n,
        "media_orbita": L_n,
        "prob_ocupacion": p_lleno,
        "fraccion_renuncia": modelo["fraccion_renuncia"],
        "tiempo_medio_sistema": modelo["tiempo_medio_sistema"],
        "tiempo_medio_orbita": modelo["tiempo_medio_orbita"],
        # p_lleno por la duración da minutos con el sistema lleno. L_s por la duración da minutos totales de atención.
        "tiempo_ocupacion_completa": p_lleno * duracion,
        "duracion_total_atenciones": L_s * duracion,
    }


# Ecuación transitoria: p′(t)=p(t)Q. Su solución describe cómo cambia la distribución antes de llegar al equilibrio.
# RK4 integra esta ecuación en pasos cortos. La integración se hace sobre la malla de estados (i,n) y acumula las áreas de interés.
def prediccion_transitoria(N, M, lam, mu, nu, theta, duracion, paso=0.01):
    """Integra probabilidades y áreas desde (0,0), por Runge-Kutta de orden 4."""
    # Cada fila representa n usuarios en órbita; cada columna, i ocupados.
    # n es una columna e i una fila. NumPy las extiende sobre la malla para ponderar cada estado (i,n).
    n = np.arange(M + 1, dtype=float)[:, None]
    i = np.arange(N + 1, dtype=float)[None, :]
    # p[n,i] guarda la probabilidad de ese estado. Al comienzo toda la masa está en (0,0).
    p = np.zeros((M + 1, N + 1)); p[0, 0] = 1.0
    areas = np.zeros(5)  # órbita, ocupados, llenos, inicios, abandonos
    # Limita el paso según las tasas del modelo y reparte la duración en pasos iguales.
    # max_tasa acota la rapidez de salida de cualquier estado para elegir el paso de integración.
    max_tasa = lam + N * mu + M * (nu + theta)
    # pasos redondea hacia arriba el número de avances. dt es el paso efectivo para terminar justo en la duración prevista.
    pasos = math.ceil(duracion / min(paso, 2.0 / max_tasa))
    dt = duracion / pasos

    # x es la distribución que se evalúa en esta etapa. dx acumula su variación por minuto.
    def derivada(x):
        dx = np.zeros_like(x)
        # Resta el flujo de cada estado de origen y súmalo al destino. Una llegada libre ocupa un servidor.
        llegadas_libres = lam * x[:, :-1]
        dx[:, :-1] -= llegadas_libres; dx[:, 1:] += llegadas_libres
        # Con todos los servidores ocupados, una llegada sube un nivel de órbita si cabe bajo el corte M.
        bloqueadas = lam * x[:-1, -1]
        dx[:-1, -1] -= bloqueadas; dx[1:, -1] += bloqueadas
        # servicios mueve probabilidad desde i servidores ocupados hasta i−1 en el mismo nivel de órbita.
        servicios = x[:, 1:] * (i[:, 1:] * mu)
        dx[:, 1:] -= servicios; dx[:, :-1] += servicios
        # Un reintento exitoso baja un nivel de órbita y ocupa un servidor. Una renuncia solo baja el nivel.
        reintentos = x[1:, :-1] * (n[1:, :] * nu)
        dx[1:, :-1] -= reintentos; dx[:-1, 1:] += reintentos
        renuncias = x[1:, :] * (n[1:, :] * theta)
        dx[1:, :] -= renuncias; dx[:-1, :] += renuncias
        # Calcula las ocupaciones y tasas instantáneas que se acumularán a lo largo del tiempo.
        # llenos suma la última columna: todos los estados con i=N, cualquiera que sea n.
        llenos = x[:, -1].sum()
        # recompensas son cinco magnitudes instantáneas. Integrarlas da usuarios·minuto, minutos llenos y conteos esperados.
        recompensas = np.array([(x*n).sum(), (x*i).sum(), llenos,
                                 lam*(1-llenos) + reintentos.sum(), renuncias.sum()])
        return dx, recompensas

    # Combina cuatro evaluaciones por paso para avanzar las probabilidades y sus integrales con RK4.
    for _ in range(pasos):
        # k1 es la pendiente inicial de las probabilidades y a1 la de las áreas.
        k1, a1 = derivada(p)
        # k2 y a2 estiman esas pendientes a mitad del paso usando la primera predicción.
        k2, a2 = derivada(p + dt*k1/2)
        # k3 y a3 revisan el punto medio con la segunda estimación.
        k3, a3 = derivada(p + dt*k2/2)
        # k4 y a4 evalúan el extremo final usando la pendiente revisada del punto medio.
        k4, a4 = derivada(p + dt*k3)
        # Los pesos 1,2,2,1 divididos por seis combinan las cuatro pendientes para actualizar p y las áreas.
        p += dt*(k1 + 2*k2 + 2*k3 + k4)/6
        areas += dt*(a1 + 2*a2 + 2*a3 + a4)/6
    # Comprueba la suma de probabilidades, el menor valor y la masa en el último nivel de órbita.
    if abs(p.sum()-1) > 1e-8 or p.min() < -1e-9 or p[-1, :].sum() > 1e-8:
        raise ValueError("Predicción transitoria: revisar paso o truncamiento.")
    # Las áreas dan promedios del período. La última distribución da el tamaño esperado de la órbita al cierre.
    orbita, ocupados, llenos, inicios, renuncias = areas
    return {
        "generados": lam*duracion, "cursados": inicios,
        "enviados_orbita": lam*llenos, "renunciados": renuncias,
        "servicios_terminados": mu*ocupados, "trafico_ofrecido": lam/mu,
        "trafico_cursado": ocupados/duracion, "usuarios_orbita": float((p*n).sum()),
        "media_orbita": orbita/duracion, "prob_ocupacion": llenos/duracion,
        "tiempo_ocupacion_completa": llenos, "duracion_total_atenciones": ocupados,
    }


# Comprobación numérica: separa el efecto de discretizar el tiempo del efecto de cortar la órbita.
def evaluar_transitorio(theta, semilla):
    # p es aquí el diccionario de configuración. Dentro de prediccion_transitoria, p era la distribución.
    p = parametros
    # args reúne capacidad, corte de órbita, tasas y horizonte usados en ambas ejecuciones.
    args = (p["N"], p["M"], p["lambda_llegada"], p["mu"], p["nu"], theta, p["T"])
    # Reduce el paso temporal y luego amplía la órbita para comprobar ambos errores por separado.
    fino = prediccion_transitoria(*args, paso=0.005)
    grueso = prediccion_transitoria(*args, paso=0.01)
    # diferencia es el máximo cambio absoluto entre pasos para todos los indicadores.
    diferencia = max(abs(fino[k]-grueso[k]) for k in fino)
    # args_ampliados aumenta solo M. ampliado usa el paso fino para aislar el efecto del corte.
    args_ampliados = (p["N"], p["M"] + 25, *args[2:])
    ampliado = prediccion_transitoria(*args_ampliados, paso=0.005)
    # diferencia_M mide cuánto cambian las predicciones al permitir 25 usuarios más en la órbita.
    diferencia_M = max(abs(fino[k]-ampliado[k]) for k in fino)
    if max(diferencia, diferencia_M) > 1e-6:
        raise ValueError(f"Predicción transitoria no convergió: paso={diferencia}, M={diferencia_M}")
    # Compara con corridas que también empiezan vacías y se observan desde el minuto cero.
    simulados = ejecutar_corridas(p["N"], p["lambda_llegada"], p["mu"], p["nu"],
                                 theta, p["T"], 0, p["corridas"], semilla)
    return comparar_resultados(ampliado, simulados, CLAVES_TRANSITORIAS), diferencia, diferencia_M


def repetir_transitorio(theta, semilla, resultados_iniciales, corridas=300):
    """Compara una nueva muestra independiente con la misma predicción teórica.

    Las semillas de esta muestra son distintas a las de las 30 corridas iniciales.
    Se mantienen ambos conjuntos separados porque el seguimiento se propuso al
    observar las diferencias iniciales y no debe reemplazar esos resultados.
    """
    p = parametros
    # teoricos recupera la predicción original por indicador. simulados resume una muestra nueva del mismo escenario.
    teoricos = {fila["clave"]: fila["teorico"] for fila in resultados_iniciales}
    simulados = ejecutar_corridas(
        p["N"], p["lambda_llegada"], p["mu"], p["nu"], theta, p["T"],
        0, corridas, semilla,
    )
    return comparar_resultados(teoricos, simulados, CLAVES_TRANSITORIAS)


# Construye una comparación por indicador para que la diferencia y la incertidumbre puedan leerse juntas.
def comparar_resultados(teoricos, simulados, claves=CLAVES_CTMC):
    # filas guardará los resultados en el orden de las claves solicitadas.
    filas = []
    for clave, etiqueta in claves:
        # teorico viene de la cadena y estadistica contiene el resumen de las corridas para esa misma magnitud.
        teorico = teoricos[clave]
        estadistica = simulados[clave]
        # media es la estimación simulada. error_abs conserva las unidades originales del indicador.
        media = estadistica["media"]
        error_abs = abs(media - teorico)
        # El error relativo no está definido cuando el valor teórico es cero.
        error_rel = 100 * error_abs / abs(teorico) if teorico else float("nan")
        # Guarda la media, los extremos del intervalo y si el valor teórico queda entre ellos.
        filas.append({
            "clave": clave,
            "indicador": etiqueta,
            "teorico": teorico,
            "simulado": media,
            "inferior": estadistica["inferior"],
            "superior": estadistica["superior"],
            "error_relativo": error_rel,
            "dentro_ic": estadistica["inferior"] <= teorico <= estadistica["superior"],
        })
    return filas


def evaluar_escenario(N, lambda_llegada, mu, nu, theta, semilla,
                      T=None, calentamiento=None, corridas=None):
    """Primero CTMC; después simulación independiente con la misma configuración."""
    # Usa los valores centrales del proyecto para el horizonte, el calentamiento y las corridas si no se especifican.
    T = parametros["T_estacionario"] if T is None else T
    calentamiento = parametros["T_calentamiento"] if calentamiento is None else calentamiento
    corridas = parametros["corridas"] if corridas is None else corridas
    # modelo contiene la distribución estacionaria, sus métricas y las comprobaciones de truncamiento.
    modelo = resolver_modelo(
        N, parametros["M"], lambda_llegada, mu, nu, theta, parametros["tolerancia"]
    )
    # La predicción y la muestra usan la misma duración efectiva de observación.
    teoricos = prediccion_operativa(modelo, lambda_llegada, mu, theta, T - calentamiento)
    # simulados resume las corridas mediante medias e intervalos por indicador.
    simulados = ejecutar_corridas(
        N, lambda_llegada, mu, nu, theta, T, calentamiento, corridas, semilla
    )
    return modelo, teoricos, simulados, comparar_resultados(teoricos, simulados)


def validar_un_servidor():
    """Valida la fórmula de clase de E[n] para un caso estable de un servidor."""
    # En este caso λ<μ, ν es positiva y θ=0, condiciones para aplicar la referencia de un servidor.
    N, lam, mu, nu, theta = 1, 0.8, 1.0, 0.5, 0.0
    # formula es E[n] según la ecuación 1 de los apuntes (pp. 8–9).
    formula = media_orbita_un_servidor(lam, mu, nu)
    _, teoricos, simulados, _ = evaluar_escenario(
        N, lam, mu, nu, theta, parametros["semilla"] + 10000
    )
    # Usa la fórmula de un servidor como referencia para la media simulada de la órbita.
    teoricos["media_orbita"] = formula
    return comparar_resultados(teoricos, simulados, [CLAVES_CTMC[0]])[0]


def experimentar_reintentos(base_sin, base_con):
    """Varía ν entre 0.1μ y 10μ para los dos casos exigidos."""
    # resultados mantiene una serie por escenario. indice permite asignar semillas distintas a cada valor de ν.
    resultados = {"Sin renuncia": [], "Con renuncia": []}
    for indice, nu in enumerate(parametros["valores_nu"]):
        # desplazamiento separa las semillas de ambos escenarios. base contiene el resultado ya calculado a la tasa nominal.
        for nombre, theta, base, desplazamiento in [
            ("Sin renuncia", 0.0, base_sin, 20000),
            ("Con renuncia", parametros["theta"], base_con, 30000),
        ]:
            # Reutiliza el escenario base si coincide la tasa. Para las demás tasas usa semillas propias.
            if math.isclose(nu, parametros["nu"]):
                modelo, teoricos, simulados, _ = base
            else:
                modelo, teoricos, simulados, _ = evaluar_escenario(
                    parametros["N"], parametros["lambda_llegada"], parametros["mu"],
                    nu, theta, parametros["semilla"] + desplazamiento + 100 * indice
                )
            # estadistica y valor_teorico son las dos estimaciones de E[n] que se comparan a esta tasa de reintento.
            estadistica = simulados["media_orbita"]
            valor_teorico = teoricos["media_orbita"]
            resultados[nombre].append({
                "nu": nu,
                "teorico": valor_teorico,
                "simulado": estadistica["media"],
                "inferior": estadistica["inferior"],
                "superior": estadistica["superior"],
                "margen": estadistica["margen"],
                "error_relativo": 100 * abs(estadistica["media"] - valor_teorico) / valor_teorico,
                "dentro_ic": estadistica["inferior"] <= valor_teorico <= estadistica["superior"],
                "M": modelo["M"],
                "prob_limite": modelo["prob_limite"],
            })
    return resultados


# El eje horizontal varía ν. El vertical mide el efecto sobre el número medio de usuarios en órbita.
def graficar_experimento_reintentos(resultados):
    fig, ax = plt.subplots(figsize=(9, 5.5))
    # estilos fija un color y un símbolo por caso para que coincidan la curva y sus mediciones.
    estilos = {"Sin renuncia": ("tab:blue", "o"), "Con renuncia": ("tab:orange", "s")}
    for nombre, datos in resultados.items():
        color, marcador = estilos[nombre]
        # nu y teorico forman la curva. simulado y margen dan la altura del punto y la longitud de su barra de error por lado.
        nu = [fila["nu"] for fila in datos]
        teorico = [fila["teorico"] for fila in datos]
        simulado = [fila["simulado"] for fila in datos]
        margen = [fila["margen"] for fila in datos]
        # La línea representa la predicción y las barras muestran el IC de la media simulada.
        ax.plot(nu, teorico, color=color, label=f"{nombre}: CTMC")
        ax.errorbar(nu, simulado, yerr=margen, fmt=marcador, color=color,
                    capsize=3, linestyle="none", label=f"{nombre}: simulación IC95%")
    ax.set_xscale("log")
    ax.set(xlabel="Tasa de reintento ν (min⁻¹)",
           ylabel="Usuarios medios en órbita",
           title="Efecto de la tasa de reintento")
    ax.grid(True, which="both", alpha=.35)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


# La comparación estacionaria usa un panel por indicador y dos posiciones por panel, una por escenario.
def graficar_comparacion_estacionaria(base_sin, base_con):
    fig, ejes = plt.subplots(2, 2, figsize=(10, 7))
    # Dedica un panel a cada indicador y compara en él los dos escenarios de renuncia.
    for eje, (clave, etiqueta) in zip(ejes.flat, CLAVES_CTMC):
        for x, (nombre, base, color) in enumerate([
            ("Sin renuncia", base_sin, "tab:blue"),
            ("Con renuncia", base_con, "tab:orange"),
        ]):
            # Extrae los valores teóricos y simulados del escenario. Los guiones bajos omiten los demás resultados.
            _, teoricos, simulados, _ = base
            # estadistica contiene la media y el margen que se dibujarán para esta métrica.
            estadistica = simulados[clave]
            eje.scatter(x, teoricos[clave], marker="s", color="black",
                        label="CTMC" if x == 0 else None)
            eje.errorbar(x, estadistica["media"], yerr=estadistica["margen"],
                         fmt="o", color=color, capsize=4,
                         label="Simulación IC95%" if x == 0 else None)
        eje.set_xticks([0, 1], ["Sin renuncia", "Con renuncia"])
        eje.set_title(etiqueta)
        eje.grid(alpha=.3)
        eje.legend(fontsize=8)
    fig.suptitle(f"Validación estacionaria: teoría frente a {parametros['corridas']} corridas")
    fig.tight_layout()
    return fig


# Formatea una cantidad para el informe. Un valor indefinido, como el error relativo con referencia cero, requiere otra etiqueta.
def _numero(valor):
    # Muestra seis decimales para valores finitos y una etiqueta para los casos sin valor aplicable.
    return "No aplica" if not math.isfinite(valor) else f"{valor:.6f}"


def _tabla_html(filas):
    # lineas reúne encabezado, filas y cierre de la tabla antes de unirlos en un solo texto.
    lineas = [
        "<table><thead><tr><th>Indicador</th><th>Teórico</th><th>Simulado</th>",
        "<th>IC 95%</th><th>Error relativo</th><th>¿Teórico en IC?</th></tr></thead><tbody>",
    ]
    # Construye una fila de la tabla por indicador, con intervalo y error relativo.
    for fila in filas:
        # ic muestra los dos límites del intervalo. error añade el signo de porcentaje solo si hay un valor definido.
        ic = f"[{fila['inferior']:.6f}, {fila['superior']:.6f}]"
        error = _numero(fila["error_relativo"]) + "%" if math.isfinite(fila["error_relativo"]) else "No aplica"
        lineas.append(
            "<tr>"
            f"<td>{escape(fila['indicador'])}</td><td>{_numero(fila['teorico'])}</td>"
            f"<td>{_numero(fila['simulado'])}</td><td>{ic}</td><td>{error}</td>"
            f"<td>{'Sí' if fila['dentro_ic'] else 'No'}</td></tr>"
        )
    lineas.append("</tbody></table>")
    return "\n".join(lineas)


def _guardar_figura(figura, ruta):
    # Guarda el PNG para el informe y cierra la figura para liberar memoria.
    figura.savefig(ruta, dpi=180, bbox_inches="tight")
    plt.close(figura)


def _pruebas_basicas():
    # p da acceso a los parámetros comunes de las dos pruebas.
    p = parametros
    # Prueba una trayectoria por escenario y detiene los experimentos si falla alguna comprobación.
    for theta in (0.0, p["theta"]):
        # prueba conserva la trayectoria para comprobar también el orden del reloj y los límites de ocupación.
        prueba = simular_orbita(
            p["N"], p["lambda_llegada"], p["mu"], p["nu"], theta,
            p["T"], p["semilla"], registrar_historial=True
        )
        # validacion guarda un resultado verdadero o falso por comprobación.
        validacion = validar_simulacion(prueba, p["N"], p["T"], theta)
        if not all(validacion.values()):
            raise RuntimeError(f"Prueba de invariantes fallida: {validacion}")


def matriz_html(M_sin, M_con):
    """Envía solo entradas no nulas y muestra bloques de Q en el navegador."""
    p = parametros
    # casos guarda los estados y las filas de Q para que el lector pueda elegir el escenario en el HTML.
    casos = []
    for M, theta in ((M_sin, 0), (M_con, p["theta"])):
        # El orden de estados identifica tanto las filas de origen como las columnas de destino.
        Q, estados = construir_matriz_Q(p["N"], M, p["lambda_llegada"], p["mu"], p["nu"], theta)
        # Guarda solo las columnas con tasa distinta de cero. El visor reconstruye bloques de 12 por 12.
        filas = [{int(j): float(fila[j]) for j in np.flatnonzero(fila)} for fila in Q]
        casos.append({"estados": estados, "filas": filas})
    # El JavaScript de la plantilla lee caso, origen y destino. Con esos índices reconstruye solo el bloque visible.
    return """<h2>Matriz generadora Q</h2>
<p>Las filas indican el estado de origen (ocupados, órbita) y las columnas el destino.
Las tasas se expresan por minuto. Cada fila completa suma cero.</p>
<label>Caso <select id="caso"><option>Sin renuncia</option><option>Con renuncia</option></select></label>
<label>Filas <select id="origen"></select></label> <label>Columnas <select id="destino"></select></label>
<div class="tabla" id="matriz"></div><script type="application/json" id="datosQ">""" + json.dumps(casos, separators=(",", ":")) + """</script>
<script>
const casosQ = JSON.parse(document.getElementById('datosQ').textContent);
const caso = document.getElementById('caso'), origen = document.getElementById('origen'), destino = document.getElementById('destino');
function dibujarQ() {
  const {estados, filas} = casosQ[caso.selectedIndex];
  const r = Number(origen.value), c = Number(destino.value);
  const columnas = estados.slice(c, c+12);
  const encabezado = columnas.map(e => '<th>('+e+')</th>').join('');
  const cuerpo = estados.slice(r, r+12).map((e,i) => '<tr><th>('+e+')</th>'+
    columnas.map((_,j) => '<td>'+ Number((filas[r+i][c+j] || 0).toPrecision(8)) +'</td>').join('')+'</tr>').join('');
  document.getElementById('matriz').innerHTML = '<table><caption>Q de '+estados.length+' × '+estados.length+
    ' estados</caption><thead><tr><th>Origen / destino</th>'+encabezado+'</tr></thead><tbody>'+cuerpo+'</tbody></table>';
}
function elegirCaso() {
  const n = casosQ[caso.selectedIndex].estados.length;
  for (const selector of [origen, destino]) {
    selector.replaceChildren();
    for (let k=0; k<n; k+=12) selector.add(new Option((k+1)+'–'+Math.min(k+12,n), k));
  }
  dibujarQ();
}
caso.onchange=elegirCaso; origen.onchange=destino.onchange=dibujarQ; elegirCaso();
</script>"""


# El informe combina las muestras iniciales, sus repeticiones y las predicciones para que se pueda seguir cada comparación.
def crear_reporte(ruta, base_sin, base_con, un_servidor, reintentos, limites,
                  transitorio_sin, transitorio_con, repetidas,
                  transitorio_extra_sin=None, transitorio_extra_con=None):
    # Prepara la tabla que compara cada tasa de reintento con la predicción teórica.
    filas_reintentos = [
        "<table><thead><tr><th>Caso</th><th>ν</th><th>CTMC E[n]</th><th>Simulado</th>",
        "<th>IC 95%</th><th>Error relativo</th><th>¿Teórico en IC?</th></tr></thead><tbody>",
    ]
    for caso, datos in reintentos.items():
        for fila in datos:
            filas_reintentos.append(
                "<tr>"
                f"<td>{escape(caso)}</td><td>{fila['nu']:.3f}</td><td>{fila['teorico']:.6f}</td>"
                f"<td>{fila['simulado']:.6f}</td>"
                f"<td>[{fila['inferior']:.6f}, {fila['superior']:.6f}]</td>"
                f"<td>{fila['error_relativo']:.3f}%</td>"
                f"<td>{'Sí' if fila['dentro_ic'] else 'No'}</td></tr>"
            )
    filas_reintentos.append("</tbody></table>")
    # Identifica los puntos fuera del IC y cuenta los aciertos de las comparaciones principales.
    fuera = [
        f"{caso}, ν={fila['nu']:.3f}"
        for caso, datos in reintentos.items()
        for fila in datos if not fila["dentro_ic"]
    ]
    # principales une las comparaciones de los dos escenarios. dentro cuenta cuántas incluyen la teoría en su IC.
    principales = base_sin[3] + base_con[3]
    dentro = sum(fila["dentro_ic"] for fila in principales)
    # explicacion convierte el recuento de intervalos en un texto que se actualiza con cada ejecución.
    explicacion = (
        f"En los dos casos, {dentro} de {len(principales)} comparaciones principales "
        "tienen el valor teórico dentro de su IC95%. "
        "En el barrido de reintentos, las comparaciones fuera del IC fueron: "
        + (", ".join(fuera) if fuera else "ninguna")
        + ". Esto puede ocurrir por variabilidad de Monte Carlo: el procedimiento "
        "de IC95% busca cubrir el valor verdadero en el 95% de repeticiones, "
        "bajo sus supuestos. Al realizar muchas comparaciones, algunas pueden "
        "quedar fuera por azar; además, varios indicadores están correlacionados. "
        "Se incluyen repeticiones independientes de esos puntos; un IC que excluye "
        "el valor teórico no demuestra por sí solo un error del modelo."
    )
    # Presenta las repeticiones por separado para que se puedan consultar junto con la muestra inicial.
    # filas_extra reúne los seguimientos con su escenario y ν para distinguirlos en la tabla.
    filas_extra = []
    for caso, nu, fila in repetidas:
        filas_extra.append({**fila, "indicador": f"{caso}, ν={nu:g}"})
    # seguimiento_transitorio contiene el texto que corresponde según haya o no una muestra adicional.
    seguimiento_transitorio = "<p>El seguimiento transitorio independiente no se incluyó en esta ejecución.</p>"
    if transitorio_extra_sin is not None and transitorio_extra_con is not None:
        seguimiento_transitorio = f"""<h3>Seguimiento independiente: 300 corridas adicionales por caso</h3>
<p>Después de observar las diferencias de la primera muestra, se ejecutó un seguimiento con 300 semillas nuevas por caso: sin renuncia desde {parametros['semilla'] + 90000} hasta {parametros['semilla'] + 90299}, y con renuncia desde {parametros['semilla'] + 91000} hasta {parametros['semilla'] + 91299}. Se usan la misma duración y el mismo estado inicial vacío. Esta comparación exploratoria se muestra por separado: no sustituye ni invalida las {parametros['corridas']} corridas originales.</p>
<h3>Seguimiento sin renuncia</h3><div class="tabla">{_tabla_html(transitorio_extra_sin)}</div>
<h3>Seguimiento con renuncia</h3><div class="tabla">{_tabla_html(transitorio_extra_con)}</div>"""
    # Reúne tablas, explicaciones y referencias a las cinco figuras en el HTML del punto 2.
    html = f"""<!doctype html>
<html lang="es"><head><meta charset="utf-8"><title>Punto 2 - Sistema con órbita</title>
<style>
body {{ font-family:Arial,sans-serif; color:#182434; line-height:1.45; margin:32px auto; max-width:1280px; padding:0 24px; }}
h1,h2,h3 {{ color:#123d68; }} h2 {{ margin-top:38px; border-bottom:2px solid #dbe6f1; padding-bottom:6px; }}
table {{ border-collapse:collapse; width:100%; font-size:13px; margin:14px 0 24px; }}
th {{ background:#123d68; color:#fff; }} th,td {{ border:1px solid #cfdae5; padding:7px; text-align:right; }}
th:first-child,td:first-child {{ text-align:left; }} tr:nth-child(even) {{ background:#f4f8fb; }}
.tabla {{ overflow-x:auto; }} .nota {{ background:#eef5fb; border-left:4px solid #2469a0; padding:12px 16px; }}
.figuras {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(360px,1fr)); gap:18px; }}
img {{ width:100%; height:auto; border:1px solid #d6e0e8; }} @media print {{ body {{ max-width:none; }} }}
</style></head><body>
<h1>Punto 2 - Sistema con órbita</h1>
<p>Resultados reproducibles para los dos casos: sin renuncia y con renuncia exponencial.</p>
<h2>Desarrollo breve</h2>
<p>El estado de la CTMC es (i, n): i servidores ocupados y n usuarios en la órbita. Se usan las tasas de clase: llegada λ, terminación iμ, reintento exitoso nν cuando i&lt;N y renuncia nθ. Un reintento con todos los servidores ocupados no cambia el estado.</p>
<p>Se resuelve πQ=0 con suma de probabilidades igual a uno. Se comprueban la probabilidad de frontera y la convergencia de indicadores al aumentar M. Las comparaciones estacionarias usan {parametros['corridas']} corridas de {parametros['T_estacionario']} min, con {parametros['T_calentamiento']} min de calentamiento e IC95% de Student (cuantil aproximado para más de 30 corridas).</p>
<p>Para un servidor y sin renuncia se usa literalmente la ecuación 1 de clase: Lq=ρ²(1+μ/ν)/(1−ρ), con ρ=λ/μ. Para ν→∞ se construyen las probabilidades con las ecuaciones de balance πk=π(k−1)λ/tasa_salida(k); para ν→0 con renuncia se usa Erlang-B mediante la recurrencia vista en clase.</p>
{matriz_html(base_sin[0]['M'], base_con[0]['M'])}
<h2>Resultados transitorios: sistema inicialmente vacío</h2>
<p>Estas tablas corresponden a {parametros['T']} minutos, sin calentamiento. Las predicciones se obtienen resolviendo las ecuaciones transitorias con RK4; se comparan dos tamaños de paso y dos truncamientos. Los tiempos medios de usuarios que ya salieron no se comparan aquí, porque hay usuarios que siguen en el sistema al terminar.</p>
<h3>Sin renuncia</h3><div class="tabla">{_tabla_html(transitorio_sin[0])}</div>
<p>Diferencia máxima al reducir el paso: {transitorio_sin[1]:.3e}; al ampliar M: {transitorio_sin[2]:.3e}.</p>
<h3>Con renuncia</h3><div class="tabla">{_tabla_html(transitorio_con[0])}</div>
<p>Diferencia máxima al reducir el paso: {transitorio_con[1]:.3e}; al ampliar M: {transitorio_con[2]:.3e}.</p>
{seguimiento_transitorio}
<p>Las corridas son las unidades de muestreo del intervalo t. Algunos indicadores expresan la misma cantidad en otra escala y no son pruebas independientes; el resultado de un IC aislado no demuestra que el modelo sea correcto o incorrecto. Los límites del intervalo son estimaciones, no una garantía para esta muestra concreta.</p>
<p>Cuando el valor teórico es cero, el error relativo no está definido y se presenta como «No aplica»; puede evaluarse en su lugar la diferencia absoluta.</p>
<h2>Validación CTMC</h2>
<p>La fracción de renuncias en el caso sin renuncia es cero por construcción; su coincidencia con el valor teórico no constituye una prueba estadística independiente. Los demás indicadores pueden estar correlacionados.</p>
<h3>Sin renuncia</h3><div class="tabla">{_tabla_html(base_sin[3])}</div>
<p>Truncación: M={base_sin[0]['M']}, comparado con M={base_sin[0]['M_comparado']}; P(n=M)={base_sin[0]['prob_limite']:.3e}; error de equilibrio={base_sin[0]['error_equilibrio']:.3e}; diferencia máxima de indicadores={max(base_sin[0]['diferencias_truncamiento'].values()):.3e}.</p>
<h3>Con renuncia</h3><div class="tabla">{_tabla_html(base_con[3])}</div>
<p>Truncación: M={base_con[0]['M']}, comparado con M={base_con[0]['M_comparado']}; P(n=M)={base_con[0]['prob_limite']:.3e}; error de equilibrio={base_con[0]['error_equilibrio']:.3e}; diferencia máxima de indicadores={max(base_con[0]['diferencias_truncamiento'].values()):.3e}.</p>
<h2>Métricas solicitadas</h2>
<p>Los conteos y las duraciones corresponden a la ventana estacionaria de {parametros['T_estacionario'] - parametros['T_calentamiento']} min. El valor final de la órbita se compara con su media estacionaria.</p>
<h3>Sin renuncia</h3><div class="tabla">{_tabla_html(comparar_resultados(base_sin[1], base_sin[2], CLAVES_OPERATIVAS))}</div>
<h3>Con renuncia</h3><div class="tabla">{_tabla_html(comparar_resultados(base_con[1], base_con[2], CLAVES_OPERATIVAS))}</div>
<h2>Validación de un servidor</h2>
<p>Caso estable de clase: λ=0.8, μ=1 y ν=0.5, sin renuncia.</p>
<div class="tabla">{_tabla_html([un_servidor])}</div>
<h2>Efecto de los reintentos</h2><div class="tabla">{''.join(filas_reintentos)}</div>
<p class="nota">{escape(explicacion)}</p>
<h3>Repetición independiente de puntos fuera del intervalo</h3>
<p>Se repiten únicamente los puntos fuera del IC con {parametros['corridas']} semillas nuevas, sin descartar el resultado inicial. Estos intervalos no se combinan con los originales.</p>
<div class="tabla">{_tabla_html(filas_extra) if filas_extra else '<p>No hubo puntos fuera del intervalo en esta ejecución.</p>'}</div>
<h3>Interpretación de los límites de la tasa de reintento</h3>
<p>Sea A=λ/μ y B(N,A) la probabilidad de bloqueo de Erlang-B. Al tender ν a cero, los reintentos se vuelven muy infrecuentes. Si θ&gt;0, los servidores se aproximan a Erlang-B y las llegadas a la órbita ocurren a tasa λB(N,A); el balance de la órbita da θE[n]→λB(N,A), de modo que E[n]→λB(N,A)/θ. Si θ=0, hay entradas a la órbita y su salida se hace cada vez más lenta: para λ&gt;0 y carga estable λ&lt;Nμ, E[n] crece sin límite al tomar ν→0. El caso exactamente ν=0 sin renuncia no tiene régimen estacionario de órbita en estas condiciones.</p>
<p>Cuando ν→∞, un servidor libre es tomado casi inmediatamente por un usuario que espera en órbita: el comportamiento límite es el de una cola M/M/N. Sin renuncia se obtiene Erlang-C, siempre que λ&lt;Nμ; con renuncia exponencial individual se obtiene Erlang-A. Para el número total k, la tasa de salida límite es min(k,N)μ + max(0,k−N)θ; las probabilidades se obtienen recursivamente con πₖ=πₖ₋₁λ/tasa_salida(k) y su normalización. Se suma max(0,k−N)πₖ para calcular la media de la cola. Los límites son aproximaciones matemáticas; ninguna tasa finita de la tabla es literalmente infinita o cero.</p>
<p>Límites: ν→0 con renuncia E[n]={limites['nu_cero_con_renuncia']:.6f}; ν→∞ sin renuncia E[cola]={limites['nu_infinito_sin_renuncia']:.6f}; ν→∞ con renuncia E[cola]={limites['nu_infinito_con_renuncia']:.6f}.</p>
<h2>Figuras</h2><div class="figuras">
<img src="ctmc_orbita.png" alt="CTMC del sistema con órbita">
<img src="validacion_ctmc.png" alt="Validación CTMC">
<img src="efecto_reintentos.png" alt="Efecto de reintentos">
<img src="trayectoria_sin_renuncia.png" alt="Trayectoria sin renuncia">
<img src="trayectoria_con_renuncia.png" alt="Trayectoria con renuncia">
</div></body></html>"""
    ruta.write_text(html, encoding="utf-8")


def ejecutar_experimentos(carpeta_resultados=None):
    """Ejecuta el Punto 2 completo y deja un reporte y las gráficas reproducibles."""
    # p reúne los parámetros. carpeta indica dónde se escribirán los resultados de esta ejecución.
    p = parametros
    carpeta = Path(carpeta_resultados) if carpeta_resultados is not None else (
        Path(__file__).with_name("Resultados") / "Punto_2"
    )
    carpeta.mkdir(parents=True, exist_ok=True)
    _pruebas_basicas()

    # Calcula los dos escenarios estacionarios usando grupos de semillas diferentes.
    # base_sin contiene modelo, predicciones, estadísticas y comparación para θ=0. base_con conserva lo mismo con renuncia.
    base_sin = evaluar_escenario(
        p["N"], p["lambda_llegada"], p["mu"], p["nu"], 0.0, p["semilla"]
    )
    base_con = evaluar_escenario(
        p["N"], p["lambda_llegada"], p["mu"], p["nu"], p["theta"],
        p["semilla"] + p["corridas"]
    )
    # Mide también el arranque desde vacío y repítelo con una muestra adicional por escenario.
    # transitorio_sin y transitorio_con guardan la muestra inicial y los errores al variar el paso y el corte.
    transitorio_sin = evaluar_transitorio(0.0, p["semilla"] + 40000)
    transitorio_con = evaluar_transitorio(p["theta"], p["semilla"] + 50000)
    # transitorio_extra_sin y transitorio_extra_con guardan las comparaciones de seguimiento con otras semillas.
    transitorio_extra_sin = repetir_transitorio(0.0, p["semilla"] + 90000, transitorio_sin[0])
    transitorio_extra_con = repetir_transitorio(p["theta"], p["semilla"] + 91000, transitorio_con[0])
    # un_servidor guarda la prueba contra la fórmula de clase. reintentos reúne los resultados del barrido de ν.
    un_servidor = validar_un_servidor()
    reintentos = experimentar_reintentos(base_sin, base_con)
    # repetidas queda vacía hasta encontrar un punto que requiera seguimiento.
    repetidas = []
    # Repite con semillas nuevas los puntos del barrido cuyo intervalo dejó fuera el valor teórico.
    for j, (caso, datos) in enumerate(reintentos.items()):
        for indice, dato in enumerate(datos):
            if dato["dentro_ic"]:
                continue
            # Recupera θ según el escenario para repetir exactamente sus condiciones con otras semillas.
            theta = 0.0 if caso == "Sin renuncia" else p["theta"]
            simulados = ejecutar_corridas(p["N"], p["lambda_llegada"], p["mu"],
                dato["nu"], theta, p["T_estacionario"], p["T_calentamiento"],
                p["corridas"], p["semilla"] + 100000 + 10000*j + 100*indice)
            # fila conserva la nueva comparación de E[n] para identificarla por escenario y ν.
            fila = comparar_resultados({"media_orbita": dato["teorico"]}, simulados,
                                       [CLAVES_CTMC[0]])[0]
            repetidas.append((caso, dato["nu"], fila))
    # limites reúne las referencias teóricas para reintentos muy lentos y muy rápidos.
    limites = calcular_limites(p["N"], p["lambda_llegada"], p["mu"], p["theta"])

    _guardar_figura(
        graficar_CTMC(p["N"], p["lambda_llegada"], p["mu"], p["nu"], p["theta"]),
        carpeta / "ctmc_orbita.png"
    )
    # Genera una trayectoria corta por escenario para ilustrar la evolución de servidores y órbita.
    for nombre, theta, semilla in [
        ("trayectoria_sin_renuncia.png", 0.0, p["semilla"]),
        ("trayectoria_con_renuncia.png", p["theta"], p["semilla"] + 1),
    ]:
        # corrida guarda una trayectoria con historial para dibujarla, en lugar de una media entre corridas.
        corrida = simular_orbita(
            p["N"], p["lambda_llegada"], p["mu"], p["nu"], theta, p["T"], semilla
        )
        _guardar_figura(
            graficar_simulacion(corrida, p["N"], nombre.replace("_", " ").replace(".png", "")),
            carpeta / nombre
        )
    _guardar_figura(
        graficar_comparacion_estacionaria(base_sin, base_con),
        carpeta / "validacion_ctmc.png"
    )
    _guardar_figura(
        graficar_experimento_reintentos(reintentos),
        carpeta / "efecto_reintentos.png"
    )
    # Escribe el informe en la misma carpeta que las figuras que referencia.
    crear_reporte(
        carpeta / "reporte_punto_2.html",
        base_sin, base_con, un_servidor, reintentos, limites,
        transitorio_sin, transitorio_con, repetidas,
        transitorio_extra_sin, transitorio_extra_con
    )

    # Exporta las comparaciones principales al CSV para poder consultar los valores por separado.
    with (carpeta / "resumen_validacion.csv").open("w", encoding="utf-8", newline="") as archivo:
        # escritor vuelca al CSV los mismos valores de validación usados en las tablas principales.
        escritor = csv.writer(archivo)
        escritor.writerow(["caso", "indicador", "teorico", "simulado", "ic95_inf", "ic95_sup",
                           "error_relativo_pct", "teorico_en_ic"])
        for caso, base in [("sin_renuncia", base_sin), ("con_renuncia", base_con)]:
            for fila in base[3]:
                escritor.writerow([
                    caso, fila["clave"], fila["teorico"], fila["simulado"],
                    fila["inferior"], fila["superior"], fila["error_relativo"],
                    fila["dentro_ic"],
                ])
    return {
        "sin_renuncia": base_sin,
        "con_renuncia": base_con,
        "un_servidor": un_servidor,
        "reintentos": reintentos,
        "transitorio_inicial_sin": transitorio_sin,
        "transitorio_inicial_con": transitorio_con,
        "transitorio_extra_sin": transitorio_extra_sin,
        "transitorio_extra_con": transitorio_extra_con,
        "carpeta": carpeta,
    }


if __name__ == "__main__":
    ejecutar_experimentos()
