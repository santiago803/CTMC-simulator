"""Experimentos reproducibles y reporte breve del Punto 2."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from html import escape

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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


parametros = Parametros_ini()
T_CRITICO_95_N30 = 2.045229642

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
CLAVES_CTMC = [
    ("media_orbita", "Usuarios medios en órbita"),
    ("prob_ocupacion", "Probabilidad de ocupación completa"),
    ("fraccion_renuncia", "Fracción de renuncias"),
    ("trafico_cursado", "Tráfico cursado (E)"),
]
CLAVES_TRANSITORIAS = [
    (clave, etiqueta) for clave, etiqueta in CLAVES_OPERATIVAS
    if clave in {"generados", "cursados", "enviados_orbita", "renunciados",
                 "servicios_terminados", "trafico_ofrecido", "trafico_cursado",
                 "usuarios_orbita", "media_orbita", "prob_ocupacion",
                 "tiempo_ocupacion_completa", "duracion_total_atenciones"}
]


def calcular_intervalo(datos, confianza=0.95):
    """IC de Student para 30 o más corridas independientes."""
    valores = np.asarray(datos, dtype=float)
    n = len(valores)
    if n < 30:
        raise ValueError("El enunciado exige al menos 30 corridas independientes.")
    if confianza != 0.95:
        raise ValueError("Este reporte está configurado para IC del 95%.")
    # Aproximación de Cornish-Fisher al cuantil t de Student (n >= 30).
    z, gl = 1.959963984540054, n - 1
    t_critico = T_CRITICO_95_N30 if n == 30 else (
        z + (z**3 + z)/(4*gl)
        + (5*z**5 + 16*z**3 + 3*z)/(96*gl**2)
        + (3*z**7 + 19*z**5 + 17*z**3 - 15*z)/(384*gl**3)
        + (79*z**9 + 776*z**7 + 1482*z**5 - 1920*z**3 - 945*z)/(92160*gl**4)
    )
    media = float(valores.mean())
    margen = float(t_critico * valores.std(ddof=1) / math.sqrt(n))
    return {
        "n": n,
        "media": media,
        "desviacion": float(valores.std(ddof=1)),
        "margen": margen,
        "inferior": media - margen,
        "superior": media + margen,
    }


def medir_estacionario(resultado, N, calentamiento):
    """Compatibilidad con la interfaz anterior: devuelve la ventana observada."""
    return resultado["observacion"]


def ejecutar_corridas(N, lambda_llegada, mu, nu, theta, T, calentamiento,
                      corridas, semilla):
    """Corre semillas consecutivas e independientes y calcula IC95% por métrica."""
    muestras = {clave: [] for clave, _ in CLAVES_OPERATIVAS}
    for k in range(corridas):
        resultado = simular_orbita(
            N, lambda_llegada, mu, nu, theta, T, semilla + k,
            calentamiento=calentamiento, registrar_historial=False
        )
        validacion = validar_simulacion(resultado, N, T, theta)
        if not all(validacion.values()):
            raise RuntimeError(f"Falló la validación de la corrida {k + 1}: {validacion}")
        for clave in muestras:
            muestras[clave].append(resultado["observacion"][clave])
    return {clave: calcular_intervalo(datos) for clave, datos in muestras.items()}


def prediccion_operativa(modelo, lambda_llegada, mu, theta, duracion):
    """Predicciones estacionarias derivadas de pi antes de ejecutar el simulador."""
    L_n = modelo["media_orbita"]
    L_s = modelo["ocupados_medios"]
    p_lleno = modelo["prob_ocupacion"]
    tasa_cursada = mu * L_s
    return {
        "generados": lambda_llegada * duracion,
        "cursados": tasa_cursada * duracion,
        "enviados_orbita": lambda_llegada * p_lleno * duracion,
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
        "tiempo_ocupacion_completa": p_lleno * duracion,
        "duracion_total_atenciones": L_s * duracion,
    }


def prediccion_transitoria(N, M, lam, mu, nu, theta, duracion, paso=0.01):
    """Integra probabilidades y áreas desde (0,0), por Runge-Kutta de orden 4."""
    # Cada fila representa n usuarios en órbita; cada columna, i ocupados.
    n = np.arange(M + 1, dtype=float)[:, None]
    i = np.arange(N + 1, dtype=float)[None, :]
    p = np.zeros((M + 1, N + 1)); p[0, 0] = 1.0
    areas = np.zeros(5)  # órbita, ocupados, llenos, inicios, abandonos
    max_tasa = lam + N * mu + M * (nu + theta)
    pasos = math.ceil(duracion / min(paso, 2.0 / max_tasa))
    dt = duracion / pasos

    def derivada(x):
        dx = np.zeros_like(x)
        llegadas_libres = lam * x[:, :-1]
        dx[:, :-1] -= llegadas_libres; dx[:, 1:] += llegadas_libres
        bloqueadas = lam * x[:-1, -1]
        dx[:-1, -1] -= bloqueadas; dx[1:, -1] += bloqueadas
        servicios = x[:, 1:] * (i[:, 1:] * mu)
        dx[:, 1:] -= servicios; dx[:, :-1] += servicios
        reintentos = x[1:, :-1] * (n[1:, :] * nu)
        dx[1:, :-1] -= reintentos; dx[:-1, 1:] += reintentos
        renuncias = x[1:, :] * (n[1:, :] * theta)
        dx[1:, :] -= renuncias; dx[:-1, :] += renuncias
        llenos = x[:, -1].sum()
        recompensas = np.array([(x*n).sum(), (x*i).sum(), llenos,
                                 lam*(1-llenos) + reintentos.sum(), renuncias.sum()])
        return dx, recompensas

    for _ in range(pasos):
        k1, a1 = derivada(p)
        k2, a2 = derivada(p + dt*k1/2)
        k3, a3 = derivada(p + dt*k2/2)
        k4, a4 = derivada(p + dt*k3)
        p += dt*(k1 + 2*k2 + 2*k3 + k4)/6
        areas += dt*(a1 + 2*a2 + 2*a3 + a4)/6
    if abs(p.sum()-1) > 1e-8 or p.min() < -1e-9 or p[-1, :].sum() > 1e-8:
        raise ValueError("Predicción transitoria: revisar paso o truncamiento.")
    orbita, ocupados, llenos, inicios, renuncias = areas
    return {
        "generados": lam*duracion, "cursados": inicios,
        "enviados_orbita": lam*llenos, "renunciados": renuncias,
        "servicios_terminados": mu*ocupados, "trafico_ofrecido": lam/mu,
        "trafico_cursado": ocupados/duracion, "usuarios_orbita": float((p*n).sum()),
        "media_orbita": orbita/duracion, "prob_ocupacion": llenos/duracion,
        "tiempo_ocupacion_completa": llenos, "duracion_total_atenciones": ocupados,
    }


def evaluar_transitorio(theta, semilla):
    p = parametros
    args = (p["N"], p["M"], p["lambda_llegada"], p["mu"], p["nu"], theta, p["T"])
    fino = prediccion_transitoria(*args, paso=0.005)
    grueso = prediccion_transitoria(*args, paso=0.01)
    diferencia = max(abs(fino[k]-grueso[k]) for k in fino)
    args_ampliados = (p["N"], p["M"] + 25, *args[2:])
    ampliado = prediccion_transitoria(*args_ampliados, paso=0.005)
    diferencia_M = max(abs(fino[k]-ampliado[k]) for k in fino)
    if max(diferencia, diferencia_M) > 1e-6:
        raise ValueError(f"Predicción transitoria no convergió: paso={diferencia}, M={diferencia_M}")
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
    teoricos = {fila["clave"]: fila["teorico"] for fila in resultados_iniciales}
    simulados = ejecutar_corridas(
        p["N"], p["lambda_llegada"], p["mu"], p["nu"], theta, p["T"],
        0, corridas, semilla,
    )
    return comparar_resultados(teoricos, simulados, CLAVES_TRANSITORIAS)


def comparar_resultados(teoricos, simulados, claves=CLAVES_CTMC):
    filas = []
    for clave, etiqueta in claves:
        teorico = teoricos[clave]
        estadistica = simulados[clave]
        media = estadistica["media"]
        error_abs = abs(media - teorico)
        # El error relativo no está definido cuando el valor teórico es cero.
        error_rel = 100 * error_abs / abs(teorico) if teorico else float("nan")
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
    T = parametros["T_estacionario"] if T is None else T
    calentamiento = parametros["T_calentamiento"] if calentamiento is None else calentamiento
    corridas = parametros["corridas"] if corridas is None else corridas
    modelo = resolver_modelo(
        N, parametros["M"], lambda_llegada, mu, nu, theta, parametros["tolerancia"]
    )
    teoricos = prediccion_operativa(modelo, lambda_llegada, mu, theta, T - calentamiento)
    simulados = ejecutar_corridas(
        N, lambda_llegada, mu, nu, theta, T, calentamiento, corridas, semilla
    )
    return modelo, teoricos, simulados, comparar_resultados(teoricos, simulados)


def validar_un_servidor():
    """Valida la fórmula de clase de E[n] para un caso estable de un servidor."""
    N, lam, mu, nu, theta = 1, 0.8, 1.0, 0.5, 0.0
    formula = media_orbita_un_servidor(lam, mu, nu)
    _, teoricos, simulados, _ = evaluar_escenario(
        N, lam, mu, nu, theta, parametros["semilla"] + 10000
    )
    teoricos["media_orbita"] = formula
    return comparar_resultados(teoricos, simulados, [CLAVES_CTMC[0]])[0]


def experimentar_reintentos(base_sin, base_con):
    """Varía ν entre 0.1μ y 10μ para los dos casos exigidos."""
    resultados = {"Sin renuncia": [], "Con renuncia": []}
    for indice, nu in enumerate(parametros["valores_nu"]):
        for nombre, theta, base, desplazamiento in [
            ("Sin renuncia", 0.0, base_sin, 20000),
            ("Con renuncia", parametros["theta"], base_con, 30000),
        ]:
            if math.isclose(nu, parametros["nu"]):
                modelo, teoricos, simulados, _ = base
            else:
                modelo, teoricos, simulados, _ = evaluar_escenario(
                    parametros["N"], parametros["lambda_llegada"], parametros["mu"],
                    nu, theta, parametros["semilla"] + desplazamiento + 100 * indice
                )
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


def graficar_experimento_reintentos(resultados):
    fig, ax = plt.subplots(figsize=(9, 5.5))
    estilos = {"Sin renuncia": ("tab:blue", "o"), "Con renuncia": ("tab:orange", "s")}
    for nombre, datos in resultados.items():
        color, marcador = estilos[nombre]
        nu = [fila["nu"] for fila in datos]
        teorico = [fila["teorico"] for fila in datos]
        simulado = [fila["simulado"] for fila in datos]
        margen = [fila["margen"] for fila in datos]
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


def graficar_comparacion_estacionaria(base_sin, base_con):
    fig, ejes = plt.subplots(2, 2, figsize=(10, 7))
    for eje, (clave, etiqueta) in zip(ejes.flat, CLAVES_CTMC):
        for x, (nombre, base, color) in enumerate([
            ("Sin renuncia", base_sin, "tab:blue"),
            ("Con renuncia", base_con, "tab:orange"),
        ]):
            _, teoricos, simulados, _ = base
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


def _numero(valor):
    return "No aplica" if not math.isfinite(valor) else f"{valor:.6f}"


def _tabla_html(filas):
    lineas = [
        "<table><thead><tr><th>Indicador</th><th>Teórico</th><th>Simulado</th>",
        "<th>IC 95%</th><th>Error relativo</th><th>¿Teórico en IC?</th></tr></thead><tbody>",
    ]
    for fila in filas:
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
    figura.savefig(ruta, dpi=180, bbox_inches="tight")
    plt.close(figura)


def _pruebas_basicas():
    p = parametros
    for theta in (0.0, p["theta"]):
        prueba = simular_orbita(
            p["N"], p["lambda_llegada"], p["mu"], p["nu"], theta,
            p["T"], p["semilla"], registrar_historial=True
        )
        validacion = validar_simulacion(prueba, p["N"], p["T"], theta)
        if not all(validacion.values()):
            raise RuntimeError(f"Prueba de invariantes fallida: {validacion}")


def matriz_html(M_sin, M_con):
    """Envía solo entradas no nulas y muestra bloques de Q en el navegador."""
    p = parametros
    casos = []
    for M, theta in ((M_sin, 0), (M_con, p["theta"])):
        Q, estados = construir_matriz_Q(p["N"], M, p["lambda_llegada"], p["mu"], p["nu"], theta)
        filas = [{int(j): float(fila[j]) for j in np.flatnonzero(fila)} for fila in Q]
        casos.append({"estados": estados, "filas": filas})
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


def crear_reporte(ruta, base_sin, base_con, un_servidor, reintentos, limites,
                  transitorio_sin, transitorio_con, repetidas,
                  transitorio_extra_sin=None, transitorio_extra_con=None):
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
    fuera = [
        f"{caso}, ν={fila['nu']:.3f}"
        for caso, datos in reintentos.items()
        for fila in datos if not fila["dentro_ic"]
    ]
    principales = base_sin[3] + base_con[3]
    dentro = sum(fila["dentro_ic"] for fila in principales)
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
    filas_extra = []
    for caso, nu, fila in repetidas:
        filas_extra.append({**fila, "indicador": f"{caso}, ν={nu:g}"})
    seguimiento_transitorio = "<p>El seguimiento transitorio independiente no se incluyó en esta ejecución.</p>"
    if transitorio_extra_sin is not None and transitorio_extra_con is not None:
        seguimiento_transitorio = f"""<h3>Seguimiento independiente: 300 corridas adicionales por caso</h3>
<p>Después de observar las diferencias de la primera muestra, se ejecutó un seguimiento con 300 semillas nuevas por caso: sin renuncia desde {parametros['semilla'] + 90000} hasta {parametros['semilla'] + 90299}, y con renuncia desde {parametros['semilla'] + 91000} hasta {parametros['semilla'] + 91299}. Se usan la misma duración y el mismo estado inicial vacío. Esta comparación exploratoria se muestra por separado: no sustituye ni invalida las {parametros['corridas']} corridas originales.</p>
<h3>Seguimiento sin renuncia</h3><div class="tabla">{_tabla_html(transitorio_extra_sin)}</div>
<h3>Seguimiento con renuncia</h3><div class="tabla">{_tabla_html(transitorio_extra_con)}</div>"""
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
    p = parametros
    carpeta = Path(carpeta_resultados) if carpeta_resultados is not None else (
        Path(__file__).with_name("Resultados") / "Punto_2"
    )
    carpeta.mkdir(parents=True, exist_ok=True)
    _pruebas_basicas()

    base_sin = evaluar_escenario(
        p["N"], p["lambda_llegada"], p["mu"], p["nu"], 0.0, p["semilla"]
    )
    base_con = evaluar_escenario(
        p["N"], p["lambda_llegada"], p["mu"], p["nu"], p["theta"],
        p["semilla"] + p["corridas"]
    )
    transitorio_sin = evaluar_transitorio(0.0, p["semilla"] + 40000)
    transitorio_con = evaluar_transitorio(p["theta"], p["semilla"] + 50000)
    transitorio_extra_sin = repetir_transitorio(0.0, p["semilla"] + 90000, transitorio_sin[0])
    transitorio_extra_con = repetir_transitorio(p["theta"], p["semilla"] + 91000, transitorio_con[0])
    un_servidor = validar_un_servidor()
    reintentos = experimentar_reintentos(base_sin, base_con)
    repetidas = []
    for j, (caso, datos) in enumerate(reintentos.items()):
        for indice, dato in enumerate(datos):
            if dato["dentro_ic"]:
                continue
            theta = 0.0 if caso == "Sin renuncia" else p["theta"]
            simulados = ejecutar_corridas(p["N"], p["lambda_llegada"], p["mu"],
                dato["nu"], theta, p["T_estacionario"], p["T_calentamiento"],
                p["corridas"], p["semilla"] + 100000 + 10000*j + 100*indice)
            fila = comparar_resultados({"media_orbita": dato["teorico"]}, simulados,
                                       [CLAVES_CTMC[0]])[0]
            repetidas.append((caso, dato["nu"], fila))
    limites = calcular_limites(p["N"], p["lambda_llegada"], p["mu"], p["theta"])

    _guardar_figura(
        graficar_CTMC(p["N"], p["lambda_llegada"], p["mu"], p["nu"], p["theta"]),
        carpeta / "ctmc_orbita.png"
    )
    for nombre, theta, semilla in [
        ("trayectoria_sin_renuncia.png", 0.0, p["semilla"]),
        ("trayectoria_con_renuncia.png", p["theta"], p["semilla"] + 1),
    ]:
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
    crear_reporte(
        carpeta / "reporte_punto_2.html",
        base_sin, base_con, un_servidor, reintentos, limites,
        transitorio_sin, transitorio_con, repetidas,
        transitorio_extra_sin, transitorio_extra_con
    )

    with (carpeta / "resumen_validacion.csv").open("w", encoding="utf-8", newline="") as archivo:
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
