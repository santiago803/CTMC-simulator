# Proyecto de Teoría de Teletráfico

Este proyecto estudia el comportamiento de sistemas de teletráfico mediante simulación de eventos discretos y cadenas de Markov de tiempo continuo (CTMC). Compara los resultados simulados con predicciones teóricas y presenta tablas y gráficas en dos informes HTML.

- **Punto 1:** sistemas sin cola y con cola, modelos de Erlang, validación estadística, experimentos y dimensionamiento.
- **Punto 2:** sistema con órbita y reintentos, con y sin renuncia, y comparación con su modelo CTMC.

## Requisitos

Se necesita Python 3 y las librerías NumPy, Pandas, SciPy y Matplotlib. Para instalarlas, abre una terminal y ejecuta:

```bash
python -m pip install numpy pandas scipy matplotlib
```

Los demás módulos utilizados forman parte de la biblioteca estándar de Python.

## Ejecución

Desde la carpeta del proyecto, ejecuta:

```bash
python CTMC.py
```

El programa realiza los experimentos de ambos puntos. Puede tardar varios minutos y no muestra las tablas de resultados en la consola. Al terminar, crea o actualiza la carpeta `Resultados` con dos informes independientes:

```text
Resultados/
├── Punto_1/
│   └── reporte_punto_1.html
└── Punto_2/
    └── reporte_punto_2.html
```

Abre cada archivo HTML en un navegador. Las gráficas se guardan junto a su informe, por lo que es importante conservarlas en la misma carpeta. El punto 2 también genera un CSV con el resumen de sus comparaciones principales. Al volver a ejecutar el programa, los resultados generados se actualizan; guarda una copia si deseas conservar una ejecución anterior.

Si solo deseas ejecutar el punto 2, puedes usar `python experimentos_orbita.py`.

## Cómo leer los resultados

Cada informe reúne predicciones teóricas, resultados simulados, intervalos de confianza y gráficas. Las simulaciones de **60 minutos** comienzan con el sistema vacío y describen su comportamiento inicial. Las validaciones **estacionarias** utilizan corridas más largas y descartan un período inicial de calentamiento; por eso no deben interpretarse como la misma situación.

Las tablas permiten comparar los valores teóricos con las medias simuladas y sus intervalos de confianza. Que un valor quede fuera de un intervalo no demuestra por sí solo que el modelo sea incorrecto; las diferencias y las repeticiones deben analizarse en contexto. Las gráficas de trayectoria muestran ejemplos individuales, no el comportamiento de todas las corridas.

## Archivos Python

- **`CTMC.py`:** ejecuta el punto 1 y llama a los experimentos del punto 2; genera los dos informes.
- **`Funciones.py`:** reúne los parámetros compartidos, los simuladores y las funciones de apoyo para los experimentos del punto 1.
- **`modelo_teorico_orbita.py`:** construye y resuelve la CTMC del sistema con órbita y calcula sus indicadores teóricos.
- **`simulador_orbita.py`:** simula los eventos del sistema con órbita y verifica sus resultados.
- **`experimentos_orbita.py`:** ejecuta las corridas del punto 2, compara teoría y simulación y genera sus tablas, gráficas e informe.
