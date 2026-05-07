"""
Script para entrenar gaussianas 2D sobre una imagen real.

Este script carga una imagen objetivo, entrena un conjunto fijo de gaussianas
sin densificacion y guarda los resultados principales: target, render final,
curva de perdida, comparacion visual, snapshots y resumen del experimento.

La carpeta de salida incluye el numero de iteraciones y gaussianas iniciales.
Cada snapshot incluye la iteracion actual y el numero de gaussianas usadas.
"""

import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from entrenamiento_basico import entrenar_sin_densificacion
from visualizacion import (
    asegurar_carpeta,
    cargar_imagen,
    guardar_comparacion,
    guardar_curva,
    guardar_imagen,
)


def obtener_dispositivo():
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def guardar_resumen(
    ruta,
    device,
    alto,
    ancho,
    iteraciones,
    n_gaussianas,
    n_gaussianas_final,
    escala_inicial,
    semilla,
    intervalo_snapshots,
    loss_inicial,
    loss_final,
    tiempo,
):
    with open(ruta, "w", encoding="utf-8") as archivo:
        archivo.write(f"dispositivo: {device}\n")
        archivo.write(f"alto: {alto}\n")
        archivo.write(f"ancho: {ancho}\n")
        archivo.write(f"iteraciones: {iteraciones}\n")
        archivo.write(f"n_gaussianas_inicial: {n_gaussianas}\n")
        archivo.write(f"n_gaussianas_final: {n_gaussianas_final}\n")
        archivo.write(f"escala_inicial: {escala_inicial}\n")
        archivo.write(f"semilla: {semilla}\n")
        archivo.write(f"intervalo_snapshots: {intervalo_snapshots}\n")
        archivo.write(f"loss_inicial: {loss_inicial}\n")
        archivo.write(f"loss_final: {loss_final}\n")
        archivo.write(f"tiempo_segundos: {tiempo}\n")


def main():
    device = obtener_dispositivo()
    print("Dispositivo:", device)

    raiz = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    ruta_imagen = os.path.join(raiz, "imagenes", "target.png")

    alto = 128
    ancho = 128
    n_gaussianas = 1000
    iteraciones = 1750
    escala_inicial = 8.0
    semilla = 0
    intervalo_snapshots = 50

    nombre_experimento = f"entrenamiento_basico_iter_{iteraciones}_N_{n_gaussianas}"
    salida = os.path.join(raiz, "salidas", nombre_experimento)
    carpeta_snapshots = os.path.join(salida, "snapshots")

    asegurar_carpeta(salida)
    asegurar_carpeta(carpeta_snapshots)

    print("Cargando imagen:", ruta_imagen)
    target = cargar_imagen(ruta_imagen, alto, ancho, device)

    guardar_imagen(target, os.path.join(salida, "target.png"))

    inicio = time.time()

    modelo, render_final, historial_loss = entrenar_sin_densificacion(
        target=target,
        n_gaussianas=n_gaussianas,
        iteraciones=iteraciones,
        device=device,
        escala_inicial=escala_inicial,
        semilla=semilla,
        guardar_snapshots=True,
        intervalo_snapshots=intervalo_snapshots,
        carpeta_snapshots=carpeta_snapshots,
    )

    tiempo = time.time() - inicio

    guardar_imagen(render_final, os.path.join(salida, "render_final.png"))

    guardar_curva(
        valores=historial_loss,
        titulo="Loss vs iteracion",
        ylabel="loss",
        ruta=os.path.join(salida, "loss.png"),
    )

    guardar_comparacion(
        target=target,
        render=render_final,
        ruta=os.path.join(salida, "comparacion.png"),
        titulo_render=f"render iter={iteraciones} N={modelo.numero_gaussianas()}",
    )

    guardar_resumen(
        ruta=os.path.join(salida, "resumen.txt"),
        device=device,
        alto=alto,
        ancho=ancho,
        iteraciones=iteraciones,
        n_gaussianas=n_gaussianas,
        n_gaussianas_final=modelo.numero_gaussianas(),
        escala_inicial=escala_inicial,
        semilla=semilla,
        intervalo_snapshots=intervalo_snapshots,
        loss_inicial=historial_loss[0],
        loss_final=historial_loss[-1],
        tiempo=tiempo,
    )

    print("Entrenamiento terminado")
    print("Gaussianas iniciales:", n_gaussianas)
    print("Gaussianas finales:", modelo.numero_gaussianas())
    print("Iteraciones:", iteraciones)
    print("Loss inicial:", historial_loss[0])
    print("Loss final:", historial_loss[-1])
    print("Tiempo:", round(tiempo, 2), "segundos")
    print("Snapshots cada:", intervalo_snapshots, "iteraciones")
    print("Resultados en:", salida)


if __name__ == "__main__":
    main()