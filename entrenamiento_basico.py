"""
Entrenamiento basico de gaussianas 2D.

Este archivo contiene funciones para entrenar un conjunto de gaussianas 2D sin
densificacion. El flujo principal es: rasterizar, calcular perdida, hacer
backpropagation, actualizar parametros con Adam y limitar escalas.

Opcionalmente se pueden guardar snapshots del render cada cierto numero de
iteraciones para visualizar como evoluciona el entrenamiento. Cada snapshot
puede incluir en el nombre la iteracion actual y el numero de gaussianas.
"""

import os

import torch

from inicializacion import inicializar_gaussianas_aleatorias
from modelo_gaussianas import ModeloGaussianas2D
from optimizacion import crear_optimizador, limitar_escala
from perdidas import calcular_loss
from rasterizador import rasterizar_diferenciable
from visualizacion import asegurar_carpeta, guardar_imagen


def crear_target_constante(alto, ancho, color, device):
    target = torch.zeros(alto, ancho, 3, device=device)
    target[:, :, 0] = color[0]
    target[:, :, 1] = color[1]
    target[:, :, 2] = color[2]
    return target


def crear_modelo_inicial(n, alto, ancho, device, escala_inicial=4.0, semilla=0):
    params = inicializar_gaussianas_aleatorias(
        n=n,
        alto=alto,
        ancho=ancho,
        device=device,
        escala_inicial=escala_inicial,
        semilla=semilla,
    )

    return ModeloGaussianas2D(*params)


def paso_entrenamiento(modelo, target, optimizador, alto, ancho, lambda_dssim=0.2):
    optimizador.zero_grad()

    render = rasterizar_diferenciable(modelo, alto, ancho)

    loss = calcular_loss(
        render=render,
        target=target,
        lambda_dssim=lambda_dssim,
    )

    loss.backward()

    optimizador.step()

    limitar_escala(modelo, alto, ancho)

    return render.detach(), float(loss.item())


def entrenar_sin_densificacion(
    target,
    n_gaussianas,
    iteraciones,
    device,
    escala_inicial=4.0,
    semilla=0,
    lambda_dssim=0.2,
    guardar_snapshots=False,
    intervalo_snapshots=50,
    carpeta_snapshots=None,
):
    alto, ancho, _ = target.shape

    modelo = crear_modelo_inicial(
        n=n_gaussianas,
        alto=alto,
        ancho=ancho,
        device=device,
        escala_inicial=escala_inicial,
        semilla=semilla,
    )

    optimizador = crear_optimizador(modelo)

    historial_loss = []

    if guardar_snapshots:
        if carpeta_snapshots is None:
            raise ValueError("Si guardar_snapshots=True, debes pasar carpeta_snapshots")
        asegurar_carpeta(carpeta_snapshots)

    for it in range(iteraciones):
        render, loss = paso_entrenamiento(
            modelo=modelo,
            target=target,
            optimizador=optimizador,
            alto=alto,
            ancho=ancho,
            lambda_dssim=lambda_dssim,
        )

        historial_loss.append(loss)

        if guardar_snapshots and (it + 1) % intervalo_snapshots == 0:
            n_actual = modelo.numero_gaussianas()
            nombre_snapshot = f"iter_{it + 1:04d}_N_{n_actual:04d}.png"
            ruta_snapshot = os.path.join(carpeta_snapshots, nombre_snapshot)
            guardar_imagen(render, ruta_snapshot)

    with torch.no_grad():
        render_final = rasterizar_diferenciable(modelo, alto, ancho)

    return modelo, render_final, historial_loss