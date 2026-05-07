"""
Inicializacion de gaussianas 2D.

Este archivo contiene funciones para crear los parametros iniciales de un
conjunto de gaussianas 2D. Las posiciones se crean dentro de los limites de la
imagen, las escalas se guardan en formato logaritmico, y los colores,
rotaciones, opacidades y profundidades se inicializan con valores simples.
"""

import math

import torch


def inicializar_gaussianas_aleatorias(
    n,
    alto,
    ancho,
    device,
    escala_inicial=4.0,
    semilla=0,
):
    generador = torch.Generator(device="cpu").manual_seed(semilla)

    mu = torch.empty(n, 2)
    mu[:, 0] = torch.rand(n, generator=generador) * alto
    mu[:, 1] = torch.rand(n, generator=generador) * ancho

    scale_raw = torch.full((n, 2), math.log(escala_inicial))

    theta_raw = (torch.rand(n, generator=generador) - 0.5) * 2.0 * math.pi

    opacity_raw = torch.zeros(n)

    color_raw = (torch.rand(n, 3, generator=generador) - 0.5) * 2.0

    depth = torch.rand(n, generator=generador)

    return (
        mu.to(device),
        scale_raw.to(device),
        theta_raw.to(device),
        opacity_raw.to(device),
        color_raw.to(device),
        depth.to(device),
    )