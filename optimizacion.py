"""
Optimizacion de gaussianas 2D.

Este archivo contiene funciones para crear el optimizador Adam y para limitar
las escalas de las gaussianas despues de cada actualizacion. El optimizador
usa learning rates distintos para posicion, escala, rotacion, opacidad y color.
"""

import math

import torch


LRS_DEFAULT = {
    "mu": 1e-1,
    "scale": 5e-3,
    "theta": 1e-3,
    "opacity": 5e-2,
    "color": 1e-2,
}


def crear_optimizador(modelo, lrs=None):
    if lrs is None:
        lrs = LRS_DEFAULT

    return torch.optim.Adam(
        [
            {"params": [modelo.mu], "lr": lrs["mu"]},
            {"params": [modelo.scale_raw], "lr": lrs["scale"]},
            {"params": [modelo.theta_raw], "lr": lrs["theta"]},
            {"params": [modelo.opacity_raw], "lr": lrs["opacity"]},
            {"params": [modelo.color_raw], "lr": lrs["color"]},
        ]
    )


@torch.no_grad()
def limitar_escala(modelo, alto, ancho, escala_min=0.5):
    escala_max = max(alto, ancho)

    log_min = math.log(escala_min)
    log_max = math.log(escala_max)

    modelo.scale_raw.data.clamp_(min=log_min, max=log_max)