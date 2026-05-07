"""
Funciones de perdida para entrenamiento de gaussianas 2D.

Este archivo contiene funciones para comparar una imagen renderizada contra una
imagen objetivo. Se usa una perdida L1 combinada con DSSIM, similar a la idea
usada en Gaussian Splatting para mezclar error por pixel y similitud
estructural.
"""

import torch
import torch.nn.functional as F


def crear_kernel_gaussiano(tamano=11, sigma=1.5, device="cpu", dtype=torch.float32):
    coords = torch.arange(tamano, device=device, dtype=dtype) - (tamano - 1) / 2.0
    g1 = torch.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    g1 = g1 / g1.sum()
    kernel = g1[:, None] * g1[None, :]
    return kernel


def ssim_simple(x, y):
    # x, y deben tener forma (B, C, H, W) y valores en [0, 1]
    _, canales, _, _ = x.shape

    device = x.device
    dtype = x.dtype

    kernel = crear_kernel_gaussiano(
        tamano=11,
        sigma=1.5,
        device=device,
        dtype=dtype,
    )

    kernel = kernel.expand(canales, 1, 11, 11)

    mu_x = F.conv2d(x, kernel, padding=5, groups=canales)
    mu_y = F.conv2d(y, kernel, padding=5, groups=canales)

    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y

    sigma_x2 = F.conv2d(x * x, kernel, padding=5, groups=canales) - mu_x2
    sigma_y2 = F.conv2d(y * y, kernel, padding=5, groups=canales) - mu_y2
    sigma_xy = F.conv2d(x * y, kernel, padding=5, groups=canales) - mu_xy

    c1 = 0.01 ** 2
    c2 = 0.03 ** 2

    numerador = (2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)
    denominador = (mu_x2 + mu_y2 + c1) * (sigma_x2 + sigma_y2 + c2)

    return (numerador / denominador).mean()


def calcular_l1(render, target):
    return torch.mean(torch.abs(render - target))


def calcular_dssim(render, target):
    render_bchw = render.permute(2, 0, 1).unsqueeze(0).clamp(0.0, 1.0)
    target_bchw = target.permute(2, 0, 1).unsqueeze(0).clamp(0.0, 1.0)

    ssim_valor = ssim_simple(render_bchw, target_bchw)
    return (1.0 - ssim_valor) / 2.0


def calcular_loss(render, target, lambda_dssim=0.2):
    l1 = calcular_l1(render, target)
    dssim = calcular_dssim(render, target)

    return (1.0 - lambda_dssim) * l1 + lambda_dssim * dssim