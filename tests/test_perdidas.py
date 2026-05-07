"""
Tests para funciones de perdida.

Estos tests verifican que las funciones de perdida produzcan valores validos,
que la perdida sea pequena cuando dos imagenes son iguales, que aumente cuando
las imagenes son diferentes, y que la perdida permita backpropagation.
"""

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from perdidas import calcular_dssim, calcular_l1, calcular_loss, ssim_simple


def obtener_dispositivo():
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def crear_imagen_prueba(alto=32, ancho=32, valor=0.5, requiere_grad=False):
    device = obtener_dispositivo()
    img = torch.full(
        (alto, ancho, 3),
        float(valor),
        device=device,
        requires_grad=requiere_grad,
    )
    return img


def test_l1_cero_para_imagenes_iguales():
    """
    Verifica que L1 sea cero cuando render y target son iguales.
    """
    img_1 = crear_imagen_prueba(valor=0.5)
    img_2 = crear_imagen_prueba(valor=0.5)

    l1 = calcular_l1(img_1, img_2)

    assert torch.allclose(l1, torch.tensor(0.0, device=img_1.device))


def test_l1_aumenta_para_imagenes_diferentes():
    """
    Verifica que L1 sea mayor que cero cuando las imagenes son diferentes.
    """
    img_1 = crear_imagen_prueba(valor=0.0)
    img_2 = crear_imagen_prueba(valor=1.0)

    l1 = calcular_l1(img_1, img_2)

    assert l1 > 0.0


def test_ssim_alto_para_imagenes_iguales():
    """
    Verifica que SSIM sea cercano a 1 cuando las imagenes son iguales.
    """
    img = crear_imagen_prueba(valor=0.5)
    img_bchw = img.permute(2, 0, 1).unsqueeze(0)

    ssim = ssim_simple(img_bchw, img_bchw)

    assert ssim > 0.99


def test_dssim_pequeno_para_imagenes_iguales():
    """
    Verifica que DSSIM sea cercano a cero cuando las imagenes son iguales.
    """
    img_1 = crear_imagen_prueba(valor=0.5)
    img_2 = crear_imagen_prueba(valor=0.5)

    dssim = calcular_dssim(img_1, img_2)

    assert dssim < 1e-4


def test_loss_pequena_para_imagenes_iguales():
    """
    Verifica que la perdida total sea cercana a cero para imagenes iguales.
    """
    img_1 = crear_imagen_prueba(valor=0.5)
    img_2 = crear_imagen_prueba(valor=0.5)

    loss = calcular_loss(img_1, img_2)

    assert loss < 1e-4


def test_loss_mayor_para_imagenes_diferentes():
    """
    Verifica que la perdida total sea mayor que cero para imagenes diferentes.
    """
    img_1 = crear_imagen_prueba(valor=0.0)
    img_2 = crear_imagen_prueba(valor=1.0)

    loss = calcular_loss(img_1, img_2)

    assert loss > 0.0


def test_loss_permite_backpropagation():
    """
    Verifica que la perdida permita calcular gradientes sobre el render.
    """
    render = crear_imagen_prueba(valor=0.2, requiere_grad=True)
    target = crear_imagen_prueba(valor=0.8)

    loss = calcular_loss(render, target)
    loss.backward()

    assert render.grad is not None
    assert torch.all(torch.isfinite(render.grad))