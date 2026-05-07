"""
Tests para inicializacion de gaussianas.

Estos tests verifican que la funcion de inicializacion cree tensores con formas
correctas, posiciones dentro de la imagen, escalas validas, opacidad inicial
esperada, colores en rango valido y resultados reproducibles con la misma
semilla.
"""

import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from inicializacion import inicializar_gaussianas_aleatorias


def obtener_dispositivo():
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def test_formas_correctas():
    """
    Verifica que todos los tensores tengan la forma esperada.
    """
    device = obtener_dispositivo()
    n = 10
    alto = 128
    ancho = 256

    mu, scale_raw, theta_raw, opacity_raw, color_raw, depth = inicializar_gaussianas_aleatorias(
        n=n,
        alto=alto,
        ancho=ancho,
        device=device,
        escala_inicial=4.0,
        semilla=0,
    )

    assert mu.shape == (n, 2)
    assert scale_raw.shape == (n, 2)
    assert theta_raw.shape == (n,)
    assert opacity_raw.shape == (n,)
    assert color_raw.shape == (n, 3)
    assert depth.shape == (n,)


def test_posiciones_dentro_de_imagen():
    """
    Verifica que las posiciones iniciales esten dentro de los limites de imagen.
    """
    device = obtener_dispositivo()
    n = 100
    alto = 128
    ancho = 256

    mu, _, _, _, _, _ = inicializar_gaussianas_aleatorias(
        n=n,
        alto=alto,
        ancho=ancho,
        device=device,
        escala_inicial=4.0,
        semilla=1,
    )

    assert torch.all(mu[:, 0] >= 0)
    assert torch.all(mu[:, 0] < alto)
    assert torch.all(mu[:, 1] >= 0)
    assert torch.all(mu[:, 1] < ancho)


def test_escala_inicial_correcta():
    """
    Verifica que exp(scale_raw) produzca la escala inicial indicada.
    """
    device = obtener_dispositivo()
    n = 10
    escala_inicial = 8.0

    _, scale_raw, _, _, _, _ = inicializar_gaussianas_aleatorias(
        n=n,
        alto=128,
        ancho=128,
        device=device,
        escala_inicial=escala_inicial,
        semilla=2,
    )

    escalas = torch.exp(scale_raw)
    esperado = torch.full((n, 2), escala_inicial, device=device)

    assert torch.allclose(escalas, esperado)


def test_theta_en_rango_valido():
    """
    Verifica que la rotacion inicial este entre -pi y pi.
    """
    device = obtener_dispositivo()

    _, _, theta_raw, _, _, _ = inicializar_gaussianas_aleatorias(
        n=100,
        alto=128,
        ancho=128,
        device=device,
        escala_inicial=4.0,
        semilla=3,
    )

    assert torch.all(theta_raw >= -math.pi)
    assert torch.all(theta_raw <= math.pi)


def test_opacidad_inicial_es_cero_raw():
    """
    Verifica que opacity_raw inicie en cero para producir opacidad real 0.5.
    """
    device = obtener_dispositivo()

    _, _, _, opacity_raw, _, _ = inicializar_gaussianas_aleatorias(
        n=10,
        alto=128,
        ancho=128,
        device=device,
        escala_inicial=4.0,
        semilla=4,
    )

    assert torch.allclose(opacity_raw, torch.zeros_like(opacity_raw))
    assert torch.allclose(torch.sigmoid(opacity_raw), torch.full_like(opacity_raw, 0.5))


def test_colores_reales_en_rango_valido():
    """
    Verifica que sigmoid(color_raw) produzca colores reales entre 0 y 1.
    """
    device = obtener_dispositivo()

    _, _, _, _, color_raw, _ = inicializar_gaussianas_aleatorias(
        n=20,
        alto=128,
        ancho=128,
        device=device,
        escala_inicial=4.0,
        semilla=5,
    )

    colores = torch.sigmoid(color_raw)

    assert torch.all(colores >= 0)
    assert torch.all(colores <= 1)


def test_depth_en_rango_valido():
    """
    Verifica que depth este entre 0 y 1.
    """
    device = obtener_dispositivo()

    _, _, _, _, _, depth = inicializar_gaussianas_aleatorias(
        n=20,
        alto=128,
        ancho=128,
        device=device,
        escala_inicial=4.0,
        semilla=6,
    )

    assert torch.all(depth >= 0)
    assert torch.all(depth <= 1)


def test_reproducibilidad_con_misma_semilla():
    """
    Verifica que usar la misma semilla produzca los mismos parametros iniciales.
    """
    device = obtener_dispositivo()

    params_1 = inicializar_gaussianas_aleatorias(
        n=10,
        alto=128,
        ancho=128,
        device=device,
        escala_inicial=4.0,
        semilla=123,
    )

    params_2 = inicializar_gaussianas_aleatorias(
        n=10,
        alto=128,
        ancho=128,
        device=device,
        escala_inicial=4.0,
        semilla=123,
    )

    for p1, p2 in zip(params_1, params_2):
        assert torch.allclose(p1, p2)


def test_tensores_en_dispositivo_correcto():
    """
    Verifica que todos los tensores se creen en el dispositivo seleccionado.
    """
    device = obtener_dispositivo()

    params = inicializar_gaussianas_aleatorias(
        n=10,
        alto=128,
        ancho=128,
        device=device,
        escala_inicial=4.0,
        semilla=7,
    )

    for tensor in params:
        assert tensor.device.type == device.type