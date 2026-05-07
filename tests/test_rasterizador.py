"""
Tests para rasterizador de gaussianas 2D.

Estos tests verifican que la covarianza tenga forma correcta, que la inversa 2x2
funcione, que el rasterizador devuelva una imagen con forma valida, que los
valores del render sean finitos y que el render permita backpropagation hacia
los parametros de las gaussianas.
"""

import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from inicializacion import inicializar_gaussianas_aleatorias
from modelo_gaussianas import ModeloGaussianas2D
from rasterizador import construir_covarianzas, inversa_2x2, rasterizar_diferenciable


def obtener_dispositivo():
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def crear_modelo_prueba(n=5, alto=32, ancho=32):
    device = obtener_dispositivo()

    params = inicializar_gaussianas_aleatorias(
        n=n,
        alto=alto,
        ancho=ancho,
        device=device,
        escala_inicial=4.0,
        semilla=0,
    )

    return ModeloGaussianas2D(*params)


def test_covarianzas_forma_correcta():
    """
    Verifica que construir_covarianzas devuelva una matriz 2x2 por gaussiana.
    """
    modelo = crear_modelo_prueba(n=7)

    sigma = construir_covarianzas(modelo.scale_raw, modelo.theta_raw)

    assert sigma.shape == (7, 2, 2)


def test_covarianzas_tienen_valores_finitos():
    """
    Verifica que las covarianzas no contengan NaN ni infinitos.
    """
    modelo = crear_modelo_prueba(n=7)

    sigma = construir_covarianzas(modelo.scale_raw, modelo.theta_raw)

    assert torch.all(torch.isfinite(sigma))


def test_inversa_2x2_aproxima_identidad():
    """
    Verifica que una matriz multiplicada por su inversa aproxime la identidad.
    """
    device = obtener_dispositivo()

    matriz = torch.tensor(
        [
            [[4.0, 1.0], [1.0, 3.0]],
            [[2.0, 0.5], [0.5, 1.5]],
        ],
        device=device,
    )

    inv = inversa_2x2(matriz)
    identidad = matriz @ inv

    esperado = torch.eye(2, device=device).expand(2, 2, 2)

    assert torch.allclose(identidad, esperado, atol=1e-5)


def test_rasterizador_forma_correcta():
    """
    Verifica que el render tenga forma alto x ancho x 3.
    """
    alto = 32
    ancho = 32
    modelo = crear_modelo_prueba(n=5, alto=alto, ancho=ancho)

    render = rasterizar_diferenciable(modelo, alto, ancho)

    assert render.shape == (alto, ancho, 3)


def test_rasterizador_valores_finitos():
    """
    Verifica que el render no tenga NaN ni infinitos.
    """
    alto = 32
    ancho = 32
    modelo = crear_modelo_prueba(n=5, alto=alto, ancho=ancho)

    render = rasterizar_diferenciable(modelo, alto, ancho)

    assert torch.all(torch.isfinite(render))


def test_rasterizador_valores_no_negativos():
    """
    Verifica que el render no tenga valores negativos.
    """
    alto = 32
    ancho = 32
    modelo = crear_modelo_prueba(n=5, alto=alto, ancho=ancho)

    render = rasterizar_diferenciable(modelo, alto, ancho)

    assert torch.all(render >= 0.0)


def test_rasterizador_permite_backpropagation():
    """
    Verifica que el render permita calcular gradientes hacia las gaussianas.
    """
    alto = 32
    ancho = 32
    modelo = crear_modelo_prueba(n=5, alto=alto, ancho=ancho)

    render = rasterizar_diferenciable(modelo, alto, ancho)
    perdida_falsa = render.mean()
    perdida_falsa.backward()

    assert modelo.mu.grad is not None
    assert modelo.scale_raw.grad is not None
    assert modelo.theta_raw.grad is not None
    assert modelo.opacity_raw.grad is not None
    assert modelo.color_raw.grad is not None


def test_gradientes_son_finitos():
    """
    Verifica que los gradientes calculados por el rasterizador sean finitos.
    """
    alto = 32
    ancho = 32
    modelo = crear_modelo_prueba(n=5, alto=alto, ancho=ancho)

    render = rasterizar_diferenciable(modelo, alto, ancho)
    perdida_falsa = render.mean()
    perdida_falsa.backward()

    assert torch.all(torch.isfinite(modelo.mu.grad))
    assert torch.all(torch.isfinite(modelo.scale_raw.grad))
    assert torch.all(torch.isfinite(modelo.theta_raw.grad))
    assert torch.all(torch.isfinite(modelo.opacity_raw.grad))
    assert torch.all(torch.isfinite(modelo.color_raw.grad))