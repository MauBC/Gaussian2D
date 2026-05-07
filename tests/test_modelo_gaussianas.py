"""
Tests para ModeloGaussianas2D.

Estos tests verifican que el modelo guarde correctamente los parametros de las
gaussianas, que los parametros entrenables tengan requires_grad=True, que depth
no sea entrenable, que los tensores se creen en el dispositivo correcto, y que
las funciones de escala, opacidad y color devuelvan valores validos.
"""

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modelo_gaussianas import ModeloGaussianas2D


def obtener_dispositivo():
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def crear_modelo_prueba(n=5):
    device = obtener_dispositivo()
    alto = 128
    ancho = 128

    mu = torch.rand(n, 2, device=device)
    mu[:, 0] *= alto
    mu[:, 1] *= ancho

    scale_raw = torch.zeros(n, 2, device=device)
    theta_raw = torch.zeros(n, device=device)
    opacity_raw = torch.zeros(n, device=device)
    color_raw = torch.zeros(n, 3, device=device)
    depth = torch.rand(n, device=device)

    return ModeloGaussianas2D(
        mu=mu,
        scale_raw=scale_raw,
        theta_raw=theta_raw,
        opacity_raw=opacity_raw,
        color_raw=color_raw,
        depth=depth,
    )


def test_numero_gaussianas():
    """
    Verifica que el modelo reporte correctamente el numero de gaussianas.
    """
    modelo = crear_modelo_prueba(n=7)

    assert modelo.numero_gaussianas() == 7


def test_parametros_entrenables():
    """
    Verifica que los parametros principales puedan recibir gradientes.
    """
    modelo = crear_modelo_prueba(n=5)

    assert modelo.mu.requires_grad is True
    assert modelo.scale_raw.requires_grad is True
    assert modelo.theta_raw.requires_grad is True
    assert modelo.opacity_raw.requires_grad is True
    assert modelo.color_raw.requires_grad is True


def test_depth_no_entrenable():
    """
    Verifica que depth no sea entrenable porque solo sirve para ordenar.
    """
    modelo = crear_modelo_prueba(n=5)

    assert modelo.depth.requires_grad is False


def test_tensores_en_dispositivo_correcto():
    """
    Verifica que todos los tensores del modelo esten en CPU o CUDA segun
    el dispositivo seleccionado.
    """
    device = obtener_dispositivo()
    modelo = crear_modelo_prueba(n=5)

    assert modelo.mu.device.type == device.type
    assert modelo.scale_raw.device.type == device.type
    assert modelo.theta_raw.device.type == device.type
    assert modelo.opacity_raw.device.type == device.type
    assert modelo.color_raw.device.type == device.type
    assert modelo.depth.device.type == device.type


def test_parametros_retorna_lista_correcta():
    """
    Verifica que parametros retorne solo los tensores que Adam debe optimizar.
    """
    modelo = crear_modelo_prueba(n=5)
    params = modelo.parametros()

    assert len(params) == 5
    assert params[0] is modelo.mu
    assert params[1] is modelo.scale_raw
    assert params[2] is modelo.theta_raw
    assert params[3] is modelo.opacity_raw
    assert params[4] is modelo.color_raw


def test_escalas_positivas():
    """
    Verifica que las escalas reales sean positivas al aplicar exp.
    """
    modelo = crear_modelo_prueba(n=5)
    escalas = modelo.escalas()

    assert torch.all(escalas > 0)


def test_opacidades_en_rango_valido():
    """
    Verifica que las opacidades reales esten entre 0 y 1.
    """
    modelo = crear_modelo_prueba(n=5)
    opacidades = modelo.opacidades()

    assert torch.all(opacidades >= 0)
    assert torch.all(opacidades <= 1)


def test_colores_en_rango_valido():
    """
    Verifica que los colores reales esten entre 0 y 1.
    """
    modelo = crear_modelo_prueba(n=5)
    colores = modelo.colores()

    assert torch.all(colores >= 0)
    assert torch.all(colores <= 1)


def test_reemplazar_cambia_numero_gaussianas():
    """
    Verifica que reemplazar permita cambiar el numero de gaussianas.
    """
    modelo = crear_modelo_prueba(n=5)

    nuevo = crear_modelo_prueba(n=10)

    modelo.reemplazar(
        mu=nuevo.mu,
        scale_raw=nuevo.scale_raw,
        theta_raw=nuevo.theta_raw,
        opacity_raw=nuevo.opacity_raw,
        color_raw=nuevo.color_raw,
        depth=nuevo.depth,
    )

    assert modelo.numero_gaussianas() == 10
    assert modelo.mu.requires_grad is True
    assert modelo.depth.requires_grad is False