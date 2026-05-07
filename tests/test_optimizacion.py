"""
Tests para optimizacion de gaussianas.

Estos tests verifican que el optimizador Adam se cree correctamente, que tenga
cinco grupos de parametros, que cada grupo tenga el learning rate esperado, que
depth no sea optimizado y que la funcion limitar_escala mantenga las escalas en
un rango valido.
"""

import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from inicializacion import inicializar_gaussianas_aleatorias
from modelo_gaussianas import ModeloGaussianas2D
from optimizacion import LRS_DEFAULT, crear_optimizador, limitar_escala


def obtener_dispositivo():
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def crear_modelo_prueba(n=5):
    device = obtener_dispositivo()

    params = inicializar_gaussianas_aleatorias(
        n=n,
        alto=128,
        ancho=128,
        device=device,
        escala_inicial=4.0,
        semilla=0,
    )

    return ModeloGaussianas2D(*params)


def test_crear_optimizador_es_adam():
    """
    Verifica que crear_optimizador devuelva una instancia de Adam.
    """
    modelo = crear_modelo_prueba()
    optimizador = crear_optimizador(modelo)

    assert isinstance(optimizador, torch.optim.Adam)


def test_optimizador_tiene_cinco_grupos():
    """
    Verifica que Adam tenga un grupo para cada parametro entrenable.
    """
    modelo = crear_modelo_prueba()
    optimizador = crear_optimizador(modelo)

    assert len(optimizador.param_groups) == 5


def test_learning_rates_correctos():
    """
    Verifica que cada grupo de parametros tenga el learning rate esperado.
    """
    modelo = crear_modelo_prueba()
    optimizador = crear_optimizador(modelo)

    assert optimizador.param_groups[0]["lr"] == LRS_DEFAULT["mu"]
    assert optimizador.param_groups[1]["lr"] == LRS_DEFAULT["scale"]
    assert optimizador.param_groups[2]["lr"] == LRS_DEFAULT["theta"]
    assert optimizador.param_groups[3]["lr"] == LRS_DEFAULT["opacity"]
    assert optimizador.param_groups[4]["lr"] == LRS_DEFAULT["color"]


def test_depth_no_esta_en_optimizador():
    """
    Verifica que depth no este dentro de los parametros que Adam va a actualizar.
    """
    modelo = crear_modelo_prueba()
    optimizador = crear_optimizador(modelo)

    params_opt = []
    for grupo in optimizador.param_groups:
        params_opt.extend(grupo["params"])

    assert all(param is not modelo.depth for param in params_opt)


def test_limitar_escala_rango_valido():
    """
    Verifica que limitar_escala mantenga la escala real dentro del rango esperado.
    """
    modelo = crear_modelo_prueba()

    with torch.no_grad():
        modelo.scale_raw[0, 0] = math.log(1e-6)
        modelo.scale_raw[0, 1] = math.log(1e6)

    limitar_escala(modelo, alto=128, ancho=128, escala_min=0.5)

    escalas = torch.exp(modelo.scale_raw)

    assert torch.all(escalas >= 0.5)
    assert torch.all(escalas <= 128)


def test_optimizador_modifica_parametro_con_gradiente():
    """
    Verifica que Adam pueda modificar un parametro entrenable cuando existe
    gradiente.
    """
    modelo = crear_modelo_prueba()
    optimizador = crear_optimizador(modelo)

    mu_antes = modelo.mu.detach().clone()

    perdida_falsa = modelo.mu.sum()
    perdida_falsa.backward()
    optimizador.step()

    assert not torch.allclose(modelo.mu, mu_antes)