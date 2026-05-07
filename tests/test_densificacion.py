"""
Tests para densificacion de gaussianas 2D.

Estos tests verifican que el acumulador de gradientes calcule promedios
validos, que clonar agregue copias con formas correctas, que dividir genere dos
hijos por gaussiana, y que densificar pueda aumentar el numero de gaussianas
segun gradiente y tamano.
"""

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from densificacion import (
    AcumuladorGradiente,
    clonar,
    densificar,
    dividir,
)
from inicializacion import inicializar_gaussianas_aleatorias
from modelo_gaussianas import ModeloGaussianas2D


def obtener_dispositivo():
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def crear_modelo_prueba(n=5, escala_inicial=4.0):
    device = obtener_dispositivo()

    params = inicializar_gaussianas_aleatorias(
        n=n,
        alto=64,
        ancho=64,
        device=device,
        escala_inicial=escala_inicial,
        semilla=0,
    )

    return ModeloGaussianas2D(*params)


def test_acumulador_promedio_correcto():
    """
    Verifica que el acumulador calcule el promedio de la norma del gradiente.
    """
    device = obtener_dispositivo()
    acumulador = AcumuladorGradiente(n=3, device=device)

    grad = torch.tensor(
        [
            [3.0, 4.0],
            [0.0, 2.0],
            [1.0, 0.0],
        ],
        device=device,
    )

    acumulador.acumular(grad)
    promedio = acumulador.promedio()

    esperado = torch.tensor([5.0, 2.0, 1.0], device=device)

    assert torch.allclose(promedio, esperado)


def test_acumulador_reset_total():
    """
    Verifica que reset_total reinicie suma y contador con nuevo tamano.
    """
    device = obtener_dispositivo()
    acumulador = AcumuladorGradiente(n=3, device=device)

    acumulador.reset_total(n=7)

    assert acumulador.suma.shape == (7,)
    assert acumulador.contador.shape == (7,)
    assert torch.all(acumulador.suma == 0)
    assert torch.all(acumulador.contador == 0)


def test_clonar_formas_correctas():
    """
    Verifica que clonar devuelva una copia por cada indice seleccionado.
    """
    modelo = crear_modelo_prueba(n=5)
    indices = torch.tensor([1, 3], device=modelo.mu.device)

    nuevos = clonar(modelo, indices)

    mu, scale_raw, theta_raw, opacity_raw, color_raw, depth = nuevos

    assert mu.shape == (2, 2)
    assert scale_raw.shape == (2, 2)
    assert theta_raw.shape == (2,)
    assert opacity_raw.shape == (2,)
    assert color_raw.shape == (2, 3)
    assert depth.shape == (2,)


def test_clonar_perturba_posiciones():
    """
    Verifica que los clones no queden exactamente en la misma posicion.
    """
    modelo = crear_modelo_prueba(n=5)
    indices = torch.tensor([1, 3], device=modelo.mu.device)

    nuevos = clonar(modelo, indices, offset_px=0.5)
    mu_clones = nuevos[0]

    assert not torch.allclose(mu_clones, modelo.mu[indices])


def test_dividir_crea_dos_hijos_por_gaussiana():
    """
    Verifica que dividir cree dos hijos por cada gaussiana seleccionada.
    """
    modelo = crear_modelo_prueba(n=5, escala_inicial=8.0)
    indices = torch.tensor([0, 2], device=modelo.mu.device)

    nuevos = dividir(modelo, indices)

    mu, scale_raw, theta_raw, opacity_raw, color_raw, depth = nuevos

    assert mu.shape == (4, 2)
    assert scale_raw.shape == (4, 2)
    assert theta_raw.shape == (4,)
    assert opacity_raw.shape == (4,)
    assert color_raw.shape == (4, 3)
    assert depth.shape == (4,)


def test_dividir_reduce_escala():
    """
    Verifica que los hijos tengan menor escala que la gaussiana madre.
    """
    modelo = crear_modelo_prueba(n=3, escala_inicial=8.0)
    indices = torch.tensor([0], device=modelo.mu.device)

    nuevos = dividir(modelo, indices, factor_escala=1.6)

    scale_hijos = nuevos[1]
    escala_madre = torch.exp(modelo.scale_raw[0])
    escala_hijo = torch.exp(scale_hijos[0])

    assert torch.all(escala_hijo < escala_madre)


def test_densificar_sin_candidatos_devuelve_none():
    """
    Verifica que densificar no haga cambios si ningun gradiente supera el umbral.
    """
    modelo = crear_modelo_prueba(n=5, escala_inicial=4.0)
    grad_promedio = torch.zeros(5, device=modelo.mu.device)

    resultado, msg = densificar(
        modelo=modelo,
        grad_promedio=grad_promedio,
        grad_threshold=1.0,
        size_threshold=5.0,
        max_gaussianas=20,
        hacer_split=True,
    )

    assert resultado is None
    assert msg == "sin candidatos por gradiente"


def test_densificar_con_clone_aumenta_numero():
    """
    Verifica que densificar con gaussianas pequenas haga clone y aumente N.
    """
    modelo = crear_modelo_prueba(n=5, escala_inicial=2.0)
    grad_promedio = torch.ones(5, device=modelo.mu.device)

    resultado, msg = densificar(
        modelo=modelo,
        grad_promedio=grad_promedio,
        grad_threshold=0.5,
        size_threshold=5.0,
        max_gaussianas=20,
        hacer_split=True,
    )

    mu = resultado[0]

    assert resultado is not None
    assert mu.shape[0] > modelo.numero_gaussianas()
    assert "clone=" in msg


def test_densificar_con_split_aumenta_numero():
    """
    Verifica que densificar con gaussianas grandes haga split y aumente N.
    """
    modelo = crear_modelo_prueba(n=5, escala_inicial=10.0)
    grad_promedio = torch.ones(5, device=modelo.mu.device)

    resultado, msg = densificar(
        modelo=modelo,
        grad_promedio=grad_promedio,
        grad_threshold=0.5,
        size_threshold=5.0,
        max_gaussianas=20,
        hacer_split=True,
    )

    mu = resultado[0]

    assert resultado is not None
    assert mu.shape[0] > modelo.numero_gaussianas()
    assert "split=" in msg


def test_densificar_respeta_max_gaussianas():
    """
    Verifica que densificar no pase el maximo permitido de gaussianas.
    """
    modelo = crear_modelo_prueba(n=5, escala_inicial=2.0)
    grad_promedio = torch.ones(5, device=modelo.mu.device)

    resultado, _ = densificar(
        modelo=modelo,
        grad_promedio=grad_promedio,
        grad_threshold=0.5,
        size_threshold=5.0,
        max_gaussianas=7,
        hacer_split=True,
    )

    assert resultado[0].shape[0] <= 7