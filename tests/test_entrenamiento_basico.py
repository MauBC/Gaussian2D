"""
Tests para entrenamiento basico sin densificacion.

Estos tests verifican que el entrenamiento pueda ejecutar un paso completo de
backpropagation, que Adam modifique parametros entrenables, que el render final
tenga forma valida, y que el historial de perdida tenga la cantidad esperada.
"""

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from entrenamiento_basico import (
    crear_modelo_inicial,
    crear_target_constante,
    entrenar_sin_densificacion,
    paso_entrenamiento,
)
from optimizacion import crear_optimizador
from rasterizador import rasterizar_diferenciable


def obtener_dispositivo():
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def test_paso_entrenamiento_devuelve_loss_valida():
    """
    Verifica que un paso de entrenamiento devuelva una perdida numerica valida.
    """
    device = obtener_dispositivo()
    alto = 24
    ancho = 24

    target = crear_target_constante(alto, ancho, (0.8, 0.2, 0.1), device)
    modelo = crear_modelo_inicial(
        n=5,
        alto=alto,
        ancho=ancho,
        device=device,
        escala_inicial=4.0,
        semilla=0,
    )
    optimizador = crear_optimizador(modelo)

    _, loss = paso_entrenamiento(
        modelo=modelo,
        target=target,
        optimizador=optimizador,
        alto=alto,
        ancho=ancho,
    )

    assert isinstance(loss, float)
    assert loss >= 0.0


def test_paso_entrenamiento_modifica_mu():
    """
    Verifica que Adam modifique la posicion de las gaussianas despues del paso.
    """
    device = obtener_dispositivo()
    alto = 24
    ancho = 24

    target = crear_target_constante(alto, ancho, (0.8, 0.2, 0.1), device)
    modelo = crear_modelo_inicial(
        n=5,
        alto=alto,
        ancho=ancho,
        device=device,
        escala_inicial=4.0,
        semilla=1,
    )
    optimizador = crear_optimizador(modelo)

    mu_antes = modelo.mu.detach().clone()

    paso_entrenamiento(
        modelo=modelo,
        target=target,
        optimizador=optimizador,
        alto=alto,
        ancho=ancho,
    )

    assert not torch.allclose(modelo.mu, mu_antes)


def test_paso_entrenamiento_genera_gradientes():
    """
    Verifica que loss.backward genere gradientes para los parametros principales.
    """
    device = obtener_dispositivo()
    alto = 24
    ancho = 24

    target = crear_target_constante(alto, ancho, (0.2, 0.7, 0.4), device)
    modelo = crear_modelo_inicial(
        n=5,
        alto=alto,
        ancho=ancho,
        device=device,
        escala_inicial=4.0,
        semilla=2,
    )
    optimizador = crear_optimizador(modelo)

    paso_entrenamiento(
        modelo=modelo,
        target=target,
        optimizador=optimizador,
        alto=alto,
        ancho=ancho,
    )

    assert modelo.mu.grad is not None
    assert modelo.scale_raw.grad is not None
    assert modelo.theta_raw.grad is not None
    assert modelo.opacity_raw.grad is not None
    assert modelo.color_raw.grad is not None


def test_entrenar_sin_densificacion_historial_correcto():
    """
    Verifica que el historial de perdida tenga una entrada por iteracion.
    """
    device = obtener_dispositivo()
    alto = 24
    ancho = 24
    iteraciones = 5

    target = crear_target_constante(alto, ancho, (0.5, 0.5, 0.9), device)

    _, _, historial = entrenar_sin_densificacion(
        target=target,
        n_gaussianas=5,
        iteraciones=iteraciones,
        device=device,
        escala_inicial=4.0,
        semilla=3,
    )

    assert len(historial) == iteraciones


def test_entrenar_sin_densificacion_render_final_valido():
    """
    Verifica que el render final tenga forma correcta y valores finitos.
    """
    device = obtener_dispositivo()
    alto = 24
    ancho = 24

    target = crear_target_constante(alto, ancho, (0.3, 0.6, 0.9), device)

    _, render_final, _ = entrenar_sin_densificacion(
        target=target,
        n_gaussianas=5,
        iteraciones=3,
        device=device,
        escala_inicial=4.0,
        semilla=4,
    )

    assert render_final.shape == (alto, ancho, 3)
    assert torch.all(torch.isfinite(render_final))


def test_loss_no_explota_en_pocas_iteraciones():
    """
    Verifica que la perdida se mantenga finita durante pocas iteraciones.
    """
    device = obtener_dispositivo()
    alto = 24
    ancho = 24

    target = crear_target_constante(alto, ancho, (0.1, 0.9, 0.3), device)

    _, _, historial = entrenar_sin_densificacion(
        target=target,
        n_gaussianas=8,
        iteraciones=5,
        device=device,
        escala_inicial=4.0,
        semilla=5,
    )

    for loss in historial:
        assert torch.isfinite(torch.tensor(loss))

def test_entrenamiento_guarda_snapshots(tmp_path):
    """
    Verifica que el entrenamiento pueda guardar snapshots cada cierto numero
    de iteraciones.
    """
    device = obtener_dispositivo()
    alto = 24
    ancho = 24

    target = crear_target_constante(alto, ancho, (0.4, 0.5, 0.6), device)
    carpeta_snapshots = tmp_path / "snapshots"

    _, _, historial = entrenar_sin_densificacion(
        target=target,
        n_gaussianas=5,
        iteraciones=5,
        device=device,
        escala_inicial=4.0,
        semilla=6,
        guardar_snapshots=True,
        intervalo_snapshots=2,
        carpeta_snapshots=str(carpeta_snapshots),
    )

    assert len(historial) == 5
    assert (carpeta_snapshots / "iter_0002.png").exists()
    assert (carpeta_snapshots / "iter_0004.png").exists()