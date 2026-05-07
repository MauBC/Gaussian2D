"""
Tests para visualizacion y carga de imagenes.

Estos tests verifican que se puedan crear carpetas, guardar imagenes, cargar
imagenes como tensores, guardar curvas y guardar comparaciones entre target y
render.
"""

import os
import sys

import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from visualizacion import (
    asegurar_carpeta,
    cargar_imagen,
    guardar_comparacion,
    guardar_curva,
    guardar_imagen,
)


def obtener_dispositivo():
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def test_asegurar_carpeta_crea_directorio(tmp_path):
    """
    Verifica que asegurar_carpeta cree un directorio si no existe.
    """
    ruta = tmp_path / "salida"

    asegurar_carpeta(str(ruta))

    assert ruta.exists()
    assert ruta.is_dir()


def test_guardar_imagen_crea_archivo(tmp_path):
    """
    Verifica que guardar_imagen cree un archivo de imagen en disco.
    """
    ruta = tmp_path / "imagen.png"

    tensor = torch.zeros(16, 16, 3)
    tensor[:, :, 0] = 1.0

    guardar_imagen(tensor, str(ruta))

    assert ruta.exists()
    assert ruta.stat().st_size > 0


def test_cargar_imagen_devuelve_tensor_correcto(tmp_path):
    """
    Verifica que cargar_imagen devuelva un tensor con forma alto x ancho x 3.
    """
    device = obtener_dispositivo()

    ruta = tmp_path / "entrada.png"

    imagen = Image.new("RGB", (20, 10), color=(255, 0, 0))
    imagen.save(ruta)

    tensor = cargar_imagen(str(ruta), alto=32, ancho=24, device=device)

    assert tensor.shape == (32, 24, 3)
    assert tensor.device.type == device.type
    assert torch.all(tensor >= 0.0)
    assert torch.all(tensor <= 1.0)


def test_guardar_curva_crea_archivo(tmp_path):
    """
    Verifica que guardar_curva cree una figura en disco.
    """
    ruta = tmp_path / "curva.png"

    valores = [1.0, 0.8, 0.6, 0.4]

    guardar_curva(
        valores=valores,
        titulo="loss",
        ylabel="valor",
        ruta=str(ruta),
    )

    assert ruta.exists()
    assert ruta.stat().st_size > 0


def test_guardar_comparacion_crea_archivo(tmp_path):
    """
    Verifica que guardar_comparacion cree una figura comparando target y render.
    """
    ruta = tmp_path / "comparacion.png"

    target = torch.zeros(16, 16, 3)
    target[:, :, 0] = 1.0

    render = torch.zeros(16, 16, 3)
    render[:, :, 1] = 1.0

    guardar_comparacion(
        target=target,
        render=render,
        ruta=str(ruta),
        titulo_render="render",
    )

    assert ruta.exists()
    assert ruta.stat().st_size > 0