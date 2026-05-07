"""
Funciones de visualizacion y manejo de imagenes.

Este archivo contiene funciones para cargar imagenes como tensores, guardar
renders generados por gaussianas, guardar curvas de perdida y crear figuras de
comparacion entre target y render.
"""

import os

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

def asegurar_carpeta(ruta):
    os.makedirs(ruta, exist_ok=True)


def cargar_imagen(ruta, alto, ancho, device):
    imagen = Image.open(ruta).convert("RGB")
    imagen = imagen.resize((ancho, alto))

    arreglo = np.array(imagen, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arreglo).to(device)

    return tensor


def guardar_imagen(tensor, ruta):
    arreglo = tensor.detach().clamp(0.0, 1.0).cpu().numpy()
    arreglo = (arreglo * 255.0).astype(np.uint8)

    imagen = Image.fromarray(arreglo)
    imagen.save(ruta)


def guardar_curva(valores, titulo, ylabel, ruta):
    fig, ax = plt.subplots(figsize=(7, 4), dpi=100)

    ax.plot(valores)
    ax.set_xlabel("iteracion")
    ax.set_ylabel(ylabel)
    ax.set_title(titulo)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(ruta)
    plt.close(fig)


def guardar_comparacion(target, render, ruta, titulo_render="render"):
    target_np = target.detach().clamp(0.0, 1.0).cpu().numpy()
    render_np = render.detach().clamp(0.0, 1.0).cpu().numpy()

    fig, axes = plt.subplots(1, 2, figsize=(8, 4), dpi=100)

    axes[0].imshow(target_np)
    axes[0].set_title("target")
    axes[0].axis("off")

    axes[1].imshow(render_np)
    axes[1].set_title(titulo_render)
    axes[1].axis("off")

    fig.tight_layout()
    fig.savefig(ruta)
    plt.close(fig)