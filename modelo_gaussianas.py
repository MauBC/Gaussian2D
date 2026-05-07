
"""
Modelo de gaussianas 2D entrenables.

Este archivo define una clase para guardar un conjunto de gaussianas 2D.
Cada gaussiana tiene posicion, escala, rotacion, opacidad, color y profundidad.
Los parametros principales usan requires_grad=True para que PyTorch pueda
calcular gradientes durante el backpropagation.

La profundidad no se entrena. Solo se usa para ordenar las gaussianas durante
la rasterizacion.
"""
import torch


class ModeloGaussianas2D:
    def __init__(self, mu, scale_raw, theta_raw, opacity_raw, color_raw, depth):
        self.mu = mu.detach().clone().requires_grad_(True)
        self.scale_raw = scale_raw.detach().clone().requires_grad_(True)
        self.theta_raw = theta_raw.detach().clone().requires_grad_(True)
        self.opacity_raw = opacity_raw.detach().clone().requires_grad_(True)
        self.color_raw = color_raw.detach().clone().requires_grad_(True)

        # depth no se entrena, solo sirve para ordenar
        self.depth = depth.detach().clone()

    def parametros(self):
        return [
            self.mu,
            self.scale_raw,
            self.theta_raw,
            self.opacity_raw,
            self.color_raw
        ]

    def numero_gaussianas(self):
        return self.mu.shape[0]

    @torch.no_grad()
    def escalas(self):
        return torch.exp(self.scale_raw)

    @torch.no_grad()
    def opacidades(self):
        return torch.sigmoid(self.opacity_raw)

    @torch.no_grad()
    def colores(self):
        return torch.sigmoid(self.color_raw)
    ## PARA DENSIFICACION
    def reemplazar(self, mu, scale_raw, theta_raw, opacity_raw, color_raw, depth):
        self.mu = mu.detach().clone().requires_grad_(True)
        self.scale_raw = scale_raw.detach().clone().requires_grad_(True)
        self.theta_raw = theta_raw.detach().clone().requires_grad_(True)
        self.opacity_raw = opacity_raw.detach().clone().requires_grad_(True)
        self.color_raw = color_raw.detach().clone().requires_grad_(True)
        self.depth = depth.detach().clone()