"""
Densificacion de gaussianas 2D.

Este archivo contiene funciones para aumentar la cantidad de gaussianas durante
el entrenamiento. La densificacion usa el gradiente promedio de la posicion de
cada gaussiana para decidir si una gaussiana debe clonarse o dividirse.

La logica sigue la idea de Gaussian Splatting: gaussianas pequenas con
gradiente alto se clonan, mientras que gaussianas grandes con gradiente alto se
dividen en dos gaussianas hijas de menor escala.
"""

import math

import torch


class AcumuladorGradiente:
    def __init__(self, n, device):
        self.suma = torch.zeros(n, device=device)
        self.contador = torch.zeros(n, device=device)
        self.device = device

    def acumular(self, mu_grad):
        if mu_grad is None:
            return

        self.suma = self.suma + mu_grad.norm(dim=1).detach()
        self.contador = self.contador + 1.0

    def promedio(self):
        return self.suma / self.contador.clamp(min=1.0)

    def reset_total(self, n):
        self.suma = torch.zeros(n, device=self.device)
        self.contador = torch.zeros(n, device=self.device)


@torch.no_grad()
def aplicar_mascara(modelo, mascara):
    return (
        modelo.mu[mascara],
        modelo.scale_raw[mascara],
        modelo.theta_raw[mascara],
        modelo.opacity_raw[mascara],
        modelo.color_raw[mascara],
        modelo.depth[mascara],
    )


@torch.no_grad()
def concatenar(base, nuevos):
    mu_b, sr_b, th_b, op_b, co_b, dp_b = base
    mu_n, sr_n, th_n, op_n, co_n, dp_n = nuevos

    return (
        torch.cat([mu_b, mu_n], dim=0),
        torch.cat([sr_b, sr_n], dim=0),
        torch.cat([th_b, th_n], dim=0),
        torch.cat([op_b, op_n], dim=0),
        torch.cat([co_b, co_n], dim=0),
        torch.cat([dp_b, dp_n], dim=0),
    )


@torch.no_grad()
def clonar(modelo, indices, offset_px=0.5):
    mu_copia = modelo.mu[indices].clone()
    perturbacion = (torch.rand_like(mu_copia) - 0.5) * 2.0 * offset_px
    mu_copia = mu_copia + perturbacion

    return (
        mu_copia,
        modelo.scale_raw[indices].clone(),
        modelo.theta_raw[indices].clone(),
        modelo.opacity_raw[indices].clone(),
        modelo.color_raw[indices].clone(),
        modelo.depth[indices].clone(),
    )


@torch.no_grad()
def dividir(modelo, indices, factor_escala=1.6):
    mu = modelo.mu[indices]
    scale_raw = modelo.scale_raw[indices]
    theta_raw = modelo.theta_raw[indices]
    opacity_raw = modelo.opacity_raw[indices]
    color_raw = modelo.color_raw[indices]
    depth = modelo.depth[indices]

    n = mu.shape[0]

    if n == 0:
        return None

    escalas = torch.exp(scale_raw)

    cos_t = torch.cos(theta_raw)
    sin_t = torch.sin(theta_raw)

    rotacion = torch.stack(
        [
            torch.stack([cos_t, -sin_t], dim=-1),
            torch.stack([sin_t, cos_t], dim=-1),
        ],
        dim=-2,
    )

    matriz_escala = torch.diag_embed(escalas)
    sigma = rotacion @ matriz_escala @ matriz_escala.transpose(-1, -2) @ rotacion.transpose(-1, -2)

    a = sigma[..., 0, 0]
    b = sigma[..., 0, 1]
    c = sigma[..., 1, 1]

    l00 = torch.sqrt(torch.clamp(a, min=1e-8))
    l10 = b / l00
    l11 = torch.sqrt(torch.clamp(c - l10 ** 2, min=1e-8))

    nuevas_mu = []

    for _ in range(2):
        z = torch.randn(n, 2, device=mu.device, dtype=mu.dtype)

        off_y = l00 * z[:, 0]
        off_x = l10 * z[:, 0] + l11 * z[:, 1]

        offset = torch.stack([off_y, off_x], dim=-1)
        nuevas_mu.append(mu + offset)

    mu_hijos = torch.cat(nuevas_mu, dim=0)

    nueva_scale_raw = scale_raw - math.log(factor_escala)

    scale_hijos = torch.cat([nueva_scale_raw, nueva_scale_raw], dim=0)
    theta_hijos = torch.cat([theta_raw, theta_raw], dim=0)
    opacity_hijos = torch.cat([opacity_raw, opacity_raw], dim=0)
    color_hijos = torch.cat([color_raw, color_raw], dim=0)
    depth_hijos = torch.cat([depth, depth], dim=0)

    return (
        mu_hijos,
        scale_hijos,
        theta_hijos,
        opacity_hijos,
        color_hijos,
        depth_hijos,
    )


@torch.no_grad()
def densificar(
    modelo,
    grad_promedio,
    grad_threshold,
    size_threshold,
    max_gaussianas,
    hacer_split=True,
):
    n = modelo.numero_gaussianas()

    mascara_grad = grad_promedio > grad_threshold

    if not mascara_grad.any():
        return None, "sin candidatos por gradiente"

    escalas = modelo.escalas()
    max_escala = escalas.max(dim=1)[0]

    mascara_clone = mascara_grad & (max_escala <= size_threshold)

    if hacer_split:
        mascara_split = mascara_grad & (max_escala > size_threshold)
    else:
        mascara_split = torch.zeros_like(mascara_grad)

    indices_clone = torch.nonzero(mascara_clone, as_tuple=False).squeeze(1)
    indices_split = torch.nonzero(mascara_split, as_tuple=False).squeeze(1)

    nuevos_netos = len(indices_clone) + len(indices_split)
    espacio = max_gaussianas - n

    if espacio <= 0:
        return None, "maximo de gaussianas alcanzado"

    if nuevos_netos > espacio:
        if len(indices_clone) > espacio:
            indices_clone = indices_clone[:espacio]
            indices_split = indices_split[:0]
        else:
            restante = espacio - len(indices_clone)
            indices_split = indices_split[:restante]

    mascara_mantener = torch.ones(n, dtype=torch.bool, device=modelo.mu.device)
    mascara_mantener[indices_split] = False

    resultado = aplicar_mascara(modelo, mascara_mantener)

    if len(indices_clone) > 0:
        nuevos_clone = clonar(modelo, indices_clone)
        resultado = concatenar(resultado, nuevos_clone)

    if len(indices_split) > 0:
        nuevos_split = dividir(modelo, indices_split)
        if nuevos_split is not None:
            resultado = concatenar(resultado, nuevos_split)

    msg = f"clone={len(indices_clone)} split={len(indices_split)}"

    return resultado, msg