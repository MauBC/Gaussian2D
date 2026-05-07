"""
Rasterizador diferenciable para gaussianas 2D.

Este archivo convierte un conjunto de gaussianas 2D en una imagen RGB. La logica
sigue la idea de Gaussian Splatting: las gaussianas se ordenan por profundidad,
se evalua su contribucion por pixel, se calcula alpha y luego se compone el color
usando transmitancia.

La funcion rasterizar_diferenciable se usa durante entrenamiento porque mantiene
el grafo de PyTorch y permite usar loss.backward().
"""

import torch

## PARA REMPLAZAR np.linalg.inv(covarianza), eso haciamos antes xd

def inversa_2x2(matriz):
    a = matriz[..., 0, 0]
    b = matriz[..., 0, 1]
    c = matriz[..., 1, 0]
    d = matriz[..., 1, 1]

    det = a * d - b * c

    inv = torch.stack(
        [
            torch.stack([d, -b], dim=-1),
            torch.stack([-c, a], dim=-1),
        ],
        dim=-2,
    )

    return inv / det.unsqueeze(-1).unsqueeze(-1)


def construir_covarianzas(scale_raw, theta_raw):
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

    escala = torch.diag_embed(escalas)

    sigma = rotacion @ escala @ escala.transpose(-1, -2) @ rotacion.transpose(-1, -2)

    return sigma


def rasterizar_diferenciable(modelo, alto, ancho):
    mu = modelo.mu
    scale_raw = modelo.scale_raw
    theta_raw = modelo.theta_raw
    opacity_raw = modelo.opacity_raw
    color_raw = modelo.color_raw
    depth = modelo.depth

    device = mu.device
    dtype = mu.dtype

    indices = torch.argsort(depth)

    sigma = construir_covarianzas(scale_raw, theta_raw)
    sigma_inv = inversa_2x2(sigma)

    opacidades = torch.sigmoid(opacity_raw)
    colores = torch.sigmoid(color_raw)

    mu_ordenado = mu[indices]
    sigma_inv_ordenado = sigma_inv[indices]
    opacidades_ordenado = opacidades[indices]
    colores_ordenado = colores[indices]

    filas = torch.arange(alto, device=device, dtype=dtype) + 0.5
    columnas = torch.arange(ancho, device=device, dtype=dtype) + 0.5

    rr, cc = torch.meshgrid(filas, columnas, indexing="ij")
    pixeles = torch.stack([rr, cc], dim=-1).reshape(-1, 2)

    ## REEMPLAZA EL ANTIGUO distancia_gausiana = pixel - centros[k]
    diff = pixeles.unsqueeze(1) - mu_ordenado.unsqueeze(0)

    tmp = torch.einsum("pni,nij->pnj", diff, sigma_inv_ordenado)
    ## ANTES SE HACIA exponencial = -0.5 * distancia_gausiana @ covarianzas[k] @ distancia_gausiana
    ## valor_gaussiana = np.exp(exponencial)
    
    exponente = -0.5 * (tmp * diff).sum(dim=-1)

    valor_gaussiano = torch.exp(exponente)
    ## ASI ERA ANTES: alfa = opacidades[k] * valor_gaussiana
    alpha = opacidades_ordenado.unsqueeze(0) * valor_gaussiano
    alpha = torch.clamp(alpha, max=0.99)

    log_uno_menos_alpha = torch.log(1.0 - alpha + 1e-10)
    log_transmitancia_inclusiva = torch.cumsum(log_uno_menos_alpha, dim=1)

    log_transmitancia = torch.cat(
        [
            torch.zeros_like(log_transmitancia_inclusiva[:, :1]),
            log_transmitancia_inclusiva[:, :-1],
        ],
        dim=1,
    )

    ## ANTES Color += colores[k] * alfa * transmitancia
    ## transmitancia *= (1.0 - alfa)

    transmitancia = torch.exp(log_transmitancia)

    pesos = (alpha * transmitancia).unsqueeze(-1)

    color_pixel = (pesos * colores_ordenado.unsqueeze(0)).sum(dim=1)

    imagen = color_pixel.reshape(alto, ancho, 3)

    return imagen


@torch.no_grad()
def rasterizar_inferencia(modelo, alto, ancho, alfa_min=1.0 / 255.0, alfa_max=0.99, t_min=1e-4):
    mu = modelo.mu
    device = mu.device
    dtype = mu.dtype

    indices = torch.argsort(modelo.depth)

    sigma = construir_covarianzas(modelo.scale_raw, modelo.theta_raw)
    sigma_inv = inversa_2x2(sigma)

    opacidades = torch.sigmoid(modelo.opacity_raw)
    colores = torch.sigmoid(modelo.color_raw)

    mu_ordenado = mu[indices]
    sigma_inv_ordenado = sigma_inv[indices]
    opacidades_ordenado = opacidades[indices]
    colores_ordenado = colores[indices]

    imagen = torch.zeros(alto, ancho, 3, device=device, dtype=dtype)

    for i in range(alto):
        for j in range(ancho):
            transmitancia = 1.0
            color_pixel = torch.zeros(3, device=device, dtype=dtype)
            pixel = torch.tensor([i + 0.5, j + 0.5], device=device, dtype=dtype)

            for k in range(mu_ordenado.shape[0]):
                d = pixel - mu_ordenado[k]
                exponente = -0.5 * d @ sigma_inv_ordenado[k] @ d

                if exponente > 0:
                    valor = 1.0
                else:
                    valor = float(torch.exp(exponente))

                alpha = float(opacidades_ordenado[k]) * valor

                if alpha < alfa_min:
                    continue

                if alpha > alfa_max:
                    alpha = alfa_max

                color_pixel = color_pixel + colores_ordenado[k] * (alpha * transmitancia)
                transmitancia = transmitancia * (1.0 - alpha)

                if transmitancia < t_min:
                    break

            imagen[i, j] = color_pixel

    return imagen