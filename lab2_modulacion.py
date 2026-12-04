"""
lab2_modulacion.py — Proyecto Atenea / Fase 2: Modulación y Conformación
=========================================================================
Parámetros del enunciado: Rb=10 kbps, sps=8, α=0.5
  BPSK (k=1): Rs = 10000 síms/s | fs_tx = 80 000 Hz | BW = 15 000 Hz
  QPSK (k=2): Rs =  5000 síms/s | fs_tx = 40 000 Hz | BW =  7 500 Hz

Análisis adicional (metodología del informe de referencia):
  - Barrido ISI vs SPS y span → justifica sps=8, span=8
  - Comparación visual de roll-off α → justifica α=0.5
  - BPSK (k=1) y QPSK (k=2): mismo Rb, distinto Rs y BW
"""

import argparse
import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

from utils import cargar_config


# ============================================================
# CONSTELACIONES
# ============================================================

CONST_BPSK      = np.array([1.0+0j, -1.0+0j], dtype=complex)
IDX2BITS_BPSK   = {0: "0", 1: "1"}

CONST_BPSK_ROT  = np.array([1+1j, -1-1j], dtype=complex) / np.sqrt(2)
IDX2BITS_BPSK_ROT = {0: "0", 1: "1"}

CONST_QPSK      = np.array([1.0+0j, 0+1.0j, 0-1.0j, -1.0+0j], dtype=complex)
IDX2BITS_QPSK   = {0: "00", 1: "01", 2: "10", 3: "11"}

CONST_QPSK_ROT  = np.array([1+1j, -1+1j, 1-1j, -1-1j], dtype=complex) / np.sqrt(2)
IDX2BITS_QPSK_ROT = {0: "00", 1: "01", 2: "10", 3: "11"}


# ============================================================
# MAPEO DE BITS → SÍMBOLOS
# ============================================================

def mapear_qpsk(bits, const, idx2b):
    """
    Bits uint8 → símbolos QPSK.
    """
    if len(bits) % 2:
        bits = np.append(bits, 0)
    idx = bits[0::2].astype(int) * 2 + bits[1::2].astype(int)
    return const[idx], idx2b


def mapear_bpsk(bits, const, idx2b):
    """
    Bits uint8 → símbolos BPSK.
    """
    idx = bits.astype(int)          # 0 o 1
    return const[idx], idx2b


# ============================================================
# FILTRO RRC
# ============================================================

def crear_filtro_rrc(sps, n_simbolos, alpha):
    """
    Coeficientes del filtro Root-Raised Cosine (normalizado a energía unitaria).
    Maneja correctamente los casos singulares en t=0 y t=±1/(4α).
    """
    N   = sps * n_simbolos + 1
    idx = np.arange(N) - N // 2
    t   = idx / sps

    # Identificar posiciones singulares antes de dividir
    mask_cero = (t == 0)
    mask_esp  = np.zeros(N, dtype=bool)
    if alpha > 0:
        t_esp      = 1.0 / (4 * alpha)
        mask_esp   = np.abs(np.abs(t) - t_esp) < 1e-8
        val_esp    = (alpha / np.sqrt(2)) * (
            (1 + 2/np.pi) * np.sin(np.pi / (4*alpha)) +
            (1 - 2/np.pi) * np.cos(np.pi / (4*alpha)))

    mask_normal = ~mask_cero & ~mask_esp
    h = np.zeros(N)

    t_n = t[mask_normal]
    num = np.sin(np.pi*t_n*(1-alpha)) + 4*alpha*t_n*np.cos(np.pi*t_n*(1+alpha))
    den = np.pi * t_n * (1 - (4*alpha*t_n)**2)
    h[mask_normal] = num / den

    h[mask_cero] = 1 - alpha + 4*alpha/np.pi
    if alpha > 0 and mask_esp.any():
        h[mask_esp] = val_esp

    h /= np.sqrt(np.sum(h**2))
    return h


# ============================================================
# SOBREMUESTREO
# ============================================================

def sobremuestrear(simbolos, sps):
    """Inserta sps-1 ceros entre cada símbolo."""
    up = np.zeros(len(simbolos) * sps, dtype=complex)
    up[::sps] = simbolos
    return up


# ============================================================
# BARRIDO ISI vs SPS y SPAN
# ============================================================

def calcular_isi_db(sps, span, alpha):
    """
    Nivel de ISI residual del sistema (RRC∗RRC = RC) en dB.
    Se evalúa como: ISI = max(|p[k≠0]|) / |p[0]|  en instantes de símbolo.
    """
    h  = crear_filtro_rrc(sps, span, alpha)
    rc = np.convolve(h, h)
    c  = len(rc) // 2

    # Muestras en t = k·Ts (k = -span..+span, k≠0)
    ks   = np.arange(-span, span + 1)
    idxs = c + ks * sps
    idxs = idxs[(idxs >= 0) & (idxs < len(rc))]

    p = rc[idxs]
    p0_idx = np.argmin(np.abs(idxs - c))
    p0     = p[p0_idx]
    isi_lin = np.max(np.abs(np.delete(p, p0_idx))) / (np.abs(p0) + 1e-30)
    return float(20 * np.log10(isi_lin + 1e-15))


def barrido_isi(cfg_lab2, alpha=None):
    """
    Barre todas las combinaciones (sps, span) del config y retorna:
    dict con keys (sps, span) → nivel ISI en dB.
    """
    if alpha is None:
        alpha = cfg_lab2["alpha"]
    sps_list  = cfg_lab2["sps_barrido"]
    span_list = cfg_lab2["span_barrido"]

    resultados = {}
    for sps in sps_list:
        for span in span_list:
            resultados[(sps, span)] = calcular_isi_db(sps, span, alpha)
    return resultados, sps_list, span_list


# ============================================================
# PIPELINE TX (una modulación)
# ============================================================

def run_lab2(bits_array, cfg, modulacion="QPSK"):
    """
    Pipeline completo del Laboratorio 2 para una modulación dada.

    Rb = 10 kbps fijo (enunciado). Rs = Rb / k.
    BPSK (k=1): Rs=10000, BW=15000 Hz.
    QPSK (k=2): Rs=5000,  BW=7500  Hz.

    Retorna dict con señal IQ, filtro RRC, métricas, etc.
    """
    c2    = cfg["lab2"]
    sps   = c2["sps"]
    alpha = c2["alpha"]
    span  = c2["filter_len_simbolos"]

    # --- Tasas ---
    # Nuevo paradigma: Ancho de banda fijo
    BW      = c2.get("ancho_de_banda_hz", 20000)
    k       = 1 if "BPSK" in modulacion else 2
    Rs      = BW / (1 + alpha)
    Rb      = Rs * k
    fs_tx   = Rs * sps

    # --- Mapeo ---
    if modulacion == "BPSK":
        simbolos_tx, idx2bits = mapear_bpsk(bits_array, CONST_BPSK, IDX2BITS_BPSK)
        const = CONST_BPSK
    elif modulacion == "BPSK_ROT":
        simbolos_tx, idx2bits = mapear_bpsk(bits_array, CONST_BPSK_ROT, IDX2BITS_BPSK_ROT)
        const = CONST_BPSK_ROT
    elif modulacion == "QPSK":
        simbolos_tx, idx2bits = mapear_qpsk(bits_array, CONST_QPSK, IDX2BITS_QPSK)
        const = CONST_QPSK
    elif modulacion == "QPSK_ROT":
        simbolos_tx, idx2bits = mapear_qpsk(bits_array, CONST_QPSK_ROT, IDX2BITS_QPSK_ROT)
        const = CONST_QPSK_ROT

    print(f"[Lab 2 / {modulacion}] Rs={Rs:.0f} síms/s | fs_tx={fs_tx:.0f} Hz | "
          f"BW={BW:.0f} Hz | {len(bits_array)} bits → {len(simbolos_tx)} símbolos")

    # --- Filtro RRC y convolución ---
    h_rrc   = crear_filtro_rrc(sps, span, alpha)
    up      = sobremuestrear(simbolos_tx, sps)
    full    = np.convolve(up, h_rrc, mode="full")
    delay   = (len(h_rrc) - 1) // 2
    sig_iq  = full[delay: delay + len(up)]

    std = np.std(sig_iq)
    if std > 0:
        sig_iq /= std

    return {
        "modulacion":       modulacion,
        "simbolos_tx":      simbolos_tx,
        "const":            const,
        "idx2bits":         idx2bits,
        "signal_iq":        sig_iq,
        "h_rrc":            h_rrc,
        "Rs":               Rs,
        "Rb":               Rb,
        "fs_tx":            fs_tx,
        "BW":               BW,
        "sps":              sps,
        "alpha":            alpha,
        "k":                k,
    }


# ============================================================
# EJECUCIÓN DIRECTA (Lab 1 + Lab 2)
# ============================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.json")
    args = parser.parse_args()
    cfg = cargar_config(args.config)
    np.random.seed(cfg["semilla"])
    from lab1_fuente import run_lab1
    lab1 = run_lab1(cfg)
    lab2_bpsk = run_lab2(lab1["trama_scrambled"], cfg, "BPSK")
    lab2_qpsk = run_lab2(lab1["trama_scrambled"], cfg, "QPSK")
    from plots import Graficador
    g = Graficador(cfg)
    g.lab1(lab1)
    g.lab2(lab1, lab2_bpsk, lab2_qpsk)
    g.mostrar()
