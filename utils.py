"""
utils.py — Proyecto Atenea
Funciones compartidas por todos los módulos del pipeline.
"""

import json
import numpy as np


def cargar_config(path="config.json"):
    """Carga el archivo de configuración JSON."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def calcular_mse(senal_ref, senal_test):
    """Error Cuadrático Medio entre dos señales."""
    n = min(len(senal_ref), len(senal_test))
    return float(np.mean((senal_ref[:n] - senal_test[:n]) ** 2))


def calcular_sqnr(senal_orig, senal_recon):
    """
    Relación Señal a Ruido de Cuantización (SQNR) en dB.
    SQNR = 10·log10(E[x²] / E[(x - x̂)²])
    """
    potencia_senal = np.mean(senal_orig ** 2)
    potencia_ruido = np.mean((senal_orig - senal_recon) ** 2)
    if potencia_ruido < 1e-20:
        return np.inf
    return float(10 * np.log10(potencia_senal / potencia_ruido))


def calcular_ber(bits_tx, bits_rx):
    """Tasa de Error de Bit (BER). Ambos arrays son int 0/1."""
    n = min(len(bits_tx), len(bits_rx))
    if n == 0:
        return 0.0
    return float(np.sum(bits_tx[:n] != bits_rx[:n]) / n)


def calcular_enlace(cfg):
    """
    Presupuesto de enlace completo para ATENEA.

    Calcula FSPL, EIRP, P_rx, N₀ y Eb/N₀ real a partir de los parámetros
    físicos del enlace (config["enlace"]) y la tasa de bits de Lab 1.
    Retorna dict con todos los valores en dB y lineales.
    """
    en = cfg.get("enlace", {})
    fc_ghz   = en.get("frecuencia_ghz",  2.2)
    d_km     = en.get("distancia_km",    70000.0)
    p_tx_dbm = en.get("p_tx_dbm",        30.0)
    g_tx_dbi = en.get("g_tx_dbi",        7.0)
    g_rx_dbi = en.get("g_rx_dbi",        47.0)
    t_sys_k  = en.get("t_sys_k",         100.0)

    c1  = cfg["lab1"]
    rb_bps = int(c1["fs_sensor"]) * int(np.log2(int(c1["num_niveles"])))

    # Free-Space Path Loss: FSPL(dB) = 32.44 + 20log10(f_MHz) + 20log10(d_km)
    fspl_db = 32.44 + 20 * np.log10(fc_ghz * 1e3) + 20 * np.log10(d_km)

    # Transmitter
    eirp_dbm = p_tx_dbm + g_tx_dbi

    # Received power
    p_rx_dbm = eirp_dbm - fspl_db + g_rx_dbi
    p_rx_w   = 10 ** ((p_rx_dbm - 30) / 10)

    # Noise spectral density: N₀ = k·T_sys (dBm/Hz)
    k_boltzmann = 1.380649e-23
    n0_w_hz     = k_boltzmann * t_sys_k
    n0_dbm_hz   = 10 * np.log10(n0_w_hz) + 30

    # Eb/N₀
    rb_db       = 10 * np.log10(rb_bps)
    ebnodb_real = p_rx_dbm - rb_db - n0_dbm_hz

    return {
        "fc_ghz":       fc_ghz,
        "d_km":         d_km,
        "fspl_db":      fspl_db,
        "p_tx_dbm":     p_tx_dbm,
        "p_tx_w":       10 ** ((p_tx_dbm - 30) / 10),
        "g_tx_dbi":     g_tx_dbi,
        "eirp_dbm":     eirp_dbm,
        "g_rx_dbi":     g_rx_dbi,
        "p_rx_dbm":     p_rx_dbm,
        "p_rx_w":       p_rx_w,
        "t_sys_k":      t_sys_k,
        "n0_w_hz":      n0_w_hz,
        "n0_dbm_hz":    n0_dbm_hz,
        "rb_bps":       rb_bps,
        "rb_db":        rb_db,
        "ebnodb_real":  ebnodb_real,
        "estacion":     en.get("estacion_terrena", "CONAE"),
        "diametro_m":   en.get("diametro_antena_rx_m", 13.5),
    }
