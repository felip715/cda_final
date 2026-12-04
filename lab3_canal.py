"""
lab3_canal.py — Proyecto Atenea / Fase 3: Canal y Recepción Óptima
===================================================================
Parámetros del enunciado: AWGN, Eb/N0 = 0-10 dB, Hard Decision ML.
Analiza BPSK y QPSK en paralelo para comparación de desempeño.
"""

import argparse
import numpy as np
from scipy.special import erfc
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

from utils import cargar_config, calcular_ber, calcular_enlace
from lab2_modulacion import CONST_BPSK, CONST_QPSK, IDX2BITS_BPSK, IDX2BITS_QPSK


# ============================================================
# 1. CANAL AWGN
# ============================================================

def canal_awgn(signal_iq, ebnodb, k, sps, rng):
    """
    Añade AWGN complejo a la señal IQ normalizada (std=1).

    EsNo = EbNo * k
    σ_por_dim = √(sps / (2·EsNo))
    """
    EbNo_lin = 10 ** (ebnodb / 10)
    EsNo_lin = EbNo_lin * k
    sigma    = np.sqrt(sps / (2 * EsNo_lin))
    ruido    = sigma * (rng.standard_normal(len(signal_iq))
                        + 1j * rng.standard_normal(len(signal_iq)))
    return signal_iq + ruido


# ============================================================
# 2. FILTRO ACOPLADO
# ============================================================

def filtro_acoplado(senal_ruidosa, h_rrc):
    """
    Matched filter: mismo RRC que el transmisor.
    RRC(TX) * RRC(RX) = RC → ISI=0 en instantes óptimos.
    """
    full  = np.convolve(senal_ruidosa, h_rrc, mode="full")
    delay = (len(h_rrc) - 1) // 2
    return full[delay: delay + len(senal_ruidosa)]


# ============================================================
# 3. SUBMUESTREO Y DECISIÓN
# ============================================================

def submuestrear(senal, sps):
    """Una muestra por símbolo en el instante óptimo."""
    return senal[::sps]


def decidir(rx_sym, const):
    """
    Decisión ML por mínima distancia euclidiana al cuadrado.
    Válida para BPSK y QPSK en canal AWGN.
    """
    dist    = np.abs(rx_sym[:, None] - const[None, :]) ** 2
    indices = np.argmin(dist, axis=1)
    return indices


def indices_a_bits(indices, idx2bits, k):
    """Convierte índices de decisión a array uint8 de bits."""
    cadena = "".join(idx2bits[int(i)] for i in indices)
    return np.frombuffer(cadena.encode(), dtype=np.uint8) - ord("0")


# ============================================================
# 4. DESCRAMBLING PRBS-7
# ============================================================

def _prbs7_sequence(n_bits, seed):
    """
    Genera n_bits de secuencia PRBS-7 (polinomio x^7+x^6+1).
    Idéntico al scrambler de lab1_fuente para garantizar consistencia.
    """
    estado = np.array([(int(seed) >> i) & 1 for i in range(6, -1, -1)], dtype=np.uint8)
    out = np.empty(n_bits, dtype=np.uint8)
    for k in range(n_bits):
        out[k]    = estado[6]
        fb        = estado[6] ^ estado[5]
        estado[1:] = estado[:-1]
        estado[0]  = fb
    return out


def descramble_prbs7(bits_rx, seed):
    """
    Descrambling aditivo XOR con la misma PRBS-7.
    El scrambler es su propia inversa (XOR idempotente).
    """
    prbs = _prbs7_sequence(len(bits_rx), seed)
    return (bits_rx ^ prbs).astype(np.uint8)


# ============================================================
# 5. BER TEÓRICA
# ============================================================

def ber_teorica_qpsk_bpsk(ebnodb_arr):
    """
    BER teórica de BPSK y QPSK con codificación Gray en AWGN:
        BER = (1/2)·erfc(√(Eb/N0))
    Ambas modulaciones tienen la MISMA expresión (misma eficiencia energética por bit).
    """
    EbNo_lin = 10 ** (ebnodb_arr / 10)
    return 0.5 * erfc(np.sqrt(EbNo_lin))


# ============================================================
# 6. PIPELINE COMPLETO PARA UN Eb/N0 (visualización + decisión)
# ============================================================

def recibir_pipeline_visual(lab2, ebnodb, prbs_seed, semilla_offset=0):
    """
    Pipeline RX completo con señales intermedias para visualización.

    Retorna dict con:
      senal_ruidosa  — señal IQ tras AWGN
      senal_filtrada — tras filtro acoplado RRC
      rx_sym         — submuestreado (pre-decisión, pre-normalización)
      rx_norm        — normalizado a escala de la constelación
      bits_rx_scram  — bits decodificados (todavía scrambled)
      bits_rx_descram — bits tras descrambling PRBS-7
    """
    rng    = np.random.default_rng(semilla_offset + 999)
    sig    = lab2["signal_iq"]
    h      = lab2["h_rrc"]
    sps    = lab2["sps"]
    k      = lab2["k"]
    n_sym  = len(lab2["simbolos_tx"])
    const  = lab2["const"]
    idx2b  = lab2["idx2bits"]

    ruidosa  = canal_awgn(sig, ebnodb, k, sps, rng)
    filtrada = filtro_acoplado(ruidosa, h)
    rx_sym   = submuestrear(filtrada, sps)[:n_sym]

    p_rx    = np.mean(np.abs(rx_sym) ** 2)
    p_const = np.mean(np.abs(const) ** 2)
    rx_norm = rx_sym * np.sqrt(p_const / (p_rx + 1e-30))

    bits_rx_scram  = indices_a_bits(decidir(rx_norm, const), idx2b, k)
    bits_rx_descram = descramble_prbs7(bits_rx_scram, prbs_seed)

    return {
        "senal_ruidosa":   ruidosa,
        "senal_filtrada":  filtrada,
        "rx_sym":          rx_sym,
        "rx_norm":         rx_norm,
        "bits_rx_scram":   bits_rx_scram,
        "bits_rx_descram": bits_rx_descram,
    }


def recibir_punto(lab2, ebnodb, semilla_offset=0):
    """
    Recepción completa para un único Eb/N0.
    Retorna simbolos recibidos normalizados (para graficar constelación).
    """
    rng     = np.random.default_rng(semilla_offset + 999)
    sig     = lab2["signal_iq"]
    h       = lab2["h_rrc"]
    sps     = lab2["sps"]
    k       = lab2["k"]
    n_sym   = len(lab2["simbolos_tx"])
    const   = lab2["const"]
    idx2b   = lab2["idx2bits"]

    ruidosa    = canal_awgn(sig, ebnodb, k, sps, rng)
    filtrada   = filtro_acoplado(ruidosa, h)
    rx_raw     = submuestrear(filtrada, sps)[:n_sym]

    p_rx    = np.mean(np.abs(rx_raw)**2)
    p_const = np.mean(np.abs(const)**2)
    rx_norm = rx_raw * np.sqrt(p_const / (p_rx + 1e-30))

    bits_rx = indices_a_bits(decidir(rx_norm, const), idx2b, k)
    return rx_norm, bits_rx


# ============================================================
# 7. BARRIDO BER
# ============================================================

def _ber_una_mod(lab2, ebnodb_arr, semilla_base, bits_orig=None, prbs_seed=None):
    """Ejecuta el barrido BER para una modulación ya procesada.

    Si se proporcionan bits_orig y prbs_seed, calcula BER sobre bits
    descrambleados comparados con los bits originales pre-scrambling.
    De lo contrario compara bits scrambled TX vs RX (equivalente).
    """
    sig   = lab2["signal_iq"]
    h     = lab2["h_rrc"]
    sps   = lab2["sps"]
    k     = lab2["k"]
    const = lab2["const"]
    n_sym = len(lab2["simbolos_tx"])
    idx2b = lab2["idx2bits"]

    # Bits TX de referencia (desde índices de los símbolos transmitidos)
    idx_tx  = np.array([np.argmin(np.abs(const - s)) for s in lab2["simbolos_tx"]])
    bits_tx = indices_a_bits(idx_tx, idx2b, k)

    ber_sim = np.zeros(len(ebnodb_arr))
    for i, ebnodb in enumerate(ebnodb_arr):
        rng = np.random.default_rng(semilla_base + i * 7 + 13)
        ruidosa  = canal_awgn(sig, ebnodb, k, sps, rng)
        filtrada = filtro_acoplado(ruidosa, h)
        rx_raw   = submuestrear(filtrada, sps)[:n_sym]
        p_rx     = np.mean(np.abs(rx_raw)**2)
        p_const  = np.mean(np.abs(const)**2)
        rx_norm  = rx_raw * np.sqrt(p_const / (p_rx + 1e-30))
        bits_rx  = indices_a_bits(decidir(rx_norm, const), idx2b, k)

        if bits_orig is not None and prbs_seed is not None:
            # BER sobre bits descrambleados vs bits originales
            bits_rx_d = descramble_prbs7(bits_rx, prbs_seed)
            n_cmp = min(len(bits_orig), len(bits_rx_d))
            ber_sim[i] = calcular_ber(bits_orig[:n_cmp], bits_rx_d[:n_cmp])
        else:
            ber_sim[i] = calcular_ber(bits_tx, bits_rx)
    return ber_sim


def run_lab3(l2_bpsk, l2_bpsk_rot, l2_qpsk, l2_qpsk_rot, cfg,
             semilla=None, bits_orig=None):
    """
    Ejecuta Lab 3 completo para los 4 esquemas.

    bits_orig: bits antes del scrambling (lab1["bits_unip"]).
               Si se pasa, BER se calcula sobre bits descrambleados.
    """
    if semilla is None:
        semilla = cfg["semilla"]
    c3 = cfg["lab3"]
    prbs_seed = cfg["lab1"]["prbs_semilla"]

    # Presupuesto de enlace real (ATENEA)
    enlace = calcular_enlace(cfg)

    ebnodb_arr   = np.linspace(c3["ebnodb_min"], c3["ebnodb_max"], c3["num_puntos_ber"])
    ebnodb_const  = c3["ebnodb_constelacion"]
    ebnodb_comp   = c3.get("ebnodb_comparacion", [2.0, 5.0, 8.0])
    
    # Ajustes para QPSK
    ebnodb_const_qpsk = ebnodb_const - 10 * np.log10(2)
    ebnodb_comp_qpsk  = [eb - 10 * np.log10(2) for eb in ebnodb_comp]

    # ── Constelaciones recibidas (para visualización) ──────────
    rx_bpsk_4db, _     = recibir_punto(l2_bpsk, ebnodb_const, semilla_offset=semilla)
    rx_bpsk_rot_4db, _ = recibir_punto(l2_bpsk_rot, ebnodb_const, semilla_offset=semilla + 1)
    rx_qpsk_4db, _     = recibir_punto(l2_qpsk, ebnodb_const_qpsk, semilla_offset=semilla + 2)
    rx_qpsk_rot_4db, _ = recibir_punto(l2_qpsk_rot, ebnodb_const_qpsk, semilla_offset=semilla + 3)

    # ── Pipeline visual con señales intermedias ─────────────────
    vis_bpsk     = recibir_pipeline_visual(l2_bpsk,     ebnodb_const, prbs_seed, semilla_offset=semilla)
    vis_qpsk_rot = recibir_pipeline_visual(l2_qpsk_rot, ebnodb_const_qpsk, prbs_seed, semilla_offset=semilla + 3)

    # ── Comparación multi-N₀ (3 puntos: bajo, medio, alto) ─────
    vis_bpsk_comp = [
        recibir_pipeline_visual(l2_bpsk, eb, prbs_seed, semilla_offset=semilla + 100 + i)
        for i, eb in enumerate(ebnodb_comp)
    ]
    vis_qpsk_rot_comp = [
        recibir_pipeline_visual(l2_qpsk_rot, eb, prbs_seed, semilla_offset=semilla + 200 + i)
        for i, eb in enumerate(ebnodb_comp_qpsk)
    ]

    # ── Barrido BER ─────────────────────────────────────────────
    ber_bpsk     = _ber_una_mod(l2_bpsk,     ebnodb_arr, semilla)
    ber_bpsk_rot = _ber_una_mod(l2_bpsk_rot, ebnodb_arr, semilla + 10)
    ber_qpsk     = _ber_una_mod(l2_qpsk,     ebnodb_arr, semilla + 20)
    ber_qpsk_rot = _ber_una_mod(l2_qpsk_rot, ebnodb_arr, semilla + 30)

    ber_teo = ber_teorica_qpsk_bpsk(ebnodb_arr)

    return {
        # BER curves
        "ebnodb_arr":          ebnodb_arr,
        "ber_bpsk":            ber_bpsk,
        "ber_bpsk_rot":        ber_bpsk_rot,
        "ber_qpsk":            ber_qpsk,
        "ber_qpsk_rot":        ber_qpsk_rot,
        "ber_teo":             ber_teo,
        # Constelaciones recibidas (símbolos normalizados)
        "rx_bpsk_4db":         rx_bpsk_4db,
        "rx_bpsk_rot_4db":     rx_bpsk_rot_4db,
        "rx_qpsk_4db":         rx_qpsk_4db,
        "rx_qpsk_rot_4db":     rx_qpsk_rot_4db,
        "ebnodb_constelacion": ebnodb_const,
        # Señales intermedias para visualización del pipeline
        "senal_ruidosa_bpsk":     vis_bpsk["senal_ruidosa"],
        "senal_filtrada_bpsk":    vis_bpsk["senal_filtrada"],
        "rx_sym_bpsk":            vis_bpsk["rx_sym"],
        "bits_rx_descram_bpsk":   vis_bpsk["bits_rx_descram"],
        "senal_ruidosa_qpsk_rot":  vis_qpsk_rot["senal_ruidosa"],
        "senal_filtrada_qpsk_rot": vis_qpsk_rot["senal_filtrada"],
        "rx_sym_qpsk_rot":         vis_qpsk_rot["rx_sym"],
        "bits_rx_scram_bpsk":     vis_bpsk["bits_rx_scram"],
        "bits_rx_scram_qpsk_rot": vis_qpsk_rot["bits_rx_scram"],
        "bits_rx_descram_qpsk_rot": vis_qpsk_rot["bits_rx_descram"],
        # Multi-N₀ comparison pipelines
        "ebnodb_comparacion":       ebnodb_comp,
        "vis_bpsk_comp":            vis_bpsk_comp,
        "vis_qpsk_rot_comp":        vis_qpsk_rot_comp,
        # Presupuesto de enlace real
        "enlace":                   enlace,
    }


# ============================================================
# EJECUCIÓN DIRECTA
# ============================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.json")
    args = parser.parse_args()
    cfg = cargar_config(args.config)
    np.random.seed(cfg["semilla"])
    from lab1_fuente import run_lab1
    from lab2_modulacion import run_lab2
    lab1 = run_lab1(cfg)
    lab2_bpsk     = run_lab2(lab1["trama_scrambled"], cfg, "BPSK")
    lab2_bpsk_rot = run_lab2(lab1["trama_scrambled"], cfg, "BPSK_ROT")
    lab2_qpsk     = run_lab2(lab1["trama_scrambled"], cfg, "QPSK")
    lab2_qpsk_rot = run_lab2(lab1["trama_scrambled"], cfg, "QPSK_ROT")
    lab3 = run_lab3(lab2_bpsk, lab2_bpsk_rot, lab2_qpsk, lab2_qpsk_rot, cfg,
                    bits_orig=lab1["bits_unip"])
    from plots import Graficador
    g = Graficador(cfg)
    g.lab1(lab1)
    g.lab2(lab1, lab2_bpsk, lab2_bpsk_rot, lab2_qpsk, lab2_qpsk_rot, lab3)
    g.mostrar()
