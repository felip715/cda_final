"""
lab1_fuente.py — Proyecto Atenea / Fase 1: Acondicionamiento de la Fuente
==========================================================================
Pipeline del Laboratorio 1 (parámetros del prompt inicial):
  fs = 1000 Hz | duración = 2 s | L = 256 niveles | PRBS x^7+x^6+1

Barridos incluidos (metodología de análisis):
  - MSE + SQNR vs μ → selección automática del μ óptimo
"""

import argparse
import numpy as np
from utils import cargar_config, calcular_mse, calcular_sqnr


# ============================================================
# 1. SEÑAL DOSÍMETRO ESPACIAL
# ============================================================

def generar_dosimetro(cfg_lab1, semilla=42):
    """
    Señal sintética de dosímetro espacial:
      - Fondo: ruido gaussiano de baja amplitud.
      - Impactos: proceso de Poisson con decaimiento exponencial.
    Retorna (t, señal normalizada en [-1, 1]).
    """
    rng = np.random.default_rng(semilla)
    fs, dur = cfg_lab1["fs_sensor"], cfg_lab1["duracion_s"]
    sigma    = cfg_lab1["ruido_gaussiano_sigma"]
    lam      = cfg_lab1["poisson_tasa"]
    tau_s    = cfg_lab1["decaimiento_tau_s"]

    N = int(fs * dur)
    t = np.linspace(0, dur, N, endpoint=False)
    tau = max(int(tau_s * fs), 1)

    senal = rng.normal(0.0, sigma, N)

    n_ev = rng.poisson(lam * dur)
    if n_ev > 0:
        tiempos    = np.sort(rng.integers(0, N, size=n_ev))
        amplitudes = rng.exponential(scale=cfg_lab1.get("impacto_amplitud_media", 1.0), size=n_ev)
        for t0, A in zip(tiempos, amplitudes):
            k = np.arange(N - t0)
            senal[t0:] += A * np.exp(-k / tau)

    mn = np.min(senal)
    if mn < 0:
        senal -= mn
        
    mx = np.max(senal)
    if mx > 0:
        senal /= mx
    return t, senal


# ============================================================
# 2. LEY-μ
# ============================================================

def comprimir_mu(s, mu):
    """y = sign(x)·ln(1+μ|x|)/ln(1+μ)"""
    return np.sign(s) * np.log1p(mu * np.abs(s)) / np.log1p(mu)


def expandir_mu(s, mu):
    """Inversa: x = sign(y)·[(1+μ)^|y| - 1]/μ"""
    return np.sign(s) * ((1 + mu) ** np.abs(s) - 1) / mu


# ============================================================
# 3. LEY-μ UNIPOLAR (señal estrictamente positiva [0, 1])
# ============================================================

def comprimir_mu_unipolar(s, mu):
    """
    Compresión Ley-μ para señales en [0, 1].
    y = ln(1 + μ·x) / ln(1 + μ)   →   mapea [0,1] → [0,1].
    Sin sign(x) ni |x|: aprovecha los L niveles solo en el semiplano positivo.
    """
    return np.log1p(mu * np.clip(s, 0, 1)) / np.log1p(mu)


def expandir_mu_unipolar(y, mu):
    """
    Inversa de comprimir_mu_unipolar.
    x = [(1+μ)^y - 1] / μ
    """
    return ((1 + mu) ** np.clip(y, 0, 1) - 1) / mu


def cuantizar_unipolar(senal_comp, L=256):
    """
    Cuantización uniforme en el rango [0, 1].
    Aprovecha los L niveles completos en el segmento positivo:
      paso_q = 1/(L-1)  vs.  2/(L-1) del caso bipolar aplicado a [0,1].
    → resolución efectiva doble con el mismo número de bits.
    Retorna (indices uint8, recon_comp [0,1], bits uint8 0/1).
    """
    idx        = np.clip(np.round(senal_comp * (L - 1)).astype(int), 0, L - 1).astype(np.uint8)
    recon_comp = idx.astype(float) / (L - 1)
    bits       = np.unpackbits(idx)
    return idx, recon_comp, bits


# ============================================================
# 4. BARRIDO MSE + SQNR vs μ
# ============================================================

def barrido_mse_sqnr(senal_orig, cfg_lab1):
    """
    Barre μ de mu_min a mu_max calculando MSE y SQNR.
    Selección automática:
      μ_opt = argmin(MSE) = argmax(SQNR).
    Si el MSE mínimo < 1e-4 (señal ya casi plana), fija μ=255.

    Retorna (mu_vals, mse_vals, sqnr_vals, mu_optimo).
    """
    L    = cfg_lab1["num_niveles"]
    mu_v = np.arange(cfg_lab1["mu_min"], cfg_lab1["mu_max"] + 1, dtype=float)

    mse_v  = np.empty(len(mu_v))
    sqnr_v = np.empty(len(mu_v))

    for i, mu in enumerate(mu_v):
        comp   = comprimir_mu(senal_orig, mu)
        idx    = np.clip(np.round((comp + 1) / 2 * (L - 1)).astype(int), 0, L - 1)
        recon  = expandir_mu(2 * (idx / (L - 1)) - 1, mu)
        senal_pos = np.clip(senal_orig, 0, 1)
        mse_v[i]  = calcular_mse(senal_pos, recon)
        sqnr_v[i] = calcular_sqnr(senal_pos, recon)

    # μ óptimo = el que minimiza el MSE (sin condiciones forzadas).
    # Para el dosímetro espacial (picos raros de alta amplitud) el óptimo
    # tiende a ser μ bajo: la ley-μ concentra niveles cerca de 0 y perjudica
    # la resolución de los picos, por eso la cuantización uniforme (μ→1) gana.
    mu_opt = float(mu_v[np.argmin(mse_v)])

    return mu_v, mse_v, sqnr_v, mu_opt


def barrido_mse_sqnr_unipolar(senal_orig, cfg_lab1):
    L    = cfg_lab1["num_niveles"]
    mu_v = np.arange(cfg_lab1["mu_min"], cfg_lab1["mu_max"] + 1, dtype=float)

    mse_v  = np.empty(len(mu_v))
    sqnr_v = np.empty(len(mu_v))
    
    senal_pos = np.clip(senal_orig, 0, 1)

    for i, mu in enumerate(mu_v):
        comp   = comprimir_mu_unipolar(senal_pos, mu)
        _, recon_comp, _ = cuantizar_unipolar(comp, L)
        recon = expandir_mu_unipolar(recon_comp, mu)
        mse_v[i]  = calcular_mse(senal_pos, recon)
        sqnr_v[i] = calcular_sqnr(senal_pos, recon)

    mu_opt = float(mu_v[np.argmin(mse_v)])

    return mu_v, mse_v, sqnr_v, mu_opt


# ============================================================
# 4. BARRIDO MSE + SQNR vs L (rendimientos decrecientes)
# ============================================================

def barrido_niveles_L(senal_orig, mu_optimo, mu_optimo_unip, L_vals=None):
    """
    Barre L (lista configurable) con mu_optimo fijo.
    Para cada L calcula MSE y SQNR para cuantización:
      - Uniforme (sin compresión)
      - No uniforme (Ley-μ con mu_optimo bipolar)
      - No uniforme (Ley-μ con mu_optimo unipolar)
    Retorna (L_vals, mse_uni, sqnr_uni, mse_nuni, sqnr_nuni, mse_unip, sqnr_unip).
    """
    if L_vals is None:
        L_vals = [16, 32, 64, 128, 256, 512]
    mse_uni   = []
    sqnr_uni  = []
    mse_nuni  = []
    sqnr_nuni = []
    mse_unip  = []
    sqnr_unip = []

    comp = comprimir_mu(senal_orig, mu_optimo)
    senal_pos = np.clip(senal_orig, 0, 1)
    comp_unip = comprimir_mu_unipolar(senal_pos, mu_optimo_unip)

    for L in L_vals:
        # ── Uniforme ──────────────────────────────────────────
        idx_u  = np.clip(np.round((senal_orig + 1) / 2 * (L - 1)).astype(int), 0, L - 1)
        recon_u = 2 * (idx_u.astype(float) / (L - 1)) - 1
        mse_uni.append(calcular_mse(senal_pos, recon_u))
        sqnr_uni.append(calcular_sqnr(senal_pos, recon_u))

        # ── No uniforme (Ley-μ Bipolar) ───────────────────────
        idx_n      = np.clip(np.round((comp + 1) / 2 * (L - 1)).astype(int), 0, L - 1)
        recon_comp = 2 * (idx_n.astype(float) / (L - 1)) - 1
        recon_n    = expandir_mu(recon_comp, mu_optimo)
        mse_nuni.append(calcular_mse(senal_pos, recon_n))
        sqnr_nuni.append(calcular_sqnr(senal_pos, recon_n))

        # ── No uniforme (Ley-μ Unipolar) ──────────────────────
        idx_unip_int = np.clip(np.round(comp_unip * (L - 1)).astype(int), 0, L - 1)
        recon_comp_unip = idx_unip_int.astype(float) / (L - 1)
        recon_unip = expandir_mu_unipolar(recon_comp_unip, mu_optimo_unip)
        mse_unip.append(calcular_mse(senal_pos, recon_unip))
        sqnr_unip.append(calcular_sqnr(senal_pos, recon_unip))

    return L_vals, mse_uni, sqnr_uni, mse_nuni, sqnr_nuni, mse_unip, sqnr_unip


# ============================================================
# 5. CUANTIZACIÓN
# ============================================================

def cuantizar(senal_comp, L=256):
    """
    Cuantización uniforme a L niveles en [-1, 1].
    Usada sobre la señal ya comprimida con μ-law.
    Retorna (indices uint8, recon_comp, bits uint8 0/1).
    """
    idx        = np.clip(np.round((senal_comp + 1) / 2 * (L - 1)).astype(int), 0, L - 1).astype(np.uint8)
    recon_comp = 2 * (idx.astype(float) / (L - 1)) - 1
    bits       = np.unpackbits(idx)
    return idx, recon_comp, bits


def cuantizar_directo(senal, L=256):
    """
    Cuantización UNIFORME directa sobre la señal original (sin compresión μ-law).
    Retorna (indices uint8, señal_reconstruida, bits uint8 0/1).
    """
    idx   = np.clip(np.round((senal + 1) / 2 * (L - 1)).astype(int), 0, L - 1).astype(np.uint8)
    recon = 2 * (idx.astype(float) / (L - 1)) - 1
    bits  = np.unpackbits(idx)
    return idx, recon, bits


def calcular_entropia(bits_array):
    """
    Entropía de Shannon de una secuencia binaria.
    H = -p0·log2(p0) - p1·log2(p1)   [bits/símbolo]
    H=1 cuando p(0)=p(1)=0.5 (máxima aleatoriedad).
    """
    n  = len(bits_array)
    if n == 0:
        return 0.0, 0.5, 0.5
    p1 = float(np.sum(bits_array)) / n
    p0 = 1.0 - p1
    eps = 1e-15
    H  = -(p0 * np.log2(p0 + eps) + p1 * np.log2(p1 + eps))
    return float(H), float(p0), float(p1)


# ============================================================
# 5. TEXTO ASCII → BITS
# ============================================================

def texto_a_bits(texto):
    """ASCII string → array uint8 de 0/1 (8 bits por carácter)."""
    return np.unpackbits(np.frombuffer(texto.encode("ascii"), dtype=np.uint8))


# ============================================================
# 6. SCRAMBLER PRBS-7 (x^7 + x^6 + 1)
# ============================================================

def scrambler_prbs7(bits, semilla=85):
    """
    Scrambler aditivo XOR con LFSR de 7 bits.
    Polinomio x^7+x^6+1 → realimentación = estado[6] XOR estado[5].
    Semilla 85 = 0b1010101 evita el estado nulo.
    """
    n     = len(bits)
    prbs  = np.empty(n, dtype=np.uint8)
    estado = np.array([(semilla >> i) & 1 for i in range(6, -1, -1)], dtype=np.uint8)

    for k in range(n):
        prbs[k]   = estado[6]
        fb        = estado[6] ^ estado[5]
        estado[1:] = estado[:-1]
        estado[0]  = fb

    return bits ^ prbs


# ============================================================
# 7. PIPELINE ORQUESTADOR
# ============================================================

def run_lab1(cfg, semilla=None):
    """
    Ejecuta Lab 1 completo y retorna dict con todas las variables.
    """
    if semilla is None:
        semilla = cfg["semilla"]
    c1 = cfg["lab1"]

    print("[Lab 1] Generando señal dosímetro espacial...")
    t, senal_orig = generar_dosimetro(c1, semilla=semilla)

    print("[Lab 1] Barrido MSE + SQNR vs μ (255 iteraciones)...")
    mu_vals, mse_vals, sqnr_vals, mu_optimo = barrido_mse_sqnr(senal_orig, c1)
    mu_vals_u, mse_vals_u, sqnr_vals_u, mu_optimo_unip = barrido_mse_sqnr_unipolar(senal_orig, c1)

    i_opt = np.argmin(mse_vals)
    print(f"[Lab 1] μ óptimo bipolar seleccionado: {mu_optimo:.0f}  "
          f"(MSE={mse_vals[i_opt]:.2e}, SQNR={sqnr_vals[i_opt]:.1f} dB)")
    print(f"[Lab 1] μ óptimo unipolar: {mu_optimo_unip:.0f}")
    print(f"[Lab 1] Nota: para señal de dosímetro (picos raros) la cuantización "
          f"uniforme (μ bajo) supera a la ley-μ estándar (μ=255).")

    L = c1["num_niveles"]

    # ── Cuantización UNIFORME (sin compresión μ-law) ──────────
    idx_uni, recon_uni, bits_uni = cuantizar_directo(senal_orig, L)
    senal_pos = np.clip(senal_orig, 0, 1)
    mse_uni  = calcular_mse(senal_pos, recon_uni)
    sqnr_uni = calcular_sqnr(senal_pos, recon_uni)

    # ── Cuantización NO-UNIFORME (Ley-μ con μ óptimo) ─────────
    senal_comp  = comprimir_mu(senal_orig, mu_optimo)
    idx_nuni, senal_recon_comp, bits_nuni_sensor = cuantizar(senal_comp, L)
    recon_nuni  = expandir_mu(senal_recon_comp, mu_optimo)
    mse_nuni    = calcular_mse(senal_pos, recon_nuni)
    sqnr_nuni   = calcular_sqnr(senal_pos, recon_nuni)

    # ── Métricas impresas ─────────────────────────────────────
    print(f"[Lab 1] Uniforme   : MSE={mse_uni:.2e}  SQNR={sqnr_uni:.1f} dB")
    print(f"[Lab 1] No-uniforme: MSE={mse_nuni:.2e}  SQNR={sqnr_nuni:.1f} dB  (μ={mu_optimo:.0f})")

    # ── Scrambling INDEPENDIENTE de cada esquema (para análisis) ─
    prbs_seed = c1["prbs_semilla"]
    bits_uni_scr  = scrambler_prbs7(bits_uni,           semilla=prbs_seed)
    bits_nuni_scr = scrambler_prbs7(bits_nuni_sensor,   semilla=prbs_seed)

    # ── Entropías ─────────────────────────────────────────────
    H_uni,      p0_uni,      p1_uni      = calcular_entropia(bits_uni)
    H_uni_scr,  p0_uni_scr,  p1_uni_scr  = calcular_entropia(bits_uni_scr)
    H_nuni,     p0_nuni,     p1_nuni     = calcular_entropia(bits_nuni_sensor)
    H_nuni_scr, p0_nuni_scr, p1_nuni_scr = calcular_entropia(bits_nuni_scr)

    print(f"[Lab 1] Entropías → Uni: {H_uni:.4f} → {H_uni_scr:.4f} | "
          f"No-Uni: {H_nuni:.4f} → {H_nuni_scr:.4f}")

    # ── Cuantización UNIPOLAR (señal positiva → todos los niveles en [0,1]) ──
    senal_pos       = np.clip(senal_orig, 0, 1)   # elimina ruido gaussiano residual
    comp_unip       = comprimir_mu_unipolar(senal_pos, mu_optimo_unip)
    idx_unip, recon_comp_unip, bits_unip = cuantizar_unipolar(comp_unip, L)
    recon_unip      = expandir_mu_unipolar(recon_comp_unip, mu_optimo_unip)
    mse_unip        = calcular_mse(senal_pos, recon_unip)
    sqnr_unip       = calcular_sqnr(senal_pos, recon_unip)
    delta_sqnr_unip = sqnr_unip - sqnr_nuni
    delta_mse_unip  = mse_nuni / mse_unip if mse_unip > 0 else float("inf")

    bits_unip_scr = scrambler_prbs7(bits_unip, semilla=prbs_seed)
    H_unip,     p0_unip,     p1_unip     = calcular_entropia(bits_unip)
    H_unip_scr, p0_unip_scr, p1_unip_scr = calcular_entropia(bits_unip_scr)

    print(f"[Lab 1] ── Comparativa Bipolar (μ={mu_optimo:.0f}) vs Unipolar (μ={mu_optimo_unip:.0f}) (L={L}) ──")
    print(f"[Lab 1] Bipolar (desperdiciada) : MSE={mse_nuni:.2e}  SQNR={sqnr_nuni:.1f} dB  "
          f"(~{L//2} niveles activos de {L})")
    print(f"[Lab 1] Unipolar (optimizada)   : MSE={mse_unip:.2e}  SQNR={sqnr_unip:.1f} dB  "
          f"({L} niveles activos de {L})")
    print(f"[Lab 1] Mejora unipolar: +{delta_sqnr_unip:.2f} dB | MSE ×{delta_mse_unip:.1f} menor")

    # ── Trama pipeline (Se fuerza cuantización unipolar) ──────────
    bits_sensor      = bits_unip
    senal_recuperada = recon_unip
    print("[Lab 1] Usando cuantización NO-UNIFORME UNIPOLAR como fuente de la trama.")

    bits_texto = texto_a_bits(c1["texto_telemetria"])
    print(f"[Lab 1] Texto '{c1['texto_telemetria']}' → {len(bits_texto)} bits")

    trama           = np.concatenate([bits_sensor, bits_texto])
    trama_scrambled = scrambler_prbs7(trama, semilla=prbs_seed)
    H_trama, *_     = calcular_entropia(trama)
    H_scrambled, *_ = calcular_entropia(trama_scrambled)
    print(f"[Lab 1] Trama: {len(trama)} bits | H={H_trama:.4f} → H_scrambled={H_scrambled:.4f}")

    print("[Lab 1] Barrido rendimientos decrecientes vs L (uniforme + no uniforme)...")
    L_vals, mse_uni_L, sqnr_uni_L, mse_nuni_L, sqnr_nuni_L, mse_unip_L, sqnr_unip_L = barrido_niveles_L(
        senal_orig, mu_optimo, mu_optimo_unip, L_vals=c1.get("L_vals_barrido")
    )
    if 256 in L_vals:
        i256 = L_vals.index(256)
        print(f"[Lab 1] L=256 → Uni: MSE={mse_uni_L[i256]:.2e} / SQNR={sqnr_uni_L[i256]:.1f} dB | "
              f"No-Uni: MSE={mse_nuni_L[i256]:.2e} / SQNR={sqnr_nuni_L[i256]:.1f} dB")

    return {
        # señal original
        "t":                t,
        "fs":               c1["fs_sensor"],
        "senal_orig":       senal_orig,
        # barrido μ
        "mu_vals":          mu_vals,
        "mse_vals":         mse_vals,
        "sqnr_vals":        sqnr_vals,
        "mse_vals_u":       mse_vals_u,
        "sqnr_vals_u":      sqnr_vals_u,
        "mu_optimo":        mu_optimo,
        "mu_optimo_unip":   mu_optimo_unip,
        # cuantización uniforme
        "idx_uni":           idx_uni,
        "recon_uni":         recon_uni,
        "bits_uni":          bits_uni,
        "bits_uni_scr":      bits_uni_scr,
        "mse_uni":           mse_uni,
        "sqnr_uni":          sqnr_uni,
        "H_uni":             H_uni,      "p0_uni":      p0_uni,      "p1_uni":      p1_uni,
        "H_uni_scr":         H_uni_scr,  "p0_uni_scr":  p0_uni_scr,  "p1_uni_scr":  p1_uni_scr,
        # cuantización no-uniforme
        "idx_nuni":          idx_nuni,
        "recon_nuni":        recon_nuni,
        "bits_nuni":         bits_nuni_sensor,
        "bits_nuni_scr":     bits_nuni_scr,
        "mse_nuni":          mse_nuni,
        "sqnr_nuni":         sqnr_nuni,
        "H_nuni":            H_nuni,     "p0_nuni":     p0_nuni,     "p1_nuni":     p1_nuni,
        "H_nuni_scr":        H_nuni_scr, "p0_nuni_scr": p0_nuni_scr, "p1_nuni_scr": p1_nuni_scr,
        # compresión μ (para espaciado de niveles)
        "senal_comp":        senal_comp,
        "senal_recon_comp":  senal_recon_comp,
        # señal recuperada (la óptima)
        "senal_recuperada": senal_recuperada,
        # trama y scrambling
        "bits_sensor":      bits_sensor,
        "bits_texto":       bits_texto,
        "trama":            trama,
        "trama_scrambled":  trama_scrambled,
        "H_trama":          H_trama,
        "H_scrambled":      H_scrambled,
        # cuantización unipolar (comparativa bipolar vs unipolar)
        "recon_unip":        recon_unip,
        "idx_unip":          idx_unip,
        "bits_unip":         bits_unip,
        "bits_unip_scr":     bits_unip_scr,
        "mse_unip":          mse_unip,
        "sqnr_unip":         sqnr_unip,
        "delta_sqnr_unip":   delta_sqnr_unip,
        "delta_mse_unip":    delta_mse_unip,
        "H_unip":            H_unip,
        "H_unip_scr":        H_unip_scr,
        # barrido rendimientos decrecientes vs L (uniforme y no uniforme)
        "L_vals":           L_vals,
        "mse_uni_L":        mse_uni_L,
        "sqnr_uni_L":       sqnr_uni_L,
        "mse_nuni_L":       mse_nuni_L,
        "sqnr_nuni_L":      sqnr_nuni_L,
        "mse_unip_L":       mse_unip_L,
        "sqnr_unip_L":      sqnr_unip_L,
    }


# ============================================================
# EJECUCIÓN DIRECTA
# ============================================================

if __name__ == "__main__":
    import sys, os
    sys.path.insert(0, os.path.dirname(__file__))
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.json")
    args = parser.parse_args()
    cfg = cargar_config(args.config)
    np.random.seed(cfg["semilla"])
    res = run_lab1(cfg)
    from plots import Graficador
    g = Graficador(cfg)
    g.lab1(res)
    g.mostrar()
