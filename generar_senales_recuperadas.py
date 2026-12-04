#!/usr/bin/env python3
"""
Genera 3 imágenes de señal reconstruida (estilo 61_senal_temporal_recuperada_final.png)
para distintos puntos de operación BPSK y QPSK.

Condición 1: BPSK Eb/No=4 dB,   QPSK Eb/No=1 dB   → violeta
Condición 2: BPSK Eb/No=9.6 dB,  QPSK Eb/No=6.6 dB → salmon
Condición 3: BPSK Eb/No=12.6 dB, QPSK Eb/No=9.6 dB → amarillo
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import matplotlib.pyplot as plt

from utils import cargar_config
from lab1_fuente import run_lab1, expandir_mu_unipolar
from lab2_modulacion import run_lab2
from lab3_canal import recibir_pipeline_visual

# ─── Configuración ────────────────────────────────────────────
cfg = cargar_config(os.path.join(os.path.dirname(__file__), "..", "config.json"))
np.random.seed(cfg["semilla"])

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

# ─── Condiciones ──────────────────────────────────────────────
condiciones = [
    {
        "nombre": "condicion_1",
        "titulo_sup": "Señal del Dosímetro Recuperada — Condición 1",
        "bpsk_ebno": 4.0,
        "qpsk_ebno": 1.0,
        "color_bpsk": "#9b59b6",
        "color_qpsk": "#7d3c98",
    },
    {
        "nombre": "condicion_2",
        "titulo_sup": "Señal del Dosímetro Recuperada — Condición 2",
        "bpsk_ebno": 9.6,
        "qpsk_ebno": 6.6,
        "color_bpsk": "#fa8072",
        "color_qpsk": "#e74c3c",
    },
    {
        "nombre": "condicion_3",
        "titulo_sup": "Señal del Dosímetro Recuperada — Condición 3",
        "bpsk_ebno": 12.6,
        "qpsk_ebno": 9.6,
        "color_bpsk": "#f1c40f",
        "color_qpsk": "#d4ac0f",
    },
]

# ─── Pipeline Lab 1 ──────────────────────────────────────────
print("[1/4] Ejecutando Lab 1 (fuente)…")
lab1 = run_lab1(cfg)

t             = lab1["t"]
senal_orig    = lab1["senal_orig"]
L             = cfg["lab1"]["num_niveles"]
mu_opt_unip   = lab1["mu_optimo_unip"]
N_samples     = len(senal_orig)
prbs_seed     = cfg["lab1"]["prbs_semilla"]
semilla       = cfg["semilla"]

# ─── Pipeline Lab 2 (solo BPSK y QPSK rotada para la cadena completa) ─
print("[2/4] Ejecutando Lab 2 (modulación BPSK + QPSK)…")
lab2_bpsk     = run_lab2(lab1["trama_scrambled"], cfg, "BPSK")
lab2_qpsk_rot = run_lab2(lab1["trama_scrambled"], cfg, "QPSK_ROT")


def reconstruir_senal(bits_descram, L, mu_opt_unip, N_samples):
    """Reconstruye la señal analógica a partir de bits descrambleados."""
    bits_rx = bits_descram[:N_samples * 8]
    idx_rx  = np.packbits(bits_rx)
    recon   = idx_rx.astype(float) / (L - 1)
    return expandir_mu_unipolar(recon, mu_opt_unip)


# ─── Generar cada imagen ─────────────────────────────────────
print("[3/4] Generando señales reconstruidas para cada condición…")

for i, cond in enumerate(condiciones):
    print(f"  → {cond['nombre']}: BPSK {cond['bpsk_ebno']} dB, QPSK {cond['qpsk_ebno']} dB")

    # Pipeline visual para cada Eb/No
    vis_bpsk = recibir_pipeline_visual(
        lab2_bpsk, cond["bpsk_ebno"], prbs_seed, semilla_offset=semilla + 500 + i
    )
    vis_qpsk = recibir_pipeline_visual(
        lab2_qpsk_rot, cond["qpsk_ebno"], prbs_seed, semilla_offset=semilla + 600 + i
    )

    # Reconstrucción D/A
    senal_rx_bpsk = reconstruir_senal(vis_bpsk["bits_rx_descram"], L, mu_opt_unip, N_samples)
    senal_rx_qpsk = reconstruir_senal(vis_qpsk["bits_rx_descram"], L, mu_opt_unip, N_samples)

    # ── Gráfico ──────────────────────────────────────────────
    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    fig.subplots_adjust(hspace=0.35)

    # BPSK
    axes[0].plot(t, senal_rx_bpsk, color=cond["color_bpsk"], lw=0.9, alpha=0.9,
                 label="Reconstruida (Receptor D/A)")
    axes[0].set_title(
        f"BPSK — Eb/N₀ = {cond['bpsk_ebno']} dB",
        fontweight="bold", fontsize=12
    )
    axes[0].set_ylabel("Amplitud Normalizada")
    axes[0].set_xlim(t[0], t[-1])
    axes[0].legend(fontsize=9)
    axes[0].grid(True, alpha=0.3)

    # QPSK
    axes[1].plot(t, senal_rx_qpsk, color=cond["color_qpsk"], lw=0.9, alpha=0.9,
                 label="Reconstruida (Receptor D/A)")
    axes[1].set_title(
        f"QPSK — Eb/N₀ = {cond['qpsk_ebno']} dB",
        fontweight="bold", fontsize=12
    )
    axes[1].set_xlabel("Tiempo (s)")
    axes[1].set_ylabel("Amplitud Normalizada")
    axes[1].set_xlim(t[0], t[-1])
    axes[1].legend(fontsize=9)
    axes[1].grid(True, alpha=0.3)

    fig.suptitle(cond["titulo_sup"], fontsize=14, fontweight="bold")

    out_path = os.path.join(OUT_DIR, f"senal_recuperada_{cond['nombre']}.png")
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"    ✓ Guardado: {out_path}")

print("\n[4/4] ¡Listo! 3 imágenes generadas.")
