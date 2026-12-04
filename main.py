"""
main.py — Proyecto Atenea / Punto de Entrada Principal
=======================================================
Uso:
    python3 main.py                   # Pipeline completo (Lab 1+2+3)
    python3 main.py --lab 1           # Solo Lab 1
    python3 main.py --lab 2           # Lab 1 + Lab 2
    python3 main.py --lab 3           # Todo (default)
    python3 main.py --config otro.json

Salidas en resultados/YYYY-MM-DD_HH-MM-SS/:
    01 – Señal temporal dosímetro
    02 – Barrido MSE + SQNR vs μ
    03 – Histograma bits ANTES scrambler
    04 – Histograma bits DESPUÉS scrambler
    05 – Señal original vs recuperada
    06 – Barrido ISI vs SPS y span
    07 – Comparación roll-off α
    08 – PSD BPSK
    09 – PSD QPSK
    10 – Diagrama de ojo BPSK
    11 – Diagrama de ojo QPSK
    12 – Constelación BPSK (4 dB)
    13 – Constelación QPSK (4 dB)
    14 – Curva BER BPSK vs QPSK
        analisis_parametros.txt
"""

import argparse
import sys
import os
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils         import cargar_config
from lab1_fuente   import run_lab1
from lab2_modulacion import run_lab2
from lab3_canal    import run_lab3
from plots         import Graficador

BANNER = """
╔══════════════════════════════════════════════════════════════╗
║       PROYECTO ATENEA — Telemetría de Espacio Profundo       ║
║    Simulación Capa Física | BPSK + QPSK | AWGN | RRC        ║
╚══════════════════════════════════════════════════════════════╝
"""


def main():
    parser = argparse.ArgumentParser(
        description="Proyecto Atenea — Simulación Capa Física Satelital",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lab",    type=int, choices=[1, 2, 3], default=3,
                        help="Hasta qué laboratorio ejecutar (default: 3)")
    parser.add_argument("--config", type=str, default="config.json",
                        help="Ruta al archivo de configuración JSON")
    args = parser.parse_args()

    print(BANNER)
    cfg = cargar_config(args.config)
    np.random.seed(cfg["semilla"])

    g = Graficador(cfg)

    # ── Lab 1 ──────────────────────────────────────────────────
    print("=" * 60)
    print("  FASE 1: Acondicionamiento de la Fuente")
    print("=" * 60)
    lab1 = run_lab1(cfg)
    g.lab1(lab1)

    if args.lab == 1:
        g.mostrar()
        return

    # ── Lab 2 ──────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  FASE 2: Modulación y Conformación (BPSK + QPSK)")
    print("=" * 60)
    lab2_bpsk = run_lab2(lab1["trama_scrambled"], cfg, "BPSK")
    lab2_bpsk_rot = run_lab2(lab1["trama_scrambled"], cfg, "BPSK_ROT")
    lab2_qpsk = run_lab2(lab1["trama_scrambled"], cfg, "QPSK")
    lab2_qpsk_rot = run_lab2(lab1["trama_scrambled"], cfg, "QPSK_ROT")
    # ── Lab 3 (Computation moved before plotting) ──────────────
    print("\n" + "=" * 60)
    print("  FASE 3: Análisis BER")
    print("=" * 60)
    lab3 = run_lab3(lab2_bpsk, lab2_bpsk_rot, lab2_qpsk, lab2_qpsk_rot, cfg,
                    bits_orig=lab1["bits_unip"])

    g.lab2(lab1, lab2_bpsk, lab2_bpsk_rot, lab2_qpsk, lab2_qpsk_rot, lab3)

    if args.lab == 2:
        g.mostrar()
        return

    # Phase 3 plotting is now incorporated at the start of Phase 2
    # so we jump straight to analysis.

    # ── Análisis ───────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  GENERANDO ANÁLISIS DE PARÁMETROS")
    print("=" * 60)
    g.generar_analisis(lab1, lab2_bpsk, lab2_bpsk_rot, lab2_qpsk, lab2_qpsk_rot, lab3)

    g.mostrar()


if __name__ == "__main__":
    main()
