#!/usr/bin/env python3
"""
Genera gráficos estilo 'Análisis Analítico Final: Trade-off BPSK vs QPSK'
con 3 condiciones de operación.

Cada fila tiene:
  - Panel izquierdo:  Transición Operativa sobre Curva BER
  - Panel derecho:    Bandwidth-Efficiency Plane (Shannon)

Condición 1: BPSK 4.0 dB / QPSK 1.0 dB → violeta
Condición 2: BPSK 9.6 dB / QPSK 6.6 dB → salmon
Condición 3: BPSK 12.6 dB / QPSK 9.6 dB → amarillo
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
from scipy.special import erfc

# ─── Configuración global (estilo profesional, fondo blanco) ──
plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 10,
    'axes.titlesize': 12,
    'axes.labelsize': 11,
    'legend.fontsize': 8,
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
    'axes.edgecolor': '#333333',
    'axes.grid': True,
    'grid.color': '#cccccc',
    'grid.alpha': 0.5,
    'grid.linestyle': '--',
    'text.color': '#222222',
    'axes.labelcolor': '#222222',
    'xtick.color': '#333333',
    'ytick.color': '#333333',
})

# ─── BER teórica ─────────────────────────────────────────────
EbNo_dB  = np.linspace(-2, 16, 2000)
EbNo_lin = 10**(EbNo_dB / 10)
BER_TEO  = 0.5 * erfc(np.sqrt(EbNo_lin))

def ber_at(ebno_db):
    lin = 10**(ebno_db / 10)
    return 0.5 * erfc(np.sqrt(lin))

# ─── Shannon capacity boundary ──────────────────────────────
# eta = R/W (eficiencia espectral)
# Eb/No mínimo = (2^eta - 1) / eta
eta_range  = np.linspace(0.01, 10, 1000)
ebno_min   = (2**eta_range - 1) / eta_range
ebno_min_dB = 10 * np.log10(ebno_min)
shannon_lim_dB = 10 * np.log10(np.log(2))  # −1.59 dB

# Eficiencias espectrales  (α = 0.5 roll-off)
# BPSK: R/W = 1 / (1+α) = 1/1.5 ≈ 0.667
# QPSK: R/W = 2 / (1+α) = 2/1.5 ≈ 1.333
RW_BPSK = 1.0 / 1.5
RW_QPSK = 2.0 / 1.5

# ─── Condiciones de operación ────────────────────────────────
condiciones = [
    {
        'label': 'Condición 1',
        'color': '#8e44ad',        # violeta
        'color_light': '#c39bd3',
        'bpsk_ebno': 4.0,
        'qpsk_ebno': 1.0,
        # Offsets anotación BER panel: (x_abs, y_abs)
        'bpsk_ber_off': (9.0, 2e-2),
        'qpsk_ber_off': (-1.5, 5e-4),
        # Offsets anotación Shannon panel
        'bpsk_sha_off': (7.0, 0.38),
        'qpsk_sha_off': (-3.0, 2.5),
    },
    {
        'label': 'Condición 2',
        'color': '#e74c3c',        # salmon/rojo
        'color_light': '#f1948a',
        'bpsk_ebno': 9.6,
        'qpsk_ebno': 6.6,
        'bpsk_ber_off': (12.5, 5e-4),
        'qpsk_ber_off': (1.0, 5e-5),
        'bpsk_sha_off': (14.5, 0.38),
        'qpsk_sha_off': (2.0, 2.5),
    },
    {
        'label': 'Condición 3',
        'color': '#d4ac0f',        # amarillo
        'color_light': '#f9e79f',
        'bpsk_ebno': 12.6,
        'qpsk_ebno': 9.6,
        'bpsk_ber_off': (7.0, 1e-8),
        'qpsk_ber_off': (3.0, 1e-7),
        'bpsk_sha_off': (16.0, 0.38),
        'qpsk_sha_off': (5.0, 2.5),
    },
]

# ─── Figura ──────────────────────────────────────────────────
fig, axes = plt.subplots(3, 2, figsize=(16, 18))
fig.suptitle(
    'Análisis Analítico Final: Trade-off BPSK vs QPSK\n'
    'Transición Operativa y Plano Eficiencia de Shannon',
    fontsize=16, fontweight='bold', y=0.98
)

for row, cond in enumerate(condiciones):
    ax_ber = axes[row, 0]
    ax_sha = axes[row, 1]
    col    = cond['color']
    col_l  = cond['color_light']

    bpsk_eb = cond['bpsk_ebno']
    qpsk_eb = cond['qpsk_ebno']
    ber_b   = ber_at(bpsk_eb)
    ber_q   = ber_at(qpsk_eb)

    # ═══════════════════════════════════════════════════════════
    # Panel IZQUIERDO: Curva BER
    # ═══════════════════════════════════════════════════════════
    ax_ber.semilogy(EbNo_dB, BER_TEO, 'k-', lw=2.2,
                    label=r'Teórica $P_b = Q(\sqrt{2E_b/N_0})$')

    # Línea BER mínimo requerido
    ax_ber.axhline(1e-5, color='red', ls='--', lw=1.2, alpha=0.6,
                   label=r'BER mín. = $10^{-5}$')

    # Punto BPSK
    ax_ber.plot(bpsk_eb, ber_b, 'D', color=col, markersize=12,
                markeredgecolor='black', markeredgewidth=1.0, zorder=5,
                label=f'BPSK ($E_b/N_0$ = {bpsk_eb} dB)')

    # Punto QPSK (mismo BER vs Eb/No, pero diferente Eb/No por el enlace)
    ax_ber.plot(qpsk_eb, ber_q, 's', color=col_l, markersize=12,
                markeredgecolor='black', markeredgewidth=1.0, zorder=5,
                label=f'QPSK ($E_b/N_0$ = {qpsk_eb} dB)')

    # Anotación BPSK
    ax_ber.annotate(
        f'BPSK\n$E_b/N_0$={bpsk_eb} dB\n$P_B$={ber_b:.1e}',
        xy=(bpsk_eb, ber_b),
        xytext=cond['bpsk_ber_off'],
        fontsize=8, color=col, fontweight='bold',
        arrowprops=dict(arrowstyle='->', color=col, lw=1.3),
        bbox=dict(boxstyle='round,pad=0.3', fc='white', ec=col, alpha=0.9),
        zorder=6,
    )
    # Anotación QPSK
    ax_ber.annotate(
        f'QPSK\n$E_b/N_0$={qpsk_eb} dB\n$P_B$={ber_q:.1e}',
        xy=(qpsk_eb, ber_q),
        xytext=cond['qpsk_ber_off'],
        fontsize=8, color=col, fontweight='bold',
        arrowprops=dict(arrowstyle='->', color=col, lw=1.3),
        bbox=dict(boxstyle='round,pad=0.3', fc='white', ec=col, alpha=0.9),
        zorder=6,
    )

    # Nota central
    if abs(bpsk_eb - qpsk_eb) > 0.1:
        mid_eb = (bpsk_eb + qpsk_eb) / 2
        mid_ber = np.sqrt(ber_b * ber_q)
        ax_ber.annotate(
            f'Δ = {bpsk_eb - qpsk_eb:.1f} dB',
            xy=(mid_eb, mid_ber),
            fontsize=9, color=col, fontweight='bold', ha='center',
            bbox=dict(boxstyle='round,pad=0.2', fc='white', ec=col, alpha=0.8),
        )

    ax_ber.set_title(f'Transición Operativa sobre Curva BER — {cond["label"]}',
                     fontweight='bold')
    ax_ber.set_xlabel(r'$E_b/N_0$  [dB]')
    ax_ber.set_ylabel('Probabilidad de Error (BER)')
    ax_ber.set_xlim(-2, 16)
    ax_ber.set_ylim(1e-10, 1e-0)
    ax_ber.legend(loc='lower left', fontsize=7.5, framealpha=0.9)

    # ═══════════════════════════════════════════════════════════
    # Panel DERECHO: Plano Shannon (Bandwidth-Efficiency)
    # ═══════════════════════════════════════════════════════════

    # Región inalcanzable (R > C)
    ax_sha.fill_between(ebno_min_dB, eta_range, 16,
                        color='#cccccc', alpha=0.5, zorder=1,
                        label=r'Región Inalcanzable ($R > C$)')

    # Frontera de capacidad
    ax_sha.plot(ebno_min_dB, eta_range, 'k-', lw=2.5, zorder=3,
                label=r'Capacity Boundary ($R = C$)')

    # Límite de Shannon
    ax_sha.axvline(shannon_lim_dB, color='gray', ls=':', lw=1.5, alpha=0.8,
                   label=f'Shannon Limit ({shannon_lim_dB:.2f} dB)')

    # Puntos BPSK y QPSK
    ax_sha.plot(bpsk_eb, RW_BPSK, 'D', color=col, markersize=14,
                markeredgecolor='black', markeredgewidth=1.0, zorder=5,
                label=f'BPSK (R/W={RW_BPSK:.2f}, Eb/N0={bpsk_eb}dB)')
    ax_sha.plot(qpsk_eb, RW_QPSK, 's', color=col, markersize=14,
                markeredgecolor='black', markeredgewidth=1.0, zorder=5,
                label=f'QPSK (R/W={RW_QPSK:.2f}, Eb/N0={qpsk_eb}dB)')

    # BER labels junto a los puntos
    ax_sha.annotate(
        f'$P_B$ = {ber_b:.1e}',
        xy=(bpsk_eb, RW_BPSK),
        xytext=cond['bpsk_sha_off'],
        fontsize=8, color=col, fontweight='bold',
        arrowprops=dict(arrowstyle='->', color=col, lw=1.0),
    )
    ax_sha.annotate(
        f'$P_B$ = {ber_q:.1e}',
        xy=(qpsk_eb, RW_QPSK),
        xytext=cond['qpsk_sha_off'],
        fontsize=8, color=col, fontweight='bold',
        arrowprops=dict(arrowstyle='->', color=col, lw=1.0),
    )

    # Flecha/línea entre BPSK y QPSK — eficiencia espectral ×2
    ax_sha.annotate(
        '',
        xy=(qpsk_eb, RW_QPSK - 0.05),
        xytext=(bpsk_eb, RW_BPSK + 0.05),
        arrowprops=dict(arrowstyle='<->', color=col, lw=1.8, ls='--'),
    )
    mid_x = (bpsk_eb + qpsk_eb) / 2
    mid_y = (RW_BPSK + RW_QPSK) / 2
    ax_sha.text(mid_x + 1.5, mid_y, 'Eficiencia Espectral ×2',
                fontsize=8, color=col, fontweight='bold',
                ha='center', va='center',
                bbox=dict(boxstyle='round,pad=0.2', fc='white', ec=col, alpha=0.85))

    ax_sha.set_title(f'Bandwidth-Efficiency Plane — {cond["label"]}',
                     fontweight='bold')
    ax_sha.set_xlabel(r'$E_b/N_0$  [dB]')
    ax_sha.set_ylabel(r'$R/W$  [bits/s/Hz]')
    ax_sha.set_xlim(-5, 20)
    ax_sha.set_ylim(0.3, 8)
    ax_sha.set_yscale('log', base=2)
    ax_sha.set_yticks([0.5, 1, 2, 4, 8])
    ax_sha.set_yticklabels(['1/2', '1', '2', '4', '8'])
    ax_sha.legend(loc='upper left', fontsize=7, framealpha=0.9)

plt.tight_layout(rect=[0, 0, 1, 0.95])

out_path = './resultados/ber_puntos_operacion.png'
fig.savefig(out_path, dpi=200, bbox_inches='tight')
plt.close()
print(f'[✓] Imagen guardada en: {out_path}')
