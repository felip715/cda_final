#!/usr/bin/env python3
"""
Genera 2 imágenes (BPSK y QPSK por separado), cada una con grilla 3×2:
  - 3 filas  → una por condición de operación
  - 2 cols   → BER (izq.) + Shannon (der.)
Mismo formato que ber_puntos_operacion.png pero mostrando una sola modulación.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.special import erfc

# ─── Estilo profesional ──────────────────────────────────────
plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 11,
    'axes.titlesize': 13,
    'axes.labelsize': 12,
    'legend.fontsize': 9,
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
    return 0.5 * erfc(np.sqrt(10**(ebno_db / 10)))

# ─── Shannon capacity boundary ──────────────────────────────
eta_range   = np.linspace(0.01, 10, 1000)
ebno_min    = (2**eta_range - 1) / eta_range
ebno_min_dB = 10 * np.log10(ebno_min)
shannon_lim_dB = 10 * np.log10(np.log(2))  # −1.59 dB

# Eficiencias espectrales (α = 0.5)
RW_BPSK = 1.0 / 1.5   # ≈ 0.667
RW_QPSK = 2.0 / 1.5   # ≈ 1.333

# ─── Condiciones ─────────────────────────────────────────────
condiciones = [
    {
        'label': 'Condición 1',
        'color': '#8e44ad',        # violeta
        'color_light': '#c39bd3',
        'bpsk_ebno': 4.0,
        'qpsk_ebno': 1.0,
        # Offsets BER panel
        'bpsk_ber_off': (9.0, 2e-2),
        'qpsk_ber_off': (5.5, 5e-3),
        # Offsets Shannon panel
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
        'qpsk_ber_off': (10.0, 5e-5),
        'bpsk_sha_off': (14.5, 0.38),
        'qpsk_sha_off': (1.5, 2.5),
    },
    {
        'label': 'Condición 3',
        'color': '#d4ac0f',        # amarillo
        'color_light': '#f9e79f',
        'bpsk_ebno': 12.6,
        'qpsk_ebno': 9.6,
        'bpsk_ber_off': (7.0, 1e-8),
        'qpsk_ber_off': (3.5, 1e-7),
        'bpsk_sha_off': (16.0, 0.38),
        'qpsk_sha_off': (4.5, 2.5),
    },
]

OUT_DIR = './resultados'


def generar_imagen(modulacion):
    """
    Genera una imagen 3×2 para una modulación (BPSK o QPSK).
    """
    rw_val   = RW_BPSK if modulacion == 'BPSK' else RW_QPSK
    key_ebno = 'bpsk_ebno' if modulacion == 'BPSK' else 'qpsk_ebno'
    key_ber_off = 'bpsk_ber_off' if modulacion == 'BPSK' else 'qpsk_ber_off'
    key_sha_off = 'bpsk_sha_off' if modulacion == 'BPSK' else 'qpsk_sha_off'

    fig, axes = plt.subplots(3, 2, figsize=(16, 18))
    fig.subplots_adjust(hspace=0.35, wspace=0.28)

    for row, cond in enumerate(condiciones):
        ax_ber = axes[row, 0]
        ax_sha = axes[row, 1]

        col    = cond['color']
        eb     = cond[key_ebno]
        ber_v  = ber_at(eb)

        # ═══════════════════════════════════════════════════════
        # Panel IZQUIERDO: Curva BER
        # ═══════════════════════════════════════════════════════
        ax_ber.semilogy(EbNo_dB, BER_TEO, 'k-', lw=2.2,
                        label=r'Teórica $P_b = Q(\sqrt{2E_b/N_0})$')

        ax_ber.axhline(1e-5, color='red', ls='--', lw=1.2, alpha=0.6,
                       label=r'BER mín. = $10^{-5}$')

        # Punto de operación
        ax_ber.plot(eb, ber_v, 'D', color=col, markersize=13,
                    markeredgecolor='black', markeredgewidth=1.0, zorder=5,
                    label=f'{modulacion} ($E_b/N_0$ = {eb} dB)')

        # Anotación
        ax_ber.annotate(
            f'{modulacion}\n$E_b/N_0$={eb} dB\n$P_B$={ber_v:.1e}',
            xy=(eb, ber_v),
            xytext=cond[key_ber_off],
            fontsize=9, color=col, fontweight='bold',
            arrowprops=dict(arrowstyle='->', color=col, lw=1.5),
            bbox=dict(boxstyle='round,pad=0.3', fc='white', ec=col, alpha=0.9),
            zorder=6,
        )

        ax_ber.set_title(
            f'Transición Operativa sobre Curva BER — {cond["label"]}',
            fontweight='bold')
        ax_ber.set_xlabel(r'$E_b/N_0$  [dB]')
        ax_ber.set_ylabel('Probabilidad de Error (BER)')
        ax_ber.set_xlim(-2, 16)
        ax_ber.set_ylim(1e-10, 1e-0)
        ax_ber.legend(loc='lower left', fontsize=8, framealpha=0.9)

        # ═══════════════════════════════════════════════════════
        # Panel DERECHO: Plano Shannon
        # ═══════════════════════════════════════════════════════
        ax_sha.fill_between(ebno_min_dB, eta_range, 16,
                            color='#cccccc', alpha=0.5, zorder=1,
                            label=r'Región Inalcanzable ($R > C$)')

        ax_sha.plot(ebno_min_dB, eta_range, 'k-', lw=2.5, zorder=3,
                    label=r'Capacity Boundary ($R = C$)')

        ax_sha.axvline(shannon_lim_dB, color='gray', ls=':', lw=1.5,
                       alpha=0.8,
                       label=f'Shannon Limit ({shannon_lim_dB:.2f} dB)')

        # Punto de operación
        ax_sha.plot(eb, rw_val, 'D', color=col, markersize=14,
                    markeredgecolor='black', markeredgewidth=1.0, zorder=5,
                    label=f'{modulacion} (R/W={rw_val:.2f}, Eb/N0={eb} dB)')

        # Anotación BER
        ax_sha.annotate(
            f'$P_B$ = {ber_v:.1e}',
            xy=(eb, rw_val),
            xytext=cond[key_sha_off],
            fontsize=9, color=col, fontweight='bold',
            arrowprops=dict(arrowstyle='->', color=col, lw=1.2),
            bbox=dict(boxstyle='round,pad=0.2', fc='white', ec=col, alpha=0.85),
            zorder=6,
        )

        ax_sha.set_title(
            f'Bandwidth-Efficiency Plane — {cond["label"]}',
            fontweight='bold')
        ax_sha.set_xlabel(r'$E_b/N_0$  [dB]')
        ax_sha.set_ylabel(r'$R/W$  [bits/s/Hz]')
        ax_sha.set_xlim(-5, 20)
        ax_sha.set_ylim(0.3, 8)
        ax_sha.set_yscale('log', base=2)
        ax_sha.set_yticks([0.5, 1, 2, 4, 8])
        ax_sha.set_yticklabels(['1/2', '1', '2', '4', '8'])
        ax_sha.legend(loc='upper left', fontsize=7.5, framealpha=0.9)

    fig.suptitle(
        f'Análisis Analítico Final: {modulacion} — '
        f'Transición Operativa y Plano Eficiencia de Shannon',
        fontsize=14, fontweight='bold'
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    out_path = f'{OUT_DIR}/ber_puntos_{modulacion.lower()}.png'
    fig.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f'[✓] {out_path}')


# ─── Generar ambas imágenes ──────────────────────────────────
generar_imagen('BPSK')
generar_imagen('QPSK')
print('\n¡Listo! 2 imágenes generadas (3×2 cada una).')
