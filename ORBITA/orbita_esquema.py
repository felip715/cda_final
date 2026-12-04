#!/usr/bin/env python3
"""
orbita_esquema.py — Proyecto Atenea
=====================================
Diagrama esquemático simplificado de cobertura adaptativa 180°.
Versión abstracta/conceptual para acompañar la explicación del informe.
Fondo blanco, sin grilla pesada, solo zonas coloreadas y etiquetas clave.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Wedge, FancyArrowPatch, Arc
from matplotlib.lines import Line2D
from datetime import datetime
from pathlib import Path

# ========================================================================
#  PARÁMETROS (extraídos del análisis completo)
# ========================================================================
# Ángulos de transición (del resultado de orbita.py)
ANG_BPSK  = 29.0      # ° — inicio transmisión BPSK
ANG_QPSK  = 46.6      # ° — inicio transmisión QPSK
EBN0_MAX  = 15.2       # dB en el cénit
EBN0_UMBRAL = 9.6      # dB — umbral BER
RB_BPSK   = 13.3       # kbps
RB_QPSK   = 26.6       # kbps
BW        = 20         # kHz

# Colores (misma paleta que el original pero con fondo blanco)
C_NOCOMM  = '#94a3b8'   # Gris claro
C_BPSK    = '#f59e0b'   # Ámbar
C_QPSK    = '#10b981'   # Esmeralda
C_UMBRAL  = '#ef4444'   # Rojo
C_TIERRA  = '#1e3a8a'   # Azul oscuro
C_TEXTO   = '#1e293b'   # Slate oscuro
C_TEXTO2  = '#475569'   # Slate medio


def generar_esquema():
    """
    Genera un diagrama esquemático semicircular de cobertura adaptativa.
    Usa wedges (sectores) coloreados puros — sin curva de datos,
    solo la representación conceptual de las zonas.
    """

    fig, ax = plt.subplots(figsize=(14, 9))
    ax.set_facecolor('white')
    fig.patch.set_facecolor('white')
    ax.set_aspect('equal')
    ax.axis('off')

    # ── Centro y radio del semicírculo ─────────────────────────────
    cx, cy = 0.0, 0.0
    R = 1.0             # radio del semicírculo completo

    # ── Ángulos (matplotlib Wedge usa grados, 0°=derecha, CCW) ─────
    # Mapeo:  Paso 0° (entrada, izquierda)  → mpl 180°
    #         Paso 90° (cénit, arriba)      → mpl 90°
    #         Paso 180° (salida, derecha)   → mpl 0°
    # entonces:  mpl_angle = 180 - paso_angle

    a_bpsk_L = 180 - ANG_BPSK       # borde izquierdo BPSK
    a_bpsk_R = 180 - (180 - ANG_BPSK)  # borde derecho BPSK = ANG_BPSK
    a_qpsk_L = 180 - ANG_QPSK       # borde izquierdo QPSK
    a_qpsk_R = 180 - (180 - ANG_QPSK)  # borde derecho QPSK = ANG_QPSK

    # ── Wedges (sectores) ──────────────────────────────────────────
    # Orden de abajo a arriba para superponer correctamente

    # 1. Base completa: Sin enlace (gris)
    w_base = Wedge((cx, cy), R, 0, 180,
                   facecolor=C_NOCOMM, alpha=0.25,
                   edgecolor='none', zorder=2)
    ax.add_patch(w_base)

    # 2. BPSK: desde ANG_BPSK hasta 180-ANG_BPSK
    w_bpsk = Wedge((cx, cy), R, a_bpsk_R, a_bpsk_L,
                   facecolor=C_BPSK, alpha=0.45,
                   edgecolor='none', zorder=3)
    ax.add_patch(w_bpsk)

    # 3. QPSK: desde ANG_QPSK hasta 180-ANG_QPSK
    w_qpsk = Wedge((cx, cy), R, a_qpsk_R, a_qpsk_L,
                   facecolor=C_QPSK, alpha=0.50,
                   edgecolor='none', zorder=4)
    ax.add_patch(w_qpsk)

    # ── Arco exterior (contorno del semicírculo) ───────────────────
    theta_arc = np.linspace(0, np.pi, 300)
    ax.plot(R * np.cos(theta_arc), R * np.sin(theta_arc),
            color=C_TEXTO, lw=2.0, zorder=5)
    # Línea base (horizonte)
    ax.plot([-R * 1.08, R * 1.08], [0, 0],
            color=C_TEXTO, lw=2.0, zorder=5)

    # ── Líneas radiales de transición ──────────────────────────────
    def _linea_radial(paso_deg, color, ls='--', lw=1.5):
        mpl_ang = np.radians(180 - paso_deg)
        x_end = R * np.cos(mpl_ang)
        y_end = R * np.sin(mpl_ang)
        ax.plot([cx, x_end], [cy, y_end],
                color=color, ls=ls, lw=lw, alpha=0.7, zorder=6)

    _linea_radial(ANG_BPSK, C_BPSK)
    _linea_radial(180 - ANG_BPSK, C_BPSK)
    _linea_radial(ANG_QPSK, C_QPSK)
    _linea_radial(180 - ANG_QPSK, C_QPSK)

    # ── Línea vertical al cénit (punteada gris) ───────────────────
    ax.plot([cx, cx], [cy, R], color=C_TEXTO2, ls=':', lw=1.2,
            alpha=0.5, zorder=5)

    # ── Tierra (semicírculo pequeño en el centro inferior) ─────────
    tierra_r = 0.10
    tierra = Wedge((cx, cy), tierra_r, 0, 180,
                   facecolor=C_TIERRA, edgecolor=C_TIERRA,
                   alpha=0.8, zorder=10)
    ax.add_patch(tierra)
    # Línea de horizonte terrestre
    ax.plot([-tierra_r, tierra_r], [0, 0],
            color=C_TIERRA, lw=2.5, zorder=10)

    # Icono de antena (triángulo pequeño sobre la Tierra)
    ant_x = cx
    ant_y = tierra_r * 0.4
    ant_w = 0.025
    ant_h = 0.04
    ant = plt.Polygon([[ant_x, ant_y + ant_h],
                        [ant_x - ant_w, ant_y],
                        [ant_x + ant_w, ant_y]],
                       facecolor='#ef4444', edgecolor='#ef4444',
                       zorder=11)
    ax.add_patch(ant)

    # ── ETIQUETAS DE ZONA (centradas en cada sector) ───────────────
    def _label(paso_deg, r_frac, texto, color, fs=13, fw='bold'):
        mpl_ang = np.radians(180 - paso_deg)
        x = r_frac * R * np.cos(mpl_ang)
        y = r_frac * R * np.sin(mpl_ang)
        ax.text(x, y, texto, color=color, fontsize=fs,
                fontweight=fw, ha='center', va='center',
                zorder=12)

    # Sin enlace — izquierda y derecha
    _label(ANG_BPSK / 2, 0.50,
           'SIN\nENLACE', C_TEXTO2, 11, 'bold')
    _label(180 - ANG_BPSK / 2, 0.50,
           'SIN\nENLACE', C_TEXTO2, 11, 'bold')

    # BPSK — franjas laterales
    mid_bpsk = (ANG_BPSK + ANG_QPSK) / 2
    _label(mid_bpsk, 0.55,
           f'BPSK\n{RB_BPSK} kbps', '#b45309', 12, 'bold')
    _label(180 - mid_bpsk, 0.55,
           f'BPSK\n{RB_BPSK} kbps', '#b45309', 12, 'bold')

    # QPSK — centro
    _label(90, 0.55,
           f'QPSK\n{RB_QPSK} kbps', '#047857', 15, 'bold')

    # ── ANOTACIONES DE ÁNGULOS en el arco exterior ─────────────────
    def _angle_label(paso_deg, texto, color, offset=0.08, fs=10):
        mpl_ang = np.radians(180 - paso_deg)
        x = (R + offset) * np.cos(mpl_ang)
        y = (R + offset) * np.sin(mpl_ang)
        ax.text(x, y, texto, color=color, fontsize=fs,
                fontweight='bold', ha='center', va='center',
                zorder=12)

    _angle_label(ANG_BPSK, f'{ANG_BPSK:.0f}°', C_BPSK, 0.09)
    _angle_label(180 - ANG_BPSK, f'{180-ANG_BPSK:.0f}°', C_BPSK, 0.09)
    _angle_label(ANG_QPSK, f'{ANG_QPSK:.0f}°', C_QPSK, 0.09)
    _angle_label(180 - ANG_QPSK, f'{180-ANG_QPSK:.0f}°', C_QPSK, 0.09)

    # Cénit
    ax.text(cx, R + 0.10, 'Cénit (90°)', color=C_TEXTO, fontsize=12,
            fontweight='bold', ha='center', va='bottom', zorder=12)

    # Horizontes
    ax.text(-R - 0.06, -0.06, 'Horizonte\n(Entrada)', color=C_TEXTO,
            fontsize=11, ha='center', va='top', zorder=12)
    ax.text(R + 0.06, -0.06, 'Horizonte\n(Salida)', color=C_TEXTO,
            fontsize=11, ha='center', va='top', zorder=12)

    # ── Eb/N₀ anotaciones sobre las líneas radiales ───────────────
    # En el arco de BPSK: Eb/N₀ = 9.6 dB
    mpl_ang_b = np.radians(180 - ANG_BPSK)
    ax.annotate(f'Eb/N₀ = {EBN0_UMBRAL} dB',
                xy=(0.78 * R * np.cos(mpl_ang_b),
                    0.78 * R * np.sin(mpl_ang_b)),
                xytext=(0.78 * R * np.cos(mpl_ang_b) - 0.28,
                        0.78 * R * np.sin(mpl_ang_b) + 0.12),
                color=C_UMBRAL, fontsize=10, fontweight='bold',
                arrowprops=dict(arrowstyle='->', color=C_UMBRAL,
                                lw=1.5),
                zorder=13)

    # En el cénit: Eb/N₀ máximo
    ax.annotate(f'Eb/N₀ = {EBN0_MAX} dB',
                xy=(cx, 0.85 * R),
                xytext=(cx + 0.3, 0.85 * R + 0.10),
                color=C_TEXTO, fontsize=10, fontweight='bold',
                arrowprops=dict(arrowstyle='->', color=C_TEXTO,
                                lw=1.5),
                zorder=13)

    # ── Arco con flecha para indicar "180°" ────────────────────────
    arc_r = R + 0.22
    theta_arr = np.linspace(np.radians(15), np.radians(165), 100)
    ax.plot(arc_r * np.cos(theta_arr), arc_r * np.sin(theta_arr),
            color=C_TEXTO2, lw=1.2, alpha=0.5, zorder=5)
    # Puntas de flecha
    ax.annotate('', xy=(arc_r * np.cos(np.radians(165)),
                        arc_r * np.sin(np.radians(165))),
                xytext=(arc_r * np.cos(np.radians(158)),
                        arc_r * np.sin(np.radians(158))),
                arrowprops=dict(arrowstyle='->', color=C_TEXTO2,
                                lw=1.5),
                zorder=6)
    ax.annotate('', xy=(arc_r * np.cos(np.radians(15)),
                        arc_r * np.sin(np.radians(15))),
                xytext=(arc_r * np.cos(np.radians(22)),
                        arc_r * np.sin(np.radians(22))),
                arrowprops=dict(arrowstyle='->', color=C_TEXTO2,
                                lw=1.5),
                zorder=6)
    ax.text(cx, arc_r + 0.04, '180° de visibilidad',
            color=C_TEXTO2, fontsize=10, fontstyle='italic',
            ha='center', va='bottom', zorder=6)

    # ── Etiqueta "Tierra" ──────────────────────────────────────────
    ax.text(cx, -0.06, 'Estación Terrena', color=C_TIERRA,
            fontsize=10, fontweight='bold', ha='center', va='top',
            zorder=12)

    # ── Leyenda esquemática (abajo, limpia) ────────────────────────
    legend_elements = [
        mpatches.Patch(facecolor=C_NOCOMM, alpha=0.30,
                       edgecolor=C_TEXTO2, lw=0.8,
                       label='Sin Enlace  (BER inaceptable)'),
        mpatches.Patch(facecolor=C_BPSK, alpha=0.50,
                       edgecolor=C_TEXTO2, lw=0.8,
                       label=f'BPSK — Rb = {RB_BPSK} kbps  (Eb/N₀ ≥ {EBN0_UMBRAL} dB)'),
        mpatches.Patch(facecolor=C_QPSK, alpha=0.55,
                       edgecolor=C_TEXTO2, lw=0.8,
                       label=f'QPSK — Rb = {RB_QPSK} kbps  (Eb/N₀ QPSK ≥ {EBN0_UMBRAL} dB → BPSK ≥ {EBN0_UMBRAL + 3:.1f} dB)'),
    ]
    ax.legend(handles=legend_elements,
              loc='lower center', bbox_to_anchor=(0.5, -0.02),
              ncol=1, fontsize=10, frameon=True,
              facecolor='white', edgecolor=C_TEXTO2,
              framealpha=0.95)

    # ── Título ─────────────────────────────────────────────────────
    ax.set_title(
        'Esquema de Cobertura Adaptativa — Antena Rastreadora 180°\n'
        f'BW = {BW} kHz  ·  Altitud LEO = 400 km',
        fontsize=15, fontweight='bold', color=C_TEXTO, pad=10)

    # ── Límites del canvas ─────────────────────────────────────────
    ax.set_xlim(-1.50, 1.50)
    ax.set_ylim(-0.30, 1.55)

    # ── Guardar ────────────────────────────────────────────────────
    ts   = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    dest = Path('resultados') / ts
    dest.mkdir(parents=True, exist_ok=True)

    ruta = dest / 'esquema_cobertura_180.png'
    fig.savefig(ruta, dpi=200, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close(fig)
    print(f"[✓] Esquema guardado: {ruta.resolve()}")
    return ruta


if __name__ == '__main__':
    generar_esquema()
