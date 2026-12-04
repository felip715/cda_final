#!/usr/bin/env python3
"""
orbita_animacion.py — Proyecto Atenea
=======================================
Animación interactiva de enlace adaptativo SDR.

Panel izquierdo : Esquema 180° con posición del satélite en movimiento.
Panel derecho   : Curva BER teórica con DOS puntos móviles recorriendo
                  la MISMA curva simultáneamente, separados 3 dB.

  • Punto BPSK (ámbar)  — Eb/N₀ según FSPL
  • Punto QPSK (verde)  — Eb/N₀ = BPSK − 3 dB  (mismo canal, 2 bits/sym)

Conmutación adaptativa:
  Eb/N₀(BPSK) < 9.6 dB               → Sin enlace
  Eb/N₀(BPSK) ≥ 9.6 dB, QPSK < 9.6  → Transmite BPSK  (13.3 kbps)
  Eb/N₀(QPSK) ≥ 9.6 dB              → Transmite QPSK  (26.6 kbps)

Controles: [ESPACIO] pausa/reanuda
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import Wedge
from scipy.special import erfc
from pathlib import Path
from datetime import datetime

# ========================================================================
#  PARÁMETROS DEL SISTEMA
# ========================================================================
R_e       = 6371.0                  # Radio Tierra [km]
H_ORB     = 400.0                   # Altitud orbital [km]
R_s       = R_e + H_ORB

EBN0_UMBRAL = 9.6                   # [dB] umbral BER
DELTA_QPSK  = 3.0                   # [dB] penalidad QPSK
RB_BPSK     = 13.3                  # kbps
RB_QPSK     = 26.6                  # kbps
BW          = 20                    # kHz

# Ángulos de transición (del análisis de orbita.py)
ANG_BPSK    = 29.0                  # ° paso → BPSK empieza
ANG_QPSK    = 46.6                  # ° paso → QPSK empieza

# ── Colores ────────────────────────────────────────────────────
FONDO    = '#ffffff'
PANEL    = '#f8fafc'
TEXTO    = '#1e293b'
TEXTO2   = '#475569'
BORDE    = '#cbd5e1'
C_NOCOMM = '#94a3b8'
C_BPSK   = '#f59e0b'
C_QPSK   = '#10b981'
C_UMBRAL = '#ef4444'
C_CURVA  = '#334155'
C_TIERRA = '#1e3a8a'


# ========================================================================
#  FÍSICA
# ========================================================================
def ebn0_en_angulo(ang_paso):
    """Eb/N₀ BPSK y QPSK [dB] para un ángulo de paso dado (0°–180°)."""
    elev   = ang_paso if ang_paso <= 90 else 180.0 - ang_paso
    elev   = max(0.01, min(elev, 90.0))
    e_rad  = np.radians(elev)
    d      = R_e * (np.sqrt((R_s / R_e)**2 - np.cos(e_rad)**2) - np.sin(e_rad))
    d_min  = H_ORB
    d_max  = np.sqrt(R_s**2 - R_e**2)
    mx     = 20.0 * np.log10(d_max / d_min)
    eb_b   = max(0.0, mx - 20.0 * np.log10(d / d_min))
    eb_q   = eb_b - DELTA_QPSK
    return eb_b, eb_q, mx


def ber_teorica(ebn0_db):
    """BER = ½·erfc(√(Eb/N₀_lin)) — válida para BPSK y QPSK Gray."""
    ebn0_db = np.atleast_1d(np.asarray(ebn0_db, dtype=float))
    return 0.5 * erfc(np.sqrt(10.0 ** (ebn0_db / 10.0)))


# ========================================================================
#  PRECÓMPUTO
# ========================================================================
_, _, EBN0_MAX = ebn0_en_angulo(90.0)

# Curva BER estática
X_BER = np.linspace(-4, 17, 600)
Y_BER = ber_teorica(X_BER)

# BER en el umbral
BER_UMBRAL = float(ber_teorica(np.array([EBN0_UMBRAL]))[0])

# Secuencia de ángulos para la animación
N_SWEEP = 420                # frames del barrido 0°→180°
N_PAD   = 40                 # pausa al inicio y al final
angulos = np.concatenate([
    np.full(N_PAD, 0.0),
    np.linspace(0, 180, N_SWEEP),
    np.full(N_PAD, 180.0),
])
TOTAL_FRAMES = len(angulos)


# ========================================================================
#  FIGURA Y EJES
# ========================================================================
fig = plt.figure(figsize=(19, 9.5))
fig.patch.set_facecolor(FONDO)

# Dos paneles lado a lado
ax_sky = fig.add_axes([0.02, 0.10, 0.42, 0.78])   # esquema 180°
ax_ber = fig.add_axes([0.52, 0.10, 0.46, 0.78])   # curva BER


# ────────────────────────────────────────────────────────────────
#  PANEL IZQUIERDO — Esquema 180° (estático)
# ────────────────────────────────────────────────────────────────
ax_sky.set_facecolor(FONDO)
ax_sky.set_aspect('equal')
ax_sky.axis('off')

R = 1.0  # radio del semicírculo

# Sectores coloreados (Wedge: ángulos mpl, 0°=derecha, CCW)
ax_sky.add_patch(Wedge((0, 0), R, 0, 180,
                       fc=C_NOCOMM, alpha=0.22, ec='none', zorder=2))
ax_sky.add_patch(Wedge((0, 0), R, ANG_BPSK, 180 - ANG_BPSK,
                       fc=C_BPSK, alpha=0.40, ec='none', zorder=3))
ax_sky.add_patch(Wedge((0, 0), R, ANG_QPSK, 180 - ANG_QPSK,
                       fc=C_QPSK, alpha=0.45, ec='none', zorder=4))

# Contorno del semicírculo
arc = np.linspace(0, np.pi, 300)
ax_sky.plot(R * np.cos(arc), R * np.sin(arc),
            color=TEXTO, lw=2, zorder=5)
ax_sky.plot([-R * 1.06, R * 1.06], [0, 0],
            color=TEXTO, lw=2, zorder=5)

# Líneas radiales de transición
for ang, col in [(ANG_BPSK, C_BPSK), (180 - ANG_BPSK, C_BPSK),
                 (ANG_QPSK, C_QPSK), (180 - ANG_QPSK, C_QPSK)]:
    r = np.radians(ang)
    ax_sky.plot([0, R * np.cos(r)], [0, R * np.sin(r)],
                '--', color=col, lw=1.2, alpha=0.55, zorder=3)

# Tierra
ax_sky.add_patch(Wedge((0, 0), 0.09, 0, 180,
                       fc=C_TIERRA, ec=C_TIERRA, alpha=0.85, zorder=10))
# Antena
ant_h = 0.045
ax_sky.add_patch(plt.Polygon([[0, 0.035 + ant_h], [-0.022, 0.035],
                               [0.022, 0.035]],
                              fc=C_UMBRAL, ec=C_UMBRAL, zorder=11))

# Etiquetas de zona
def _lbl(paso, r_f, txt, c, fs=10):
    m = np.radians(180 - paso)
    ax_sky.text(r_f * np.cos(m), r_f * np.sin(m), txt,
                color=c, fontsize=fs, fontweight='bold',
                ha='center', va='center', zorder=6)

_lbl(ANG_BPSK / 2, 0.48, 'SIN\nENLACE', TEXTO2, 9)
_lbl(180 - ANG_BPSK / 2, 0.48, 'SIN\nENLACE', TEXTO2, 9)
_lbl((ANG_BPSK + ANG_QPSK) / 2, 0.55, 'BPSK', '#b45309', 11)
_lbl(180 - (ANG_BPSK + ANG_QPSK) / 2, 0.55, 'BPSK', '#b45309', 11)
_lbl(90, 0.55, 'QPSK', '#047857', 14)

ax_sky.text(0, R + 0.08, 'Cénit (90°)', color=TEXTO, fontsize=11,
            fontweight='bold', ha='center', va='bottom')
ax_sky.text(-R - 0.04, -0.05, 'Entrada', color=TEXTO2, fontsize=10,
            ha='center', va='top')
ax_sky.text(R + 0.04, -0.05, 'Salida', color=TEXTO2, fontsize=10,
            ha='center', va='top')
ax_sky.text(0, -0.07, 'Estación Terrena', color=C_TIERRA, fontsize=9,
            fontweight='bold', ha='center', va='top')

ax_sky.set_xlim(-1.30, 1.30)
ax_sky.set_ylim(-0.18, 1.30)
ax_sky.set_title('Visión de Antena — 180°', color=TEXTO,
                 fontsize=14, fontweight='bold', pad=8)


# ────────────────────────────────────────────────────────────────
#  PANEL DERECHO — Curva BER (estático)
# ────────────────────────────────────────────────────────────────
ax_ber.set_facecolor(FONDO)

# Curva BER teórica
ax_ber.semilogy(X_BER, Y_BER, color=C_CURVA, lw=2.5, zorder=3,
                label=r'BER = $\frac{1}{2}\,\mathrm{erfc}(\sqrt{E_b/N_0})$')

# Umbral vertical a 9.6 dB
ax_ber.axvline(EBN0_UMBRAL, color=C_UMBRAL, ls='--', lw=1.8, alpha=0.8,
               zorder=4, label=f'Umbral BER: {EBN0_UMBRAL} dB')

# Umbral horizontal (BER en 9.6 dB)
ax_ber.axhline(BER_UMBRAL, color=C_UMBRAL, ls=':', lw=1, alpha=0.35, zorder=2)

# Piso de simulación Monte Carlo
ax_ber.axhline(1e-5, color=TEXTO2, ls=':', lw=1, alpha=0.35, zorder=2)
ax_ber.text(16.5, 1.4e-5, 'Piso sim. MC', color=TEXTO2, fontsize=8,
            ha='right', va='bottom', alpha=0.5)

# Anotación del BER en el umbral
ax_ber.annotate(f'BER ≈ {BER_UMBRAL:.1e}',
                xy=(EBN0_UMBRAL, BER_UMBRAL),
                xytext=(EBN0_UMBRAL + 2.5, BER_UMBRAL * 6),
                color=C_UMBRAL, fontsize=9.5, fontweight='bold',
                arrowprops=dict(arrowstyle='->', color=C_UMBRAL, lw=1.2),
                zorder=6)

# Formato
ax_ber.set_xlim(-4, 17)
ax_ber.set_ylim(1e-8, 0.5)
ax_ber.set_xlabel('Eb/N₀ [dB]', color=TEXTO, fontsize=12)
ax_ber.set_ylabel('BER (Tasa de Error de Bit)', color=TEXTO, fontsize=12)
ax_ber.set_title('Curva BER Teórica — BPSK / QPSK Gray',
                 color=TEXTO, fontsize=14, fontweight='bold', pad=8)
ax_ber.grid(True, alpha=0.2, color=TEXTO2, which='both')
ax_ber.tick_params(colors=TEXTO2)
for s in ax_ber.spines.values():
    s.set_edgecolor(BORDE)

ax_ber.legend(loc='upper right', fontsize=9.5, facecolor=PANEL,
              edgecolor=BORDE, labelcolor=TEXTO, framealpha=0.9)


# ────────────────────────────────────────────────────────────────
#  ARTISTAS DINÁMICOS
# ────────────────────────────────────────────────────────────────
# --- Esquema ---
sat_glow,  = ax_sky.plot([], [], 'o', color=TEXTO, ms=24,
                         alpha=0.15, zorder=13)
sat_dot,   = ax_sky.plot([], [], 'o', color=TEXTO, ms=13,
                         mec=TEXTO, mew=2, zorder=15)
sat_line,  = ax_sky.plot([], [], '-', color=TEXTO, lw=2,
                         alpha=0.6, zorder=12)
trail_arc, = ax_sky.plot([], [], '-', color='#2563eb', lw=3.5,
                         alpha=0.45, zorder=11)

# --- BER dots ---
bpsk_dot,  = ax_ber.plot([], [], 'o', color=C_BPSK, ms=15,
                         mec=TEXTO, mew=1.5, zorder=10)
qpsk_dot,  = ax_ber.plot([], [], 'o', color=C_QPSK, ms=15,
                         mec=TEXTO, mew=1.5, zorder=10)
# Crosshair lines
bpsk_hl,   = ax_ber.plot([], [], '--', color=C_BPSK, lw=1, alpha=0.4, zorder=8)
bpsk_vl,   = ax_ber.plot([], [], '--', color=C_BPSK, lw=1, alpha=0.4, zorder=8)
qpsk_hl,   = ax_ber.plot([], [], '--', color=C_QPSK, lw=1, alpha=0.4, zorder=8)
qpsk_vl,   = ax_ber.plot([], [], '--', color=C_QPSK, lw=1, alpha=0.4, zorder=8)
# Gap connector
gap_ln,    = ax_ber.plot([], [], '-', color=TEXTO2, lw=1.5, alpha=0.4, zorder=9)
# 3 dB label
gap_txt    = ax_ber.text(0, 0, '', color=TEXTO, fontsize=10,
                         fontweight='bold', ha='center', va='bottom',
                         bbox=dict(fc=FONDO, ec=TEXTO2, alpha=0.8,
                                   boxstyle='round,pad=0.2'),
                         zorder=12)

# --- Info boxes (posición fija en axes coords) ---
bpsk_info = ax_ber.text(0.97, 0.62, '', transform=ax_ber.transAxes,
                        fontsize=10, fontfamily='monospace', color=C_BPSK,
                        fontweight='bold', ha='right', va='top',
                        bbox=dict(fc=FONDO, ec=C_BPSK, alpha=0.9,
                                  boxstyle='round,pad=0.4', lw=1.5),
                        zorder=20)
qpsk_info = ax_ber.text(0.97, 0.42, '', transform=ax_ber.transAxes,
                        fontsize=10, fontfamily='monospace', color=C_QPSK,
                        fontweight='bold', ha='right', va='top',
                        bbox=dict(fc=FONDO, ec=C_QPSK, alpha=0.9,
                                  boxstyle='round,pad=0.4', lw=1.5),
                        zorder=20)

# --- Status bar (top center) ---
status_txt = fig.text(0.50, 0.955, '', fontsize=16, fontweight='bold',
                      ha='center', va='center', color=TEXTO,
                      bbox=dict(fc=PANEL, ec=TEXTO2, alpha=0.95,
                                boxstyle='round,pad=0.6'))

# --- Info bar (bottom center) ---
info_txt   = fig.text(0.50, 0.025, '', fontsize=11, ha='center', va='bottom',
                      color=TEXTO2, fontfamily='monospace',
                      bbox=dict(fc=PANEL, ec=BORDE, alpha=0.9,
                                boxstyle='round,pad=0.4'))


# ========================================================================
#  CONTROL DE PAUSA
# ========================================================================
pausado = [False]

def on_key(event):
    if event.key == ' ':
        pausado[0] = not pausado[0]

fig.canvas.mpl_connect('key_press_event', on_key)

frame_idx = [0]   # mutable para closure


# ========================================================================
#  FUNCIÓN DE ACTUALIZACIÓN
# ========================================================================
def update(_):
    if pausado[0]:
        return []

    idx = frame_idx[0] % TOTAL_FRAMES
    frame_idx[0] += 1
    ang = angulos[idx]

    # ── Física ─────────────────────────────────────────────────
    eb_b, eb_q, _ = ebn0_en_angulo(ang)

    ber_b = float(ber_teorica(np.array([eb_b]))[0])
    ber_q_raw = eb_q if eb_q > -3.9 else -3.9
    ber_q = float(ber_teorica(np.array([ber_q_raw]))[0])

    # ── Modo activo ────────────────────────────────────────────
    if eb_q >= EBN0_UMBRAL:
        modo, m_col = 'QPSK', C_QPSK
        m_txt = f'▶  TRANSMITIENDO EN QPSK — {RB_QPSK} kbps  ({BW} kHz)'
    elif eb_b >= EBN0_UMBRAL:
        modo, m_col = 'BPSK', C_BPSK
        m_txt = f'▶  TRANSMITIENDO EN BPSK — {RB_BPSK} kbps  ({BW} kHz)'
    else:
        modo, m_col = 'NADA', C_NOCOMM
        m_txt = '○  SIN ENLACE — BER inaceptable'

    # ── Panel izquierdo: satélite ──────────────────────────────
    mpl_rad = np.radians(180.0 - ang)
    sx = R * np.cos(mpl_rad)
    sy = R * np.sin(mpl_rad)

    sat_dot.set_data([sx], [sy]);    sat_dot.set_color(m_col)
    sat_glow.set_data([sx], [sy]);   sat_glow.set_color(m_col)
    sat_line.set_data([0, sx], [0, sy]); sat_line.set_color(m_col)

    # Arco recorrido
    if ang > 0.5:
        n_t = max(2, int(ang))
        t_paso = np.linspace(0, ang, n_t)
        t_mpl  = np.radians(180 - t_paso)
        trail_arc.set_data(R * np.cos(t_mpl), R * np.sin(t_mpl))
        trail_arc.set_color(m_col)
    else:
        trail_arc.set_data([], [])

    # ── Panel derecho: puntos BER ──────────────────────────────
    ber_b_vis = max(ber_b, 1e-8)
    ber_q_vis = max(ber_q, 1e-8)
    eq_vis    = max(eb_q, -3.9)

    bpsk_dot.set_data([eb_b], [ber_b_vis])
    qpsk_dot.set_data([eq_vis], [ber_q_vis])

    # Resaltar el modo activo (tamaño y opacidad)
    if modo == 'QPSK':
        bpsk_dot.set_markersize(11); bpsk_dot.set_alpha(0.55)
        qpsk_dot.set_markersize(16); qpsk_dot.set_alpha(1.0)
    elif modo == 'BPSK':
        bpsk_dot.set_markersize(16); bpsk_dot.set_alpha(1.0)
        qpsk_dot.set_markersize(11); qpsk_dot.set_alpha(0.55)
    else:
        bpsk_dot.set_markersize(11); bpsk_dot.set_alpha(0.45)
        qpsk_dot.set_markersize(11); qpsk_dot.set_alpha(0.45)

    # Crosshair lines
    bpsk_hl.set_data([-4, eb_b], [ber_b_vis, ber_b_vis])
    bpsk_vl.set_data([eb_b, eb_b], [1e-8, ber_b_vis])
    qpsk_hl.set_data([-4, eq_vis], [ber_q_vis, ber_q_vis])
    qpsk_vl.set_data([eq_vis, eq_vis], [1e-8, ber_q_vis])

    # Gap connector + label "3 dB"
    gap_ln.set_data([eq_vis, eb_b], [ber_q_vis, ber_b_vis])
    mid_x = (eb_b + eq_vis) / 2
    mid_y = np.sqrt(ber_b_vis * ber_q_vis)          # media geométrica (log)
    gap_txt.set_position((mid_x, mid_y * 1.8))
    gap_txt.set_text('3 dB')

    # Info boxes
    ber_b_str = f'{ber_b:.1e}' if ber_b >= 1e-8 else '< 1e-8'
    ber_q_str = f'{ber_q:.1e}' if ber_q >= 1e-8 else '< 1e-8'
    bpsk_info.set_text(f' BPSK (●)\n Eb/N₀: {eb_b:5.1f} dB\n BER  : {ber_b_str}')
    qpsk_info.set_text(f' QPSK (●)\n Eb/N₀: {eb_q:5.1f} dB\n BER  : {ber_q_str}')

    # Borde activo más grueso
    bpsk_info.get_bbox_patch().set_linewidth(2.5 if modo == 'BPSK' else 1.0)
    qpsk_info.get_bbox_patch().set_linewidth(2.5 if modo == 'QPSK' else 1.0)

    # ── Status + info bars ─────────────────────────────────────
    status_txt.set_text(m_txt)
    status_txt.set_color(m_col)
    status_txt.get_bbox_patch().set_edgecolor(m_col)

    progreso = ang / 180.0 * 100
    info_txt.set_text(
        f'Ángulo de paso: {ang:6.1f}° / 180°  │  '
        f'Progreso: {progreso:5.1f}%  │  '
        f'Eb/N₀ BPSK: {eb_b:5.1f} dB  │  '
        f'Eb/N₀ QPSK: {eb_q:5.1f} dB  │  '
        f'[ESPACIO] Pausa'
    )

    return []


# ========================================================================
#  LANZAR ANIMACIÓN
# ========================================================================
import sys

ani = animation.FuncAnimation(fig, update,
                              frames=TOTAL_FRAMES,
                              interval=45,       # ~22 fps
                              blit=False,
                              repeat=True)

# Si se pasa --save, guardar GIF antes de mostrar (puede tardar ~60s)
if '--save' in sys.argv:
    try:
        ts   = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
        dest = Path('resultados') / ts
        dest.mkdir(parents=True, exist_ok=True)
        ruta = dest / 'enlace_adaptativo.gif'
        print(f"\n[⏳] Guardando animación en: {ruta.resolve()}")
        print("     (esto puede tardar 1-2 min...)\n")
        ani.save(str(ruta), writer='pillow', fps=18, dpi=100,
                 savefig_kwargs=dict(facecolor=FONDO))
        print(f"[✓] Animación guardada: {ruta.resolve()}\n")
    except Exception as e:
        print(f"[!] No se pudo guardar GIF: {e}\n")

print("\n[▶] Abriendo animación interactiva...")
print("    Controles: [ESPACIO] pausa/reanuda\n")
plt.show()
