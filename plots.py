"""
plots.py — Proyecto Atenea
==========================
Graficador modular: cada gráfica se guarda individualmente con número de orden
en una carpeta resultados/YYYY-MM-DD_HH-MM-SS/. Etiquetas en español.

Orden de gráficas:
  01 – Señal temporal dosímetro (original)
  02 – Barrido MSE + SQNR vs μ
  03 – Histograma bits ANTES scrambler
  04 – Histograma bits DESPUÉS scrambler
  05 – Señal original vs recuperada (cuantización)
  06 – Barrido ISI vs SPS (justificación sps=8 y span=8)
  07 – Comparación roll-off α en tiempo y frecuencia
  08 – PSD señal BPSK transmitida
  09 – PSD señal QPSK transmitida
  10 – Diagrama de ojo BPSK
  11 – Diagrama de ojo QPSK
  12 – Constelación BPSK (ideal vs recibida 4 dB)
  13 – Constelación QPSK (ideal vs recibida 4 dB)
  14 – Curva BER comparativa BPSK vs QPSK
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import matplotlib
matplotlib.use("Agg")                  # sin display interactivo (WSL-safe)
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from scipy.signal import welch
from datetime import datetime
from pathlib import Path

from lab2_modulacion import (CONST_BPSK, CONST_QPSK,
                              crear_filtro_rrc, barrido_isi)

# ── Estilo global ────────────────────────────────────────────
matplotlib.rcParams.update({
    "font.family":    "DejaVu Sans",
    "font.size":       10,
    "axes.titlesize":  11,
    "axes.labelsize":  10,
    "legend.fontsize":  9,
    "lines.linewidth":  1.5,
    "figure.dpi":      120,
    "axes.grid":       True,
    "grid.color":      "#e0e0e0",
    "grid.linestyle":  "--",
    "grid.linewidth":  0.6,
})

C_TX   = "#1f77b4"   # azul
C_RX   = "#ff7f0e"   # naranja
C_BPSK = "#2ca02c"   # verde
C_QPSK = "#d62728"   # rojo


# ============================================================
class Graficador:
    """
    Genera y guarda cada gráfica individualmente.
    Uso:
        g = Graficador(cfg)
        g.lab1(lab1_res)
        g.lab2(lab1_res, lab2_bpsk, lab2_qpsk)
        g.lab3(lab2_bpsk, lab2_qpsk, lab3_res)
        g.mostrar()   # imprime resumen y genera analisis.txt
    """

    def __init__(self, cfg, carpeta_base="resultados"):
        ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self.carpeta = Path(carpeta_base) / ts
        self.carpeta.mkdir(parents=True, exist_ok=True)
        self.cfg     = cfg
        self._rutas  = []        # rutas de archivos guardados
        self._cnt    = 0         # contador de gráficas
        print(f"\n[Plots] Carpeta de resultados: {self.carpeta.resolve()}\n")

    # ----------------------------------------------------------
    def _guardar(self, fig, nombre):
        self._cnt += 1
        nombre_archivo = f"{self._cnt:02d}_{nombre}.png"
        ruta = self.carpeta / nombre_archivo
        fig.savefig(ruta, dpi=150, bbox_inches="tight")
        plt.close(fig)
        self._rutas.append(ruta)
        print(f"  [{self._cnt:02d}] {nombre_archivo}")
        return ruta

    def _fig(self, w=9, h=5):
        return plt.subplots(figsize=(w, h))

    # ==========================================================
    # LAB 1  (14 gráficas — estructura del informe de referencia)
    # ==========================================================

    def lab1(self, r):
        self._p01_senal_temporal(r)
        self._p02_espectro_frecuencia(r)
        self._p03b_barrido_mu_bipolar(r)
        self._p03c_barrido_mu_unipolar(r)
        self._p03d_barrido_mu_comparativa(r)
        self._p04_barras_sqnr(r)
        self._p05_barras_mse(r)
        self._p06_detalle_cuantizacion(r)
        self._p07_espaciado_niveles(r)
        self._p08_hist_amplitudes_uni(r)
        self._p09_hist_amplitudes_nuni(r)
        self._p09b_hist_amplitudes_unip(r)
        self._p09c_hist_amplitudes_comparativa(r)
        self._p10_comparativa_bits_barras(r)
        self._p14_evolucion_entropia(r)
        self._p15_rendimientos_decrecientes_L(r)

    # ── 01: Señal en el tiempo ─────────────────────────────────
    def _p01_senal_temporal(self, r):
        fig, ax = self._fig(9, 4)
        ax.plot(r["t"], r["senal_orig"], color=C_TX, lw=0.9, alpha=0.85)
        ax.set_title("Señal del Dosímetro Espacial Cargada")
        ax.set_xlabel("Tiempo (s)")
        ax.set_ylabel("Amplitud Normalizada")
        ax.set_xlim(r["t"][0], r["t"][-1])
        self._guardar(fig, "senal_temporal_dosimetro")

    # ── 02: Espectro de frecuencia (lineal, un solo lado) ──────
    def _p02_espectro_frecuencia(self, r):
        fs   = r["fs"]
        sig  = r["senal_orig"]
        N    = len(sig)
        freq = np.fft.rfftfreq(N, d=1.0/fs)
        amp  = 2.0 / N * np.abs(np.fft.rfft(sig))
        fig, ax = self._fig(9, 4)
        ax.plot(freq, amp, color=C_TX, lw=0.8)
        ax.set_title("Espectro de Frecuencia de la Señal del Dosímetro")
        ax.set_xlabel("Frecuencia (Hz)")
        ax.set_ylabel("Amplitud")
        ax.set_xlim(0, fs / 2)
        self._guardar(fig, "espectro_frecuencia")

    # ── 03: Barridos de MSE y SQNR vs μ ────────────────────────
    def _p03b_barrido_mu_bipolar(self, r):
        mu_opt = r["mu_optimo"]
        i_opt  = int(np.argmin(r["mse_vals"]))
        mu_v   = r["mu_vals"]
        mse_v  = r["mse_vals"]
        sqnr_v = r["sqnr_vals"]

        fig, (ax_mse, ax_sqnr) = plt.subplots(1, 2, figsize=(13, 5))

        ax_mse.semilogy(mu_v, mse_v, color=C_RX, lw=1.4)
        ax_mse.axvline(mu_opt, color=C_RX, ls="--", lw=1.5, label=f"μ óptimo = {mu_opt:.0f}")
        ax_mse.scatter([mu_v[i_opt]], [mse_v[i_opt]], color=C_RX, zorder=5, s=80, label=f"MSE mín = {mse_v[i_opt]:.2e}")
        ax_mse.set_xlabel("Parámetro μ")
        ax_mse.set_ylabel("MSE (escala log)")
        ax_mse.set_title("Error Cuadrático Medio vs μ\n↓ menor MSE = mejor reconstrucción")
        ax_mse.set_xlim(mu_v[0], mu_v[-1])
        ax_mse.legend()

        ax_sqnr.plot(mu_v, sqnr_v, color=C_RX, lw=1.4)
        ax_sqnr.axvline(mu_opt, color=C_RX, ls="--", lw=1.5, label=f"μ óptimo = {mu_opt:.0f}")
        ax_sqnr.scatter([mu_v[i_opt]], [sqnr_v[i_opt]], color=C_RX, zorder=5, s=80, label=f"SQNR máx = {sqnr_v[i_opt]:.1f} dB")
        ax_sqnr.set_xlabel("Parámetro μ")
        ax_sqnr.set_ylabel("SQNR [dB]")
        ax_sqnr.set_title("Relación Señal-Ruido vs μ\n↑ mayor SQNR = mejor reconstrucción")
        ax_sqnr.set_xlim(mu_v[0], mu_v[-1])
        ax_sqnr.legend()

        fig.suptitle(f"Barrido μ (Ley-μ Bipolar) — Dosímetro Espacial\nμ óptimo = {mu_opt:.0f}", fontsize=10, fontweight="bold")
        plt.tight_layout()
        self._guardar(fig, "barrido_mse_sqnr_mu_bipolar")

    def _p03c_barrido_mu_unipolar(self, r):
        mu_opt = r["mu_optimo_unip"]
        i_opt  = int(np.argmin(r["mse_vals_u"]))
        mu_v   = r["mu_vals"]
        mse_v  = r["mse_vals_u"]
        sqnr_v = r["sqnr_vals_u"]

        fig, (ax_mse, ax_sqnr) = plt.subplots(1, 2, figsize=(13, 5))

        ax_mse.semilogy(mu_v, mse_v, color=C_BPSK, lw=1.4)
        ax_mse.axvline(mu_opt, color=C_BPSK, ls="--", lw=1.5, label=f"μ óptimo = {mu_opt:.0f}")
        ax_mse.scatter([mu_v[i_opt]], [mse_v[i_opt]], color=C_BPSK, zorder=5, s=80, label=f"MSE mín = {mse_v[i_opt]:.2e}")
        ax_mse.set_xlabel("Parámetro μ")
        ax_mse.set_ylabel("MSE (escala log)")
        ax_mse.set_title("Error Cuadrático Medio vs μ\n↓ menor MSE = mejor reconstrucción")
        ax_mse.set_xlim(mu_v[0], mu_v[-1])
        ax_mse.legend()

        ax_sqnr.plot(mu_v, sqnr_v, color=C_BPSK, lw=1.4)
        ax_sqnr.axvline(mu_opt, color=C_BPSK, ls="--", lw=1.5, label=f"μ óptimo = {mu_opt:.0f}")
        ax_sqnr.scatter([mu_v[i_opt]], [sqnr_v[i_opt]], color=C_BPSK, zorder=5, s=80, label=f"SQNR máx = {sqnr_v[i_opt]:.1f} dB")
        ax_sqnr.set_xlabel("Parámetro μ")
        ax_sqnr.set_ylabel("SQNR [dB]")
        ax_sqnr.set_title("Relación Señal-Ruido vs μ\n↑ mayor SQNR = mejor reconstrucción")
        ax_sqnr.set_xlim(mu_v[0], mu_v[-1])
        ax_sqnr.legend()

        fig.suptitle(f"Barrido μ (Ley-μ Unipolar) — Dosímetro Espacial\nμ óptimo = {mu_opt:.0f}", fontsize=10, fontweight="bold")
        plt.tight_layout()
        self._guardar(fig, "barrido_mse_sqnr_mu_unipolar")

    def _p03d_barrido_mu_comparativa(self, r):
        mu_v   = r["mu_vals"]
        
        mse_b  = r["mse_vals"]
        sqnr_b = r["sqnr_vals"]
        mu_b = r["mu_optimo"]
        i_b  = int(np.argmin(mse_b))
        
        mse_un = r["mse_vals_u"]
        sqnr_un = r["sqnr_vals_u"]
        mu_un = r["mu_optimo_unip"]
        i_un  = int(np.argmin(mse_un))

        fig, (ax_mse, ax_sqnr) = plt.subplots(1, 2, figsize=(13, 5))

        ax_mse.semilogy(mu_v, mse_b, color=C_RX, lw=1.4, label="No Unif Bipolar")
        ax_mse.scatter([mu_b], [mse_b[i_b]], color=C_RX, zorder=5, s=60)
        ax_mse.semilogy(mu_v, mse_un, color=C_BPSK, lw=1.4, label="No Unif Unipolar")
        ax_mse.scatter([mu_un], [mse_un[i_un]], color=C_BPSK, zorder=5, s=60)
        
        ax_mse.set_xlabel("Parámetro μ")
        ax_mse.set_ylabel("MSE (escala log)")
        ax_mse.set_title("Comparativa de MSE vs μ")
        ax_mse.set_xlim(mu_v[0], mu_v[-1])
        ax_mse.legend()

        ax_sqnr.plot(mu_v, sqnr_b, color=C_RX, lw=1.4, label="No Unif Bipolar")
        ax_sqnr.scatter([mu_b], [sqnr_b[i_b]], color=C_RX, zorder=5, s=60)
        ax_sqnr.plot(mu_v, sqnr_un, color=C_BPSK, lw=1.4, label="No Unif Unipolar")
        ax_sqnr.scatter([mu_un], [sqnr_un[i_un]], color=C_BPSK, zorder=5, s=60)
        
        ax_sqnr.set_xlabel("Parámetro μ")
        ax_sqnr.set_ylabel("SQNR [dB]")
        ax_sqnr.set_title("Comparativa de SQNR vs μ")
        ax_sqnr.set_xlim(mu_v[0], mu_v[-1])
        ax_sqnr.legend()

        fig.suptitle("Superposición Comparativa de Barrido μ: Bipolar vs Unipolar", fontsize=11, fontweight="bold")
        plt.tight_layout()
        self._guardar(fig, "barrido_mse_sqnr_mu_comparativa")

    # ── helpers ────────────────────────────────────────────────
    def _entropia_bits(self, bits):
        p1 = float(np.sum(bits)) / max(len(bits), 1)
        p0 = 1.0 - p1
        H  = -(p0*np.log2(p0+1e-15) + p1*np.log2(p1+1e-15))
        return float(H), float(p0), float(p1)

    def _hist_bits_conteo(self, ax, bits, titulo):
        """Histograma de bits con CONTEO absoluto (igual que el informe de referencia)."""
        n0 = int(np.sum(bits == 0))
        n1 = int(np.sum(bits == 1))
        H, _, _ = self._entropia_bits(bits)
        bars = ax.bar(["0", "1"], [n0, n1], color=[C_TX, C_RX], edgecolor="none")
        for b, v in zip(bars, [n0, n1]):
            ax.text(b.get_x()+b.get_width()/2, b.get_height()*1.01,
                    f"{v:,}", ha="center", va="bottom", fontsize=9)
        ax.set_title(f"{titulo}\nH = {H:.4f} bits/símbolo")
        ax.set_xlabel("Bit"); ax.set_ylabel("Frecuencia")

    def _entropia_acum(self, bits, paso_fino=10, n_fino=None):
        """
        Muestreo denso (paso_fino) para los primeros n_fino bits,
        luego muestreo normal (n//200) para el resto.
        n_fino se lee del config (entropia_bits_visibles); default 3000.
        """
        if n_fino is None:
            n_fino = self.cfg["lab1"].get("entropia_bits_visibles", 3000)
        n   = len(bits)
        xs  = list(range(paso_fino, min(n_fino, n) + 1, paso_fino))
        paso_grueso = max(1, n // 200)
        inicio_grueso = (min(n_fino, n) // paso_grueso + 1) * paso_grueso
        xs += list(range(inicio_grueso, n + 1, paso_grueso))
        xs  = sorted(set(xs))

        Hs = []
        cum = np.cumsum(bits.astype(np.int64))
        for k in xs:
            p1 = float(cum[k - 1]) / k
            p0 = 1.0 - p1
            Hs.append(-(p0 * np.log2(p0 + 1e-15) + p1 * np.log2(p1 + 1e-15)))
        return np.array(xs), np.array(Hs)

    def _hist_bits(self, ax, bits, titulo):
        H, p0, p1 = self._entropia_bits(bits)
        bars = ax.bar(["Bit '0'", "Bit '1'"], [p0, p1],
                      color=[C_TX, C_RX], edgecolor="black", width=0.45)
        ax.axhline(0.5, color="gray", ls="--", lw=1, label="Ideal 50%")
        for b, v in zip(bars, [p0, p1]):
            ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.012,
                    f"{v:.3f}", ha="center", fontsize=9)
        ax.set_title(f"{titulo}\nH = {H:.4f} bits/símbolo")
        ax.set_ylabel("Probabilidad P(bit)")
        ax.set_ylim(0, 0.72)
        ax.legend()

    # ── 04: Barras SQNR comparativas ──────────────────────────
    def _p04_barras_sqnr(self, r):
        fig, ax = self._fig(8, 5)
        vals = [r["sqnr_uni"], r["sqnr_nuni"], r["sqnr_unip"]]
        mu_bi = r.get("mu_optimo", 0)
        mu_un = r.get("mu_optimo_unip", 0)
        bars = ax.bar(["Uniforme", f"No Unif Bipolar\n(μ={mu_bi:.0f})", f"No Unif Unipolar\n(μ={mu_un:.0f})"],
                      vals, color=[C_TX, C_RX, C_BPSK], edgecolor="none")
        for b, v in zip(bars, vals):
            ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.3,
                    f"{v:.2f}", ha="center", fontsize=10, fontweight="bold")
        ax.set_ylabel("SQNR (dB)")
        ax.set_title("Comparación de SQNR")
        ax.set_ylim(0, max(vals)*1.15)
        self._guardar(fig, "comparacion_sqnr")

    # ── 05: Barras MSE comparativas ────────────────────────────
    def _p05_barras_mse(self, r):
        fig, ax = self._fig(8, 5)
        vals = [r["mse_uni"], r["mse_nuni"], r["mse_unip"]]
        mu_bi = r.get("mu_optimo", 0)
        mu_un = r.get("mu_optimo_unip", 0)
        bars = ax.bar(["Uniforme", f"No Unif Bipolar\n(μ={mu_bi:.0f})", f"No Unif Unipolar\n(μ={mu_un:.0f})"],
                      vals, color=[C_TX, C_RX, C_BPSK], edgecolor="none")
        for b, v in zip(bars, vals):
            ax.text(b.get_x()+b.get_width()/2, b.get_height()*1.02,
                    f"{v:.2e}", ha="center", fontsize=9, fontweight="bold")
        ax.set_ylabel("MSE")
        ax.set_title("Comparación de Error Cuadrático Medio")
        ax.yaxis.set_major_formatter(
            matplotlib.ticker.ScalarFormatter(useMathText=True))
        self._guardar(fig, "comparacion_mse")

    # ── 06: Detalle de niveles de cuantización (staircase zoom) ─
    def _p06_detalle_cuantizacion(self, r):
        """
        Genera 5 variantes en progresión escalonada para la zona de pendiente suave.
        1. Original
        2. + Uniforme
        3. + Bipolar
        4. + Unipolar
        5. Original + Unipolar (Ganador)
        """
        t    = r["t"]
        orig = r["senal_orig"]
        N    = len(orig)
        win  = self.cfg["lab1"].get("detalle_ventana_muestras", 30)
        step = self.cfg["lab1"].get("detalle_paso_muestras", 10)

        var  = np.array([np.std(orig[i:i+win])   for i in range(0, N-win, step)])
        mean = np.array([np.mean(orig[i:i+win])  for i in range(0, N-win, step)])
        med_var = np.median(var)

        def _best(mask, fallback):
            idx = np.where(mask)[0]
            return idx[len(idx)//2] * step if len(idx) else fallback

        # Pendiente suave: variación baja-moderada, lejos de los extremos
        i0 = _best((var > med_var*0.3) & (var < med_var*0.8)
                  & (np.abs(mean) < np.percentile(np.abs(mean), 50)), N//5*3)
        i1 = min(i0 + win, N)

        self._cnt += 1  # reserva el número 06 en la secuencia
        
        for step_idx in range(1, 6):
            fig, ax = self._fig(9, 4)
            
            # 1. Señal Original (siempre presente, opacidad reducida si hay otras)
            alpha_orig = 0.9 if step_idx in (1,) else 0.45
            ax.plot(t[i0:i1], orig[i0:i1], "k-", lw=2.5, alpha=alpha_orig, label="Señal Original")
            
            # 2. Uniforme
            if step_idx in (2, 3, 4):
                ax.step(t[i0:i1], r["recon_uni"][i0:i1], color=C_TX, where="post", lw=1.8, label="Uniforme")
                
            # 3. Bipolar
            if step_idx in (3, 4):
                ax.step(t[i0:i1], r["recon_nuni"][i0:i1], color=C_RX, ls="--", where="post", lw=1.8, 
                        label=f"No Unif Bipolar (μ={r['mu_optimo']:.0f})")
                        
            # 4. Unipolar
            if step_idx in (4, 5):
                lw_unip = 2.0 if step_idx == 5 else 1.8
                ls_unip = "-" if step_idx == 5 else ":"
                mu_un_val = r.get('mu_optimo_unip', r['mu_optimo'])
                ax.step(t[i0:i1], r["recon_unip"][i0:i1], color=C_BPSK, ls=ls_unip, where="post", lw=lw_unip, 
                        label=f"No Unif Unipolar (μ={mu_un_val:.0f})")

            ax.set_xlabel("Tiempo (s)")
            ax.set_ylabel("Amplitud Normalizada")
            ax.set_title(f"Detalle de Cuantización — Pendiente Suave (Progresión {step_idx}/5)")
            ax.set_xlim(t[i0], t[i1-1])
            ax.legend(loc="upper right", fontsize=9)
            
            sufijo = ["1_original_sola", "2_uniforme", "3_bipolar", "4_todas", "5_unipolar_ganador"][step_idx-1]
            nombre = f"06_0{step_idx}_{sufijo}_detalle.png"
            ruta = self.carpeta / nombre
            fig.savefig(ruta, dpi=150, bbox_inches="tight")
            plt.close(fig)
            self._rutas.append(ruta)
            print(f"  [06_0{step_idx}] {nombre}")

    # ── 07: Comparación del espaciado de niveles ───────────────
    def _p07_espaciado_niveles(self, r):
        from lab1_fuente import expandir_mu, expandir_mu_unipolar
        L = 256
        niveles_uni  = np.linspace(-1, 1, L)
        dom_bipolar  = np.linspace(-1, 1, L)
        dom_unipolar = np.linspace(0, 1, L)
        niveles_nuni = expandir_mu(dom_bipolar, r["mu_optimo"])
        mu_un = r.get("mu_optimo_unip", r["mu_optimo"])
        niveles_unip = expandir_mu_unipolar(dom_unipolar, mu_un)

        fig, ax = self._fig(9, 6)
        for y in niveles_uni:
            ax.hlines(y, 0, 1, colors=C_TX, lw=0.4, alpha=0.7)
        for y in niveles_nuni:
            ax.hlines(y, 1.2, 2.2, colors=C_RX, lw=0.4, alpha=0.7)
        for y in niveles_unip:
            ax.hlines(y, 2.4, 3.4, colors=C_BPSK, lw=0.4, alpha=0.7)

        ax.set_xlim(-0.1, 3.5)
        ax.set_ylim(-1.1, 1.1)
        ax.set_xticks([])
        ax.set_ylabel("Amplitud de la Señal")
        ax.set_title("Comparación del Espaciado de Niveles (L=256)")
        
        ax.text(0.5, -1.07, "Uniforme", ha="center", fontsize=9, color=C_TX)
        ax.text(1.7, -1.07, f"NU Bipolar (μ={r['mu_optimo']:.0f})", ha="center", fontsize=9, color=C_RX)
        ax.text(2.9, -1.07, f"NU Unipolar (μ={mu_un:.0f})", ha="center", fontsize=9, color=C_BPSK)
        
        from matplotlib.lines import Line2D
        legend_elem = [
            Line2D([0],[0], color=C_TX, lw=1.5, label="Niveles Uniformes"),
            Line2D([0],[0], color=C_RX, lw=1.5, label="Niveles Bipolares (Ley-μ)"),
            Line2D([0],[0], color=C_BPSK, lw=1.5, label="Niveles Unipolares (Ley-μ)")
        ]
        ax.legend(handles=legend_elem, loc="upper right", fontsize=8)
        self._guardar(fig, "espaciado_niveles")

    # ── 08 / 09: Histogramas de amplitudes (uno por esquema) ───
    def _p08_hist_amplitudes_uni(self, r):
        idx = r["idx_uni"].astype(int)
        bins = np.arange(0, 257) - 0.5
        fig, ax = self._fig(8, 4)
        ax.hist(idx, bins=bins, color=C_TX, edgecolor="black", linewidth=0.2)
        ax.set_xlabel("Nivel de Cuantificación")
        ax.set_ylabel("Frecuencia")
        ax.set_title("Histograma de Amplitudes (Cuant. Uniforme)")
        ax.set_xlim(0, 255)
        self._guardar(fig, "histograma_amplitudes_uniforme")

    def _p09_hist_amplitudes_nuni(self, r):
        idx = r["idx_nuni"].astype(int)
        bins = np.arange(0, 257) - 0.5
        fig, ax = self._fig(8, 4)
        ax.hist(idx, bins=bins, color=C_RX, edgecolor="black", linewidth=0.2)
        ax.set_xlabel("Nivel de Cuantificación")
        ax.set_ylabel("Frecuencia")
        ax.set_title(f"Histograma de Amplitudes (Cuant. No Uniforme, μ={r['mu_optimo']:.0f})")
        ax.set_xlim(0, 255)
        self._guardar(fig, "histograma_amplitudes_nouniforme")

    def _p09b_hist_amplitudes_unip(self, r):
        idx = r["idx_unip"].astype(int)
        bins = np.arange(0, 257) - 0.5
        fig, ax = self._fig(8, 4)
        ax.hist(idx, bins=bins, color=C_BPSK, edgecolor="black", linewidth=0.2)
        ax.set_xlabel("Nivel de Cuantificación")
        ax.set_ylabel("Frecuencia")
        mu_un = r.get("mu_optimo_unip", 0)
        ax.set_title(f"Histograma de Amplitudes (Cuant. No Uniforme Unipolar, μ={mu_un:.0f})")
        ax.set_xlim(0, 255)
        self._guardar(fig, "histograma_amplitudes_unipolar")

    def _p09c_hist_amplitudes_comparativa(self, r):
        fig, axes = plt.subplots(2, 3, figsize=(16, 10))
        
        idx_uni = r["idx_uni"].astype(int)
        idx_nuni = r["idx_nuni"].astype(int)
        idx_unip = r["idx_unip"].astype(int)
        
        idx_uni_scr = np.packbits(r["bits_uni_scr"].reshape(-1, 8), axis=1).flatten()
        idx_nuni_scr = np.packbits(r["bits_nuni_scr"].reshape(-1, 8), axis=1).flatten()
        idx_unip_scr = np.packbits(r["bits_unip_scr"].reshape(-1, 8), axis=1).flatten()
        
        bins = np.arange(0, 257) - 0.5
        mu_b = r["mu_optimo"]
        mu_u = r.get("mu_optimo_unip", 0)
        
        axes[0, 0].hist(idx_uni, bins=bins, color=C_TX, edgecolor="none", linewidth=0)
        axes[0, 0].set_title("PRE Scrambler: Uniforme")
        axes[0, 1].hist(idx_nuni, bins=bins, color=C_RX, edgecolor="none", linewidth=0)
        axes[0, 1].set_title(f"PRE Scrambler: Bipolar Ley μ ({mu_b:.0f})")
        axes[0, 2].hist(idx_unip, bins=bins, color=C_BPSK, edgecolor="none", linewidth=0)
        axes[0, 2].set_title(f"PRE Scrambler: Unipolar Ley μ ({mu_u:.0f})")
        
        axes[1, 0].hist(idx_uni_scr, bins=bins, color=C_TX, edgecolor="none", linewidth=0)
        axes[1, 0].set_title("POST Scrambler: Uniforme")
        axes[1, 1].hist(idx_nuni_scr, bins=bins, color=C_RX, edgecolor="none", linewidth=0)
        axes[1, 1].set_title(f"POST Scrambler: Bipolar Ley μ ({mu_b:.0f})")
        axes[1, 2].hist(idx_unip_scr, bins=bins, color=C_BPSK, edgecolor="none", linewidth=0)
        axes[1, 2].set_title(f"POST Scrambler: Unipolar Ley μ ({mu_u:.0f})")
        
        for ax in axes.flat:
            ax.set_xlim(0, 255)
            ax.set_ylabel("Frecuencia (Ocurrencias)")
            ax.set_xlabel("Niveles de Cuantización (Índices)")
            ax.grid(alpha=0.3)
            
        fig.suptitle("Frecuencia de Ocurrencia vs Niveles de Cuantización (L=256)", fontsize=12, fontweight="bold")
        plt.tight_layout()
        self._guardar(fig, "histograma_amplitudes_comparativa")

    # ── 10 - Comparativa de bits en barras ──
    def _p10_comparativa_bits_barras(self, r):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        def cnt(bits):
            return np.sum(bits == 0), np.sum(bits == 1)
            
        # PRE
        u_0, u_1 = cnt(r["bits_uni"])
        b_0, b_1 = cnt(r["bits_nuni"])
        un_0, un_1 = cnt(r["bits_unip"])
        
        # POST
        su_0, su_1 = cnt(r["bits_uni_scr"])
        sb_0, sb_1 = cnt(r["bits_nuni_scr"])
        sun_0, sun_1 = cnt(r["bits_unip_scr"])
        
        x = np.arange(2)
        width = 0.25
        
        # Plot 1: PRE
        ax1.bar(x - width, [u_0, u_1], width, label='Uniforme', color=C_TX)
        ax1.bar(x, [b_0, b_1], width, label='NU Bipolar', color=C_RX)
        ax1.bar(x + width, [un_0, un_1], width, label='NU Unipolar', color=C_BPSK)
        ax1.set_title("Dispersión de Bits ANTES del Scrambler", fontweight="bold")
        ax1.set_xticks(x)
        ax1.set_xticklabels(['Bits "0"', 'Bits "1"'])
        ax1.set_ylabel("Cantidad de Bits")
        ax1.legend()
        ax1.grid(axis='y', linestyle='--', alpha=0.5)
        
        # Plot 2: POST
        ax2.bar(x - width, [su_0, su_1], width, label='Uniforme', color=C_TX)
        ax2.bar(x, [sb_0, sb_1], width, label='NU Bipolar', color=C_RX)
        ax2.bar(x + width, [sun_0, sun_1], width, label='NU Unipolar', color=C_BPSK)
        ax2.set_title("Dispersión de Bits DESPUÉS del Scrambler", fontweight="bold")
        ax2.set_xticks(x)
        ax2.set_xticklabels(['Bits "0"', 'Bits "1"'])
        ax2.set_ylabel("Cantidad de Bits")
        ax2.legend()
        ax2.grid(axis='y', linestyle='--', alpha=0.5)
        
        plt.tight_layout()
        self._guardar(fig, "dispersión_bits_comparativa")

    # ── 14: Evolución de entropía (6 curvas, estilo informe ajustado) ───
    def _p14_evolucion_entropia(self, r):
        """
        6 curvas: Uniforme, NU Bipolar, NU Unipolar; antes y después del scrambler.
        """
        fig, ax = self._fig(10, 6)

        datos = [
            (r["bits_uni"],      C_TX,    "Uniforme Original",              r["H_uni"],      '-'),
            (r["bits_uni_scr"],  C_TX,    "Uniforme + Scrambler",           r["H_uni_scr"],  '--'),
            (r["bits_nuni"],     C_RX,    "NU Bipolar Original",            r["H_nuni"],     '-'),
            (r["bits_nuni_scr"], C_RX,    "NU Bipolar + Scrambler",         r["H_nuni_scr"], '--'),
            (r["bits_unip"],     C_BPSK,  "NU Unipolar Original",           r["H_unip"],     '-'),
            (r["bits_unip_scr"], C_BPSK,  "NU Unipolar + Scrambler",        r["H_unip_scr"], '--'),
        ]

        tol           = 1e-3
        x_estable     = 0
        bits_visibles = self.cfg["lab1"].get("entropia_bits_visibles", 3000)
        curvas        = []

        for bits, color, label, H_final, ls in datos:
            xs, Hs = self._entropia_acum(bits)
            curvas.append((xs, Hs, color, label, H_final, ls))
            fuera = np.where(np.abs(Hs - H_final) > tol)[0]
            if len(fuera):
                x_estable = max(x_estable, int(xs[fuera[-1]]))

        margen   = max(int(x_estable * 0.20), 200)
        x_limite = min(max(x_estable + margen, 500), bits_visibles)

        for xs, Hs, color, label, H_final, ls in curvas:
            ax.plot(xs, Hs, color=color, lw=1.8, ls=ls,
                    label=f"{label}  (H={H_final:.4f})")

        ax.axhline(1.0, color="red", ls="--", lw=1.5, label="Entropía Máxima (H=1)")
        ax.set_xlabel("Número de Bits Procesados")
        ax.set_ylabel("Entropía (H)")
        ax.set_xlim(0, x_limite)
        ax.set_ylim(0.80, 1.02)
        ax.set_title("Evolución de la Entropía — Zona de Convergencia (Dosímetro)")
        # Colocamos la leyenda afuera del gráfico, abajo y centrada
        ax.legend(fontsize=9, loc='upper center', bbox_to_anchor=(0.5, -0.12), ncol=3)
        fig.tight_layout()
        self._guardar(fig, "evolucion_entropia")

    # ── 15: Rendimientos decrecientes vs L ───
    def _p15_rendimientos_decrecientes_L(self, r):
        """
        Dos subplots lado a lado, escala log en MSE.
        3 esquemas con sus respectivos μ.
        """
        L_vals    = r["L_vals"]
        mse_uni   = r["mse_uni_L"]
        sqnr_uni  = r["sqnr_uni_L"]
        mse_nuni  = r["mse_nuni_L"]
        sqnr_nuni = r["sqnr_nuni_L"]
        mse_unip  = r["mse_unip_L"]
        sqnr_unip = r["sqnr_unip_L"]
        L_opt     = 256
        mu_b = r["mu_optimo"]
        mu_u = r.get("mu_optimo_unip", mu_b)
        bits_L    = [int(np.log2(L)) for L in L_vals]
        etiquetas = [f"{L}\n({b}b)" for L, b in zip(L_vals, bits_L)]

        fig, (ax_mse, ax_sqnr) = plt.subplots(1, 2, figsize=(14, 5))

        ax_mse.semilogy(L_vals, mse_uni, marker="o", color=C_TX, lw=1.6, ms=6, label="MSE Uniforme")
        ax_mse.semilogy(L_vals, mse_nuni, marker="s", color=C_RX, lw=1.6, ms=6, label=f"MSE NU Bipolar (μ={mu_b:.0f})")
        ax_mse.semilogy(L_vals, mse_unip, marker="^", color=C_BPSK, lw=1.6, ms=6, label=f"MSE NU Unipolar (μ={mu_u:.0f})")
        
        ax_mse.axvline(L_opt, color="black", ls="--", lw=1.2, label=f"L={L_opt} (8 bits)")
        ax_mse.set_xticks(L_vals)
        ax_mse.set_xticklabels(etiquetas, fontsize=8)
        ax_mse.set_xlabel("Niveles de cuantización L")
        ax_mse.set_ylabel("MSE (escala logarítmica)")
        ax_mse.set_title("ECM vs Niveles de Cuantización (Rendimientos decrecientes)")
        ax_mse.legend(fontsize=9)

        ax_sqnr.plot(L_vals, sqnr_uni, marker="o", color=C_TX, lw=1.6, ms=6, label="SQNR Uniforme")
        ax_sqnr.plot(L_vals, sqnr_nuni, marker="s", color=C_RX, lw=1.6, ms=6, label=f"SQNR NU Bipolar (μ={mu_b:.0f})")
        ax_sqnr.plot(L_vals, sqnr_unip, marker="^", color=C_BPSK, lw=1.6, ms=6, label=f"SQNR NU Unipolar (μ={mu_u:.0f})")
        
        ax_sqnr.axvline(L_opt, color="black", ls="--", lw=1.2, label=f"L={L_opt} (8 bits)")
        ax_sqnr.set_xticks(L_vals)
        ax_sqnr.set_xticklabels(etiquetas, fontsize=8)
        ax_sqnr.set_xlabel("Niveles de cuantización L")
        ax_sqnr.set_ylabel("SQNR [dB]")
        ax_sqnr.set_title("SQNR vs Niveles de Cuantización")
        ax_sqnr.legend(fontsize=9)

        fig.suptitle("Rendimientos Decrecientes — Análisis Comparativo (3 Esquemas)", fontsize=11, fontweight="bold")
        plt.tight_layout()
        self._guardar(fig, "rendimientos_decrecientes_L")





    # ==========================================================
    # LAB 2
    # ==========================================================

    def lab2(self, lab1_res, l2_bpsk, l2_bpsk_rot, l2_qpsk, l2_qpsk_rot, lab3_res):
        self._p16_1_constelaciones_summary(l2_bpsk, l2_bpsk_rot, l2_qpsk, l2_qpsk_rot)
        # Eliminado: presupuesto de enlace
        self._p32_ber_bpsk(lab3_res)
        self._p33_ber_qpsk(lab3_res)
        
        self._p16_flotantes_bpsk(l2_bpsk)
        self._p17_bloques_bpsk(l2_bpsk)
        self._p18_flotantes_qpsk(l2_qpsk_rot)
        self._p19_bloques_qpsk(l2_qpsk_rot)
        
        self._p20_filtro_ideal_sinc()
        self._p21_filtro_rc_infinito(l2_bpsk)
        self._p22_filtro_rrc_infinito(l2_bpsk)
        self._p23_filtro_rrc_vs_sinc(l2_bpsk)
        self._p24_filtro_rc_vs_rrc(l2_bpsk)
        self._p25_filtro_rrc_barrido()
        self._p26_verificacion_nyquist(l2_bpsk)
        
        self._p27_concepto_span()
        self._p29_barrido_isi_sps_span()
        self._p29_4_isi_temporal_sum()
        self._p29_4b_isi_temporal_sum_rrc()
        self._p29_2_eye_diagram_isi_modulador(l2_bpsk)
        self._p29_3_eye_diagram_isi_demodulador(l2_bpsk)
        self._p29_5_upsampling_bpsk_qpsk(l2_bpsk, l2_qpsk_rot)
        self._p30_convolucion_rrc_bpsk_qpsk(l2_bpsk, l2_qpsk_rot)
        self._p35_iq_t(l2_bpsk, "bpsk", "BPSK (Eje Real)")
        self._p35_iq_t(l2_qpsk_rot, "qpsk", "QPSK (Rotada)")
        self._p36_banda_paso(l2_bpsk, "bpsk", "BPSK (Eje Real)")
        self._p36_banda_paso(l2_qpsk_rot, "qpsk", "QPSK (Rotada)")

        # ── Lab 3: Pipeline del Receptor ──────────────────────────
        ebnodb_vis  = self.cfg["lab3"]["ebnodb_constelacion"]
        ebnodb_comp = lab3_res["ebnodb_comparacion"]

        ebnodb_vis_qpsk  = ebnodb_vis - 10 * np.log10(2)
        ebnodb_comp_qpsk = [eb - 10 * np.log10(2) for eb in ebnodb_comp]

        # self._p_canal_awgn_psd(l2_bpsk,     lab3_res["senal_ruidosa_bpsk"],
        #                        "bpsk", "BPSK (Eje Real)", ebnodb_vis)
        # self._p_canal_awgn_psd(l2_qpsk_rot, lab3_res["senal_ruidosa_qpsk_rot"],
        #                        "qpsk", "QPSK (Rotada 45°)", ebnodb_vis_qpsk)

        # ── Comparativa AWGN PSD multi-Eb/N₀ ───────────
        # self._p_canal_awgn_psd_comparativa(
        #     l2_bpsk, l2_qpsk_rot,
        #     lab3_res["vis_bpsk_comp"],
        #     lab3_res["vis_qpsk_rot_comp"],
        #     ebnodb_comp, ebnodb_comp_qpsk)

        self._p_canal_awgn_psd_subplots(
            l2_bpsk, lab3_res["vis_bpsk_comp"],
            ebnodb_comp, "bpsk", "BPSK (Eje Real)")
        self._p_canal_awgn_psd_subplots(
            l2_qpsk_rot, lab3_res["vis_qpsk_rot_comp"],
            ebnodb_comp_qpsk, "qpsk", "QPSK (Rotada 45°)")

        # ── Nuevas Gráficas Temporales (Receptor) ───────────
        self._p34b_tx_vs_rx_ruidosa_bpsk_qpsk(l2_bpsk, l2_qpsk_rot, lab3_res)
        self._p34c_downsampling_rx_stem(l2_bpsk, l2_qpsk_rot, lab3_res)

        self._p_filtro_acoplado_visual(l2_bpsk,
                                       lab3_res["senal_ruidosa_bpsk"],
                                       lab3_res["senal_filtrada_bpsk"],
                                       "bpsk", "BPSK (Eje Real)")
        self._p_filtro_acoplado_visual(l2_qpsk_rot,
                                       lab3_res["senal_ruidosa_qpsk_rot"],
                                       lab3_res["senal_filtrada_qpsk_rot"],
                                       "qpsk", "QPSK (Rotada 45°)")

        self._p_ojo(lab3_res["vis_bpsk_comp"][1]["senal_filtrada"],
                    l2_bpsk["sps"], "bpsk", "BPSK (Eb/No = 9.6 dB)")
        self._p_ojo(lab3_res["vis_qpsk_rot_comp"][2]["senal_filtrada"],
                    l2_qpsk_rot["sps"], "qpsk", "QPSK (Eb/No = 9.6 dB)")
        self._p_variacion_no_ojo(lab3_res["vis_bpsk_comp"],
                                 ebnodb_comp, l2_bpsk["sps"], "bpsk", "BPSK (Eje Real)")
        self._p_variacion_no_ojo(lab3_res["vis_qpsk_rot_comp"],
                                 ebnodb_comp_qpsk, l2_qpsk_rot["sps"], "qpsk", "QPSK (Rotada 45°)")

        # self._p_constelacion_rx_noisy(l2_bpsk,
        #                               lab3_res["rx_bpsk_4db"],
        #                               "bpsk", "BPSK (Eje Real)", ebnodb_vis)
        # self._p_constelacion_rx_noisy(l2_qpsk_rot,
        #                               lab3_res["rx_qpsk_rot_4db"],
        #                               "qpsk", "QPSK (Rotada 45°)", ebnodb_vis_qpsk)
        self._p_variacion_no_constelacion(l2_bpsk, lab3_res["vis_bpsk_comp"],
                                          ebnodb_comp, "bpsk", "BPSK (Eje Real)")
        self._p_variacion_no_constelacion(l2_qpsk_rot, lab3_res["vis_qpsk_rot_comp"],
                                          ebnodb_comp_qpsk, "qpsk", "QPSK (Rotada 45°)")

        self._p56_descrambling_visual(lab1_res, lab3_res)
        
        # BPSK Recuperada a 9.6 dB
        self._p57_senal_recuperada_final(lab1_res, lab3_res["vis_bpsk_comp"][1]["bits_rx_descram"], 
                                         9.6, "bpsk_9_6dB", "BPSK")
                                               
        # QPSK Recuperada a 9.6 dB
        self._p57_senal_recuperada_final(lab1_res, lab3_res["vis_qpsk_rot_comp"][2]["bits_rx_descram"], 
                                         9.6, "qpsk_9_6dB", "QPSK")

        # Comparativa Conjunta
        # self._p58_senal_recuperada_comparativa_conjunta(
        #     lab1_res, 
        #     lab3_res["vis_bpsk_comp"], lab3_res["vis_qpsk_rot_comp"], 
        #     ebnodb_comp, ebnodb_comp_qpsk
        # )
        
        # Análisis final teórico-operativo
        self._p60_resumen_operativo_shannon()

    def _p16_1_constelaciones_summary(self, l2_bpsk, l2_bpsk_rot, l2_qpsk, l2_qpsk_rot):
        fig, axes = plt.subplots(2, 2, figsize=(10, 10))
        fig.subplots_adjust(hspace=0.3, wspace=0.3)
        
        def plot_c(ax, l2, color, title):
            const = l2["const"]
            idx2bits = l2["idx2bits"]
            ax.scatter(const.real, const.imag, s=200, color=color, zorder=3)
            for i, c in enumerate(const):
                # Usar valor real como clave temporal si idx2bits solo tiene int
                bits = idx2bits.get(i, "?")
                ax.annotate(bits, (c.real, c.imag), xytext=(5, 5), textcoords="offset points", fontsize=11, fontweight="bold")
            max_val = np.max(np.abs(const)) + 0.5
            ax.set_xlim(-max_val, max_val)
            ax.set_ylim(-max_val, max_val)
            ax.axhline(0, color="gray", lw=1, ls="--")
            ax.axvline(0, color="gray", lw=1, ls="--")
            ax.set_aspect("equal")
            ax.set_title(title, fontweight="bold")
            ax.grid(True, alpha=0.3)

        plot_c(axes[0,0], l2_bpsk, C_BPSK, "BPSK (Sobre Eje Real)")
        plot_c(axes[0,1], l2_bpsk_rot, C_TX, "BPSK (Rotada 45°)")
        plot_c(axes[1,0], l2_qpsk, C_QPSK, "QPSK (Sobre Ejes)")
        plot_c(axes[1,1], l2_qpsk_rot, C_RX, "QPSK (Rotada 45°)")
        
        fig.suptitle("Opciones de Mapeo a Constelaciones PSK Analizadas", fontsize=14, fontweight="bold")
        self._guardar(fig, "constelaciones_tipos_analizados")

    def _p16_flotantes_bpsk(self, l2_bpsk):
        fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
        fig.subplots_adjust(hspace=0.4)
        sims = l2_bpsk["simbolos_tx"][:20]
        const = l2_bpsk["const"]
        idx2bits = l2_bpsk["idx2bits"]
        t = np.arange(len(sims))
        
        def plot_flotantes(ax, sig_comp, color, lbl):
            markerline, stemlines, baseline = ax.stem(t, sig_comp, basefmt=" ", linefmt=color)
            plt.setp(markerline, color=color, markersize=6)
            plt.setp(stemlines, linewidth=2)
            for i, sym in enumerate(sims):
                c_idx = np.argmin(np.abs(const - sym))
                bits_str = idx2bits.get(c_idx, "?")
                y_offset = 0.2 if sig_comp[i] >= 0 else -0.2
                if np.abs(sig_comp[i]) < 1e-3: y_offset = 0.2
                ax.text(t[i], sig_comp[i] + y_offset, bits_str, ha='center', va='center', 
                        fontsize=9, fontweight='bold', bbox=dict(facecolor='white', edgecolor='none', alpha=0.7, pad=0.3))
            ax.set_title(lbl, fontweight="bold", fontsize=10)
            ax.grid(True, alpha=0.3)
            ax.set_ylabel("Amplitud")
            ax.set_ylim(-1.5, 1.5)
            
        plot_flotantes(axes[0], sims.real, C_TX, "BPSK (Diagrama Sobre Eje) - Canal I (Fase)")
        plot_flotantes(axes[1], sims.imag, C_RX, "BPSK (Diagrama Sobre Eje) - Canal Q (Cuadratura)")
        axes[1].set_xlabel("Tiempo [símbolos]")
        fig.suptitle("Discretización Pura a la Salida del Modulador M-PSK (Puntos Flotantes)", fontsize=14, fontweight="bold")
        self._guardar(fig, "salida_modulador_flotantes_bpsk")

    def _p18_flotantes_qpsk(self, l2_qpsk_rot):
        fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
        fig.subplots_adjust(hspace=0.4)
        sims = l2_qpsk_rot["simbolos_tx"][:20]
        const = l2_qpsk_rot["const"]
        idx2bits = l2_qpsk_rot["idx2bits"]
        t = np.arange(len(sims))
        
        def plot_flotantes(ax, sig_comp, color, lbl):
            markerline, stemlines, baseline = ax.stem(t, sig_comp, basefmt=" ", linefmt=color)
            plt.setp(markerline, color=color, markersize=6)
            plt.setp(stemlines, linewidth=2)
            for i, sym in enumerate(sims):
                c_idx = np.argmin(np.abs(const - sym))
                bits_str = idx2bits.get(c_idx, "?")
                y_offset = 0.2 if sig_comp[i] >= 0 else -0.2
                ax.text(t[i], sig_comp[i] + y_offset, bits_str, ha='center', va='center', 
                        fontsize=9, fontweight='bold', bbox=dict(facecolor='white', edgecolor='none', alpha=0.7, pad=0.3))
            ax.set_title(lbl, fontweight="bold", fontsize=10)
            ax.grid(True, alpha=0.3)
            ax.set_ylabel("Amplitud")
            ax.set_ylim(-1.5, 1.5)
            
        plot_flotantes(axes[0], sims.real, C_TX, "QPSK (Rotada 45°) - Canal I (Fase)")
        plot_flotantes(axes[1], sims.imag, C_RX, "QPSK (Rotada 45°) - Canal Q (Cuadratura)")
        axes[1].set_xlabel("Tiempo [símbolos]")
        fig.suptitle("Discretización Pura a la Salida del Modulador M-PSK (Puntos Flotantes)", fontsize=14, fontweight="bold")
        self._guardar(fig, "salida_modulador_flotantes_qpsk")

    def _p17_bloques_bpsk(self, l2_bpsk):
        fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
        fig.subplots_adjust(hspace=0.4)
        sims = l2_bpsk["simbolos_tx"][:20]
        const = l2_bpsk["const"]
        idx2bits = l2_bpsk["idx2bits"]
        t = np.arange(len(sims))
        
        def plot_bloques(ax, sig_comp, color, lbl):
            markerline, stemlines, baseline = ax.stem(t, sig_comp, basefmt=" ", linefmt=color)
            plt.setp(markerline, color=color, markersize=6)
            plt.setp(stemlines, linewidth=2)
            
            t_step = np.arange(len(sims) + 1) - 0.5
            sig_step = np.append(sig_comp, sig_comp[-1])
            ax.step(t_step, sig_step, where='post', color='black', lw=3, zorder=2)
            
            for i, sym in enumerate(sims):
                c_idx = np.argmin(np.abs(const - sym))
                bits_str = idx2bits.get(c_idx, "?")
                y_offset = 0.15 if sig_comp[i] >= 0 else -0.15
                if np.abs(sig_comp[i]) < 1e-3: y_offset = 0.15
                ax.text(t[i], sig_comp[i] + y_offset, bits_str, ha='center', va='center', 
                        fontsize=9, fontweight='bold', bbox=dict(facecolor='white', edgecolor='none', alpha=0.7, pad=0.3), zorder=4)
            ax.set_title(lbl, fontweight="bold", fontsize=10)
            ax.grid(True, alpha=0.3, ls='--')
            ax.set_ylabel("Amplitud")
            ax.set_ylim(-1.5, 1.5)
            ax.set_xlim(-0.5, len(sims)-0.5)
            
        plot_bloques(axes[0], sims.real, C_TX, "BPSK (Diagrama Sobre Eje) - Canal I (Fase)")
        plot_bloques(axes[1], sims.imag, C_RX, "BPSK (Diagrama Sobre Eje) - Canal Q (Cuadratura)")
        axes[1].set_xlabel("Tiempo [símbolos]")
        fig.suptitle("Representación Física NRZ de la Banda Base Estricta (Formato Cuadrado)", fontsize=14, fontweight="bold")
        self._guardar(fig, "salida_modulador_bloques_bpsk")

    def _p19_bloques_qpsk(self, l2_qpsk_rot):
        fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
        fig.subplots_adjust(hspace=0.4)
        sims = l2_qpsk_rot["simbolos_tx"][:20]
        const = l2_qpsk_rot["const"]
        idx2bits = l2_qpsk_rot["idx2bits"]
        t = np.arange(len(sims))
        
        def plot_bloques(ax, sig_comp, color, lbl):
            markerline, stemlines, baseline = ax.stem(t, sig_comp, basefmt=" ", linefmt=color)
            plt.setp(markerline, color=color, markersize=6)
            plt.setp(stemlines, linewidth=2)
            
            t_step = np.arange(len(sims) + 1) - 0.5
            sig_step = np.append(sig_comp, sig_comp[-1])
            ax.step(t_step, sig_step, where='post', color='black', lw=3, zorder=2)
            
            for i, sym in enumerate(sims):
                c_idx = np.argmin(np.abs(const - sym))
                bits_str = idx2bits.get(c_idx, "?")
                y_offset = 0.15 if sig_comp[i] >= 0 else -0.15
                if np.abs(sig_comp[i]) < 1e-3: y_offset = 0.15
                ax.text(t[i], sig_comp[i] + y_offset, bits_str, ha='center', va='center', 
                        fontsize=9, fontweight='bold', bbox=dict(facecolor='white', edgecolor='none', alpha=0.7, pad=0.3), zorder=4)
            ax.set_title(lbl, fontweight="bold", fontsize=10)
            ax.grid(True, alpha=0.3, ls='--')
            ax.set_ylabel("Amplitud")
            ax.set_ylim(-1.5, 1.5)
            ax.set_xlim(-0.5, len(sims)-0.5)
            
        plot_bloques(axes[0], sims.real, C_TX, "QPSK (Rotada 45°) - Canal I (Fase)")
        plot_bloques(axes[1], sims.imag, C_RX, "QPSK (Rotada 45°) - Canal Q (Cuadratura)")
        axes[1].set_xlabel("Tiempo [símbolos]")
        fig.suptitle("Representación Física NRZ de la Banda Base Estricta (Formato Cuadrado)", fontsize=14, fontweight="bold")
        self._guardar(fig, "salida_modulador_bloques_qpsk")

    def _p20_filtro_ideal_sinc(self):
        fig, (ax_t, ax_f) = plt.subplots(1, 2, figsize=(12, 5))
        t = np.linspace(-5, 5, 2000)
        h_sinc = np.sinc(t)
        
        ax_t.plot(t, h_sinc, color=C_TX, lw=2)
        ax_t.set_title("Dominio Temporal - Filtro Sinc\n(Respuesta Ilimitada No Causal)")
        ax_t.set_xlabel("Tiempo [Ts]")
        ax_t.set_ylabel("Amplitud")
        ax_t.grid(True, alpha=0.3)
        
        f = np.linspace(-2, 2, 2000)
        H_rect = np.where(np.abs(f) <= 0.5, 1.0, 0.0)
        ax_f.plot(f, H_rect, color=C_RX, lw=2)
        ax_f.set_title("Dominio Espectral - Filtro Rectangular\n(Corte Perfecto Wall-brick)")
        ax_f.set_xlabel("Frecuencia [1/Ts]")
        ax_f.set_ylabel("Magnitud")
        ax_f.grid(True, alpha=0.3)
        
        fig.suptitle("Filtro Ideal (Sinc): Límite Teórico de Nyquist sin ISI", fontsize=14, fontweight="bold")
        self._guardar(fig, "filtro_ideal_sinc")

    def _p21_filtro_rc_infinito(self, l2_ref):
        fig, (ax_t, ax_f) = plt.subplots(1, 2, figsize=(12, 5))
        alpha = l2_ref["alpha"]
        t = np.linspace(-5, 5, 2000)
        h_rc = np.zeros_like(t)
        for i, ti in enumerate(t):
            if np.abs(ti) == 1/(2*alpha) if alpha != 0 else False:
                h_rc[i] = (np.pi/4) * np.sinc(1/(2*alpha))
            else:
                num = np.cos(np.pi * alpha * ti)
                den = 1 - (2 * alpha * ti)**2
                h_rc[i] = np.sinc(ti) * (num / den)
                
        ax_t.plot(t, h_rc, color=C_TX, lw=2, label=f"α={alpha}")
        ax_t.set_title("Dominio Temporal - Raised Cosine")
        ax_t.set_xlabel("Tiempo [Ts]")
        ax_t.set_ylabel("Amplitud")
        ax_t.grid(True, alpha=0.3)
        
        f = np.linspace(-2, 2, 2000)
        H_rc = np.zeros_like(f)
        for i, fi in enumerate(f):
            af = np.abs(fi)
            if af <= (1-alpha)/2:
                H_rc[i] = 1.0
            elif af <= (1+alpha)/2:
                H_rc[i] = 0.5 * (1 + np.cos(np.pi/alpha * (af - (1-alpha)/2)))
        ax_f.plot(f, H_rc, color=C_RX, lw=2, label=f"α={alpha}")
        ax_f.set_title("Dominio Espectral - Exceso de Ancho de Banda")
        ax_f.set_xlabel("Frecuencia [1/Ts]")
        ax_f.set_ylabel("Magnitud")
        ax_f.grid(True, alpha=0.3)
        
        fig.suptitle("Filtro Coseno Realzado (RC): Acotado Frecuencialmente pero Infinito Temporalmente", fontsize=14, fontweight="bold")
        self._guardar(fig, "filtro_rc_infinito")

    def _p22_filtro_rrc_infinito(self, l2_ref):
        fig, (ax_t, ax_f) = plt.subplots(1, 2, figsize=(12, 5))
        alpha = l2_ref["alpha"]
        t = np.linspace(-5, 5, 2000)
        
        h_rrc = np.zeros_like(t)
        for i, ti in enumerate(t):
            if ti == 0:
                h_rrc[i] = 1.0 - alpha + (4*alpha/np.pi)
            elif np.abs(ti) == 1/(4*alpha) if alpha != 0 else False:
                h_rrc[i] = (alpha/np.sqrt(2)) * ((1+2/np.pi)*np.sin(np.pi/(4*alpha)) + (1-2/np.pi)*np.cos(np.pi/(4*alpha)))
            else:
                num = np.sin(np.pi * ti * (1 - alpha)) + 4 * alpha * ti * np.cos(np.pi * ti * (1 + alpha))
                den = np.pi * ti * (1 - (4 * alpha * ti)**2)
                h_rrc[i] = num / den
                
        ax_t.plot(t, h_rrc, color=C_TX, lw=2, label=f"r={alpha}")
        ax_t.set_title("Dominio Temporal - Root Raised Cosine")
        ax_t.set_xlabel("Tiempo [Ts]")
        ax_t.set_ylabel("Amplitud")
        ax_t.grid(True, alpha=0.3)
        
        f = np.linspace(-2, 2, 2000)
        H_rrc = np.zeros_like(f)
        for i, fi in enumerate(f):
            af = np.abs(fi)
            if af <= (1-alpha)/2:
                H_rrc[i] = 1.0
            elif af <= (1+alpha)/2:
                H_rrc[i] = np.sqrt(0.5 * (1 + np.cos(np.pi/alpha * (af - (1-alpha)/2))))
        ax_f.plot(f, H_rrc, color=C_RX, lw=2, label=f"r={alpha}")
        ax_f.set_title("Dominio Espectral - Respuesta Raíz")
        ax_f.set_xlabel("Frecuencia [1/Ts]")
        ax_f.set_ylabel("Magnitud")
        ax_f.grid(True, alpha=0.3)
        
        fig.suptitle("Filtro Raíz de Coseno Realzado (RRC): Mitad del Filtro Acoplado RX-TX (Aún Infinito)", fontsize=14, fontweight="bold")
        self._guardar(fig, "filtro_rrc_infinito")

    def _p23_filtro_rrc_vs_sinc(self, l2_ref):
        fig, (ax_t, ax_f) = plt.subplots(1, 2, figsize=(12, 5))
        alpha = l2_ref["alpha"]
        t = np.linspace(-5, 5, 2000)
        h_sinc = np.sinc(t)
        h_rrc = np.zeros_like(t)
        for i, ti in enumerate(t):
            if ti == 0:
                h_rrc[i] = 1.0 - alpha + (4*alpha/np.pi)
            elif np.abs(ti) == 1/(4*alpha) if alpha != 0 else False:
                h_rrc[i] = (alpha/np.sqrt(2)) * ((1+2/np.pi)*np.sin(np.pi/(4*alpha)) + (1-2/np.pi)*np.cos(np.pi/(4*alpha)))
            else:
                num = np.sin(np.pi * ti * (1 - alpha)) + 4 * alpha * ti * np.cos(np.pi * ti * (1 + alpha))
                den = np.pi * ti * (1 - (4 * alpha * ti)**2)
                h_rrc[i] = num / den
        
        ax_t.plot(t, h_sinc, color="black", lw=2, ls="--", label="Sinc (Ideal)")
        ax_t.plot(t, h_rrc, color=C_TX, lw=2, alpha=0.8, label=f"RRC (r={alpha})")
        ax_t.set_title("Superposición Temporal")
        ax_t.set_xlabel("Tiempo [Ts]")
        ax_t.set_ylabel("Amplitud")
        ax_t.legend()
        ax_t.grid(True, alpha=0.3)
        
        f = np.linspace(-2, 2, 2000)
        H_rect = np.where(np.abs(f) <= 0.5, 1.0, 0.0)
        H_rrc = np.zeros_like(f)
        for i, fi in enumerate(f):
            af = np.abs(fi)
            if af <= (1-alpha)/2:
                H_rrc[i] = 1.0
            elif af <= (1+alpha)/2:
                H_rrc[i] = np.sqrt(0.5 * (1 + np.cos(np.pi/alpha * (af - (1-alpha)/2))))
        ax_f.plot(f, H_rect, color="black", lw=2, ls="--", label="Rectangular (Ideal)")
        ax_f.plot(f, H_rrc, color=C_TX, lw=2, alpha=0.8, label=f"RRC (r={alpha})")
        ax_f.set_title("Superposición Espectral")
        ax_f.set_xlabel("Frecuencia [1/Ts]")
        ax_f.set_ylabel("Magnitud")
        ax_f.legend()
        ax_f.grid(True, alpha=0.3)
        
        fig.suptitle("Comparativa: Conformador Físico RRC vs Límite Teórico Sinc", fontsize=14, fontweight="bold")
        self._guardar(fig, "filtro_rrc_vs_sinc")

    def _p24_filtro_rc_vs_rrc(self, l2_ref):
        fig, (ax_t, ax_f) = plt.subplots(1, 2, figsize=(12, 5))
        alpha = l2_ref["alpha"]
        t = np.linspace(-5, 5, 2000)
        
        h_rc = np.zeros_like(t)
        for i, ti in enumerate(t):
            if np.abs(ti) == 1/(2*alpha) if alpha != 0 else False:
                h_rc[i] = (np.pi/4) * np.sinc(1/(2*alpha))
            else:
                num = np.cos(np.pi * alpha * ti)
                den = 1 - (2 * alpha * ti)**2
                h_rc[i] = np.sinc(ti) * (num / den)
                
        h_rrc = np.zeros_like(t)
        for i, ti in enumerate(t):
            if ti == 0:
                h_rrc[i] = 1.0 - alpha + (4*alpha/np.pi)
            elif np.abs(ti) == 1/(4*alpha) if alpha != 0 else False:
                h_rrc[i] = (alpha/np.sqrt(2)) * ((1+2/np.pi)*np.sin(np.pi/(4*alpha)) + (1-2/np.pi)*np.cos(np.pi/(4*alpha)))
            else:
                num = np.sin(np.pi * ti * (1 - alpha)) + 4 * alpha * ti * np.cos(np.pi * ti * (1 + alpha))
                den = np.pi * ti * (1 - (4 * alpha * ti)**2)
                h_rrc[i] = num / den
        
        ax_t.plot(t, h_rc, color=C_TX, lw=2, label=f"RC (r={alpha})")
        ax_t.plot(t, h_rrc, color=C_RX, lw=2, ls="--", label=f"RRC (r={alpha})")
        ax_t.set_title("Superposición Temporal")
        ax_t.set_xlabel("Tiempo [Ts]")
        ax_t.set_ylabel("Amplitud")
        ax_t.legend()
        ax_t.grid(True, alpha=0.3)
        
        f = np.linspace(-2, 2, 2000)
        H_rc = np.zeros_like(f)
        for i, fi in enumerate(f):
            af = np.abs(fi)
            if af <= (1-alpha)/2:
                H_rc[i] = 1.0
            elif af <= (1+alpha)/2:
                H_rc[i] = 0.5 * (1 + np.cos(np.pi/alpha * (af - (1-alpha)/2)))
                
        H_rrc = np.zeros_like(f)
        for i, fi in enumerate(f):
            af = np.abs(fi)
            if af <= (1-alpha)/2:
                H_rrc[i] = 1.0
            elif af <= (1+alpha)/2:
                H_rrc[i] = np.sqrt(0.5 * (1 + np.cos(np.pi/alpha * (af - (1-alpha)/2))))
                
        ax_f.plot(f, H_rc, color=C_TX, lw=2, label=f"RC (r={alpha})")
        ax_f.plot(f, H_rrc, color=C_RX, lw=2, ls="--", label=f"RRC (r={alpha})")
        ax_f.set_title("Superposición Espectral")
        ax_f.set_xlabel("Frecuencia [1/Ts]")
        ax_f.set_ylabel("Magnitud")
        ax_f.legend()
        ax_f.grid(True, alpha=0.3)
        
        fig.suptitle("Comparativa: Canal Completo (RC) vs Mitad del Filtro Acoplado (RRC)", fontsize=14, fontweight="bold")
        self._guardar(fig, "filtro_rc_vs_rrc")

    def _p25_filtro_rrc_barrido(self):
        from lab2_modulacion import crear_filtro_rrc
        fig, (ax_t, ax_f) = plt.subplots(1, 2, figsize=(13, 5))
        alphas = self.cfg["lab2"].get("alphas_comparacion_rrc", [0.1, 0.5, 1.0])
        alpha_norm = self.cfg["lab2"]["alpha"]
        sps  = self.cfg["lab2"].get("sps_visualizacion_curva", 32)
        span = self.cfg["lab2"]["filter_len_simbolos"]
        cmap = plt.cm.tab10(np.linspace(0, 0.75, len(alphas)))

        for i, a in enumerate(alphas):
            h = crear_filtro_rrc(sps, span, a)
            t = (np.arange(len(h)) - len(h)//2) / sps
            lw = 2.5 if a == alpha_norm else 1.5
            ls = "-" if a == alpha_norm else "--"
            lbl = f"r={a}" + (" (Normativa)" if a == alpha_norm else "")
            ax_t.plot(t, h, color=cmap[i], lw=lw, ls=ls, label=lbl)
            
            H = np.abs(np.fft.fftshift(np.fft.fft(h, 4096)))
            H = H / np.max(H)
            f = np.fft.fftshift(np.fft.fftfreq(4096)) * sps
            ax_f.plot(f, 20*np.log10(H + 1e-10), color=cmap[i], lw=lw, ls=ls, label=lbl)

        ax_t.set_title("Decaimiento Temporal y Colas Oscilantes")
        ax_t.set_xlim(-span/2, span/2)
        ax_t.set_xlabel("Tiempo [Ts]")
        ax_t.grid(True, alpha=0.3)
        ax_t.legend()
        
        ax_f.set_title("Espectro de Potencia y Ancho de Banda Excedente")
        ax_f.set_xlim(-1, 1)
        ax_f.set_ylim(-60, 5)
        ax_f.set_xlabel("Frecuencia [1/Ts]")
        ax_f.grid(True, alpha=0.3)
        ax_f.legend()
        
        fig.suptitle("Impacto del Factor Roll-off (r) en el Filtro Root-Raised Cosine Fir", fontsize=14, fontweight="bold")
        self._guardar(fig, "filtro_rrc_barrido")

    def _p26_verificacion_nyquist(self, l2_ref):
        fig, ax = plt.subplots(figsize=(10, 5))
        alpha = l2_ref["alpha"]
        t = np.linspace(-8, 9, 3000)
        
        def h_rc_func(t_array, offset):
            t_shifted = t_array - offset
            h_out = np.zeros_like(t_shifted)
            for i, ti in enumerate(t_shifted):
                if np.abs(ti) == 1/(2*alpha) if alpha != 0 else False:
                    h_out[i] = (np.pi/4) * np.sinc(1/(2*alpha))
                else:
                    num = np.cos(np.pi * alpha * ti)
                    den = 1 - (2 * alpha * ti)**2
                    h_out[i] = np.sinc(ti) * (num / den)
            return h_out

        pulse_k0 = h_rc_func(t, 0)
        pulse_k1 = h_rc_func(t, 1)

        ax.plot(t, pulse_k0, color="#006BB2", lw=2.5, label="Pulso k=0")
        ax.plot(t, pulse_k1, color="#FF7F0e", lw=2.5, label="Pulso k=1")
        
        for k in range(-8, 10):
            if k == 0:
                ax.axvline(k, color="black", ls="--", lw=1.5, zorder=1)
            else:
                ax.axvline(k, color="gray", ls="--", lw=1.0, alpha=0.7, zorder=1)
                
        import matplotlib.lines as mlines
        sampling_line = mlines.Line2D([], [], color='black', marker=None, ls='--', lw=1.5, label="Instantes de muestreo k·Ts")
        
        handles, labels = ax.get_legend_handles_labels()
        handles.append(sampling_line)
        
        ax.axhline(0, color="gray", lw=1.0, ls=":", zorder=0)
        ax.set_xlim(-8, 9)
        ax.set_ylim(-0.15, 1.05)
        ax.set_xlabel("t / Ts", fontsize=11)
        ax.set_ylabel("Amplitud", fontsize=11)
        ax.set_title("Verificación del Criterio de Nyquist", fontsize=13, fontweight="bold")
        ax.grid(True, alpha=0.5)
        ax.legend(handles=handles, loc="upper right")
        
        self._guardar(fig, "verificacion_nyquist")

    def _p27_concepto_span(self):
        from lab2_modulacion import crear_filtro_rrc
        fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
        fig.subplots_adjust(hspace=0.3)
        span_cfg = self.cfg["lab2"]["filter_len_simbolos"]
        # Siempre mostrar el span elegido como último; los anteriores son menores
        sp_a = 4
        sp_b = 8
        spans = [sp_a, sp_b, 32]
        sps = 32
        alpha = self.cfg["lab2"]["alpha"]
        colors = [C_RX, C_BPSK, C_TX]
        
        for i, sp in enumerate(spans):
            ax = axes[i]
            h = crear_filtro_rrc(sps, sp, alpha)
            h = h / np.max(np.abs(h))
            t = (np.arange(len(h)) - len(h)//2) / sps
            
            t_padded = np.concatenate([[-5, t[0]], t, [t[-1], 5]])
            h_padded = np.concatenate([[0, 0], h, [0, 0]])
            
            ax.plot(t_padded, h_padded, color=colors[i], lw=2.5, label=f"Span = {sp} Ts")
            ax.fill_between(t, h, 0, color=colors[i], alpha=0.3)
            
            is_chosen = (sp == 8)
            lbl_extra = "  ← ELEGIDO" if is_chosen else ""
            ax.axvline(sp/2, color="red", ls="--", lw=1.5, alpha=0.8, label="Corte Abrupto")
            ax.axvline(-sp/2, color="red", ls="--", lw=1.5, alpha=0.8)
            ax.legend(loc="upper right", fontsize=9)
            # Sobreescribir la etiqueta con indicador del span elegido
            handles, labels = ax.get_legend_handles_labels()
            labels[0] = labels[0].replace(" Ts", f" Ts{lbl_extra}")
            ax.legend(handles, labels, loc="upper right", fontsize=9)

            x_lim = max(5.0, sp / 2 + 1.0)
            ax.set_ylim(-0.35, 1.1)
            ax.set_xlim(-x_lim, x_lim)
            ax.grid(True, alpha=0.3)
            ax.set_ylabel("Amplitud")

        axes[-1].set_xlabel("Tiempo [Ts]")
        fig.suptitle(
            f"Concepto de Span: Truncamiento Temporal del Filtro RRC (Implementación FIR Real)\n"
            f"Span elegido = {span_cfg} síms (α={alpha})",
            fontsize=13, fontweight="bold")
        self._guardar(fig, "concepto_span_truncamiento")

    def _p28_upsampling_isi(self):
        from lab2_modulacion import crear_filtro_rrc, sobremuestrear
        fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 12), sharex=True)
        fig.subplots_adjust(hspace=0.4)
        
        syms = np.array([1, -1, 1, 1, -1])
        sps = 16
        span = 4
        h = crear_filtro_rrc(sps, span, 0.5)
        
        upsamp = sobremuestrear(syms, sps)
        t_up = np.arange(len(upsamp)) / sps
        
        ax1.stem(t_up, upsamp, basefmt=" ", linefmt="k", markerfmt="ko")
        ax1.set_title("Paso 1: Upsampling (Inserción Lógica de L-1 Ceros de Guarda por Símbolo)", fontweight="bold")
        ax1.grid(True, alpha=0.3)
        
        out = np.zeros(len(upsamp) + len(h) - 1)
        t_out = (np.arange(len(out)) - len(h)//2) / sps
        
        colors = plt.cm.tab10(np.linspace(0, 1, len(syms)))
        for i, sym in enumerate(syms):
            pulse = sym * h
            t_pulse = (np.arange(len(h)) - len(h)//2) / sps + i
            ax2.plot(t_pulse, pulse, color=colors[i], lw=2, label=f"Dato {i+1}")
            out[i*sps : i*sps + len(h)] += pulse
            
        ax2.set_title("Paso 2: Excitación del Filtro Conformador RRC (Respuestas Impulsivas Desfasadas)", fontweight="bold")
        ax2.legend(loc="upper right", fontsize=8)
        ax2.grid(True, alpha=0.3)
        
        ax3.plot(t_out, out, color="indigo", lw=2)
        ax3.stem(np.arange(len(syms)), syms, basefmt=" ", linefmt="gray", markerfmt="ro")
        ax3.set_title("Paso 3: Señal Conformada Final (Notar que RRC antes de combinarse con su par Rx CAUSA Intersimbolismo ISI)", fontweight="bold")
        ax3.grid(True, alpha=0.3)
        ax3.set_xlabel("Tiempo [Ts]")
        
        fig.suptitle("Explotando Concepto Matemático de Conformación mediante FIR en Base-Band", fontsize=14, fontweight="bold")
        self._guardar(fig, "tratamiento_upsampling_isi")

    def _p29_barrido_isi_sps_span(self):
        from lab2_modulacion import calcular_isi_db
        sps_list = self.cfg["lab2"]["sps_barrido"]
        span_list = self.cfg["lab2"]["span_barrido"]
        alpha = self.cfg["lab2"]["alpha"]
        
        fig, ax = plt.subplots(figsize=(9, 5))
        cmap = plt.cm.viridis(np.linspace(0.15, 0.85, len(span_list)))
        
        for j, span in enumerate(span_list):
            isi_vals = [calcular_isi_db(s, span, alpha) for s in sps_list]
            ax.plot(sps_list, isi_vals, "o-", color=cmap[j], label=f"Span = {span} sím")
            
        ax.axhline(-60, color="red", ls="--", lw=1.5, label="Criterio Seguro ISImax = -60 dB")
        ax.set_xlabel("Factor de Sobremuestreo Interpolado 'L' (Samples per Symbol)")
        ax.set_ylabel("Magnitud del Inter-Symbol Interference Residual [dB]")
        ax.set_title("Traducción a Ruido Multiplicativo: Tolerancia del Truncamiento y Frecuencia de Muestreo", fontweight="bold")
        ax.legend()
        ax.grid(True, alpha=0.3)
        self._guardar(fig, "barrido_isi_sps_span")

    def _p29_1_calculo_isi(self):
        from lab2_modulacion import crear_filtro_rrc, sobremuestrear
        sps = 4
        span = 8
        alpha = self.cfg["lab2"]["alpha"]
        
        # Filtro RRC
        h = crear_filtro_rrc(sps, span, alpha)
        c = len(h) // 2
        t_base = (np.arange(len(h)) - c) / sps
        
        fig, axes = plt.subplots(2, 1, figsize=(10, 10))
        fig.subplots_adjust(hspace=0.3)
        ax = axes[0]
        ax_zoom = axes[1]
        
        secuencia = [1, -1, 1, 1, -1]
        centros_k = [-2, -1, 0, 1, 2]
        colores_ady = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#8c564b"]
        
        # Mismo cálculo que el modulador real en la simulación
        up = sobremuestrear(np.array(secuencia), sps)
        suma_total = np.convolve(up, h, mode="full").real
        
        # Alinear tiempo: El retardo es 'c'. El k=0 está en el índice 2 de la secuencia.
        idx_centro_0 = 2 * sps + c
        t_total = (np.arange(len(suma_total)) - idx_centro_0) / sps
        
        isi_total_en_t0 = 0
        val_t0 = h[c]
        
        for ax_i in axes:
            for k_val, sym, color in zip(centros_k, secuencia, colores_ady):
                t_desplazado = t_base + k_val
                pulso = sym * h
                
                if k_val == 0:
                    lbl = "Símbolo de Interés (Ideal, k=0)" if ax_i == ax else None
                    ax_i.plot(t_desplazado, pulso, color="red", lw=3.0, zorder=5, label=lbl)
                    ax_i.plot(0, val_t0, "ro", markersize=8, zorder=6)
                else:
                    lbl = "Símbolos Adyacentes (RRC)" if k_val == centros_k[0] and ax_i == ax else None
                    ax_i.plot(t_desplazado, pulso, color=color, lw=1.5, ls="--", label=lbl, alpha=0.7)
                    
                    if ax_i == ax_zoom:
                        idx_int = c - k_val * sps
                        if 0 <= idx_int < len(pulso):
                            val_int = pulso[idx_int]
                            ax_i.plot([0, 0], [val_t0 + isi_total_en_t0, val_t0 + isi_total_en_t0 + val_int], color=color, ls=":", lw=2)
                            isi_total_en_t0 += val_int
                            
            lbl_sum = "Señal Real Modulada (Simulación)" if ax_i == ax else None
            ax_i.plot(t_total, suma_total, color="indigo", lw=2.5, ls="-.", zorder=7, label=lbl_sum)
            
            if ax_i == ax_zoom:
                ax_i.plot([0, 0], [val_t0, val_t0 + isi_total_en_t0], color="black", lw=2.0, zorder=4, label="ISI Acumulado")
                ax_i.plot(0, val_t0 + isi_total_en_t0, "ko", markersize=8, zorder=8, label="Muestra Resultante Efectiva")
                
            ax_i.axhline(0, color="black", lw=1.5)
            ax_i.axvline(0, color="black", lw=1.5, ls="-", alpha=0.3)
            
            for k in range(-span + 1, span):
                if k != 0:
                    ax_i.axvline(k, color="gray", lw=1, ls=":", alpha=0.4)
                    
        ax.set_xlim(-4, 4)
        ax.set_ylim(-0.6, 1.4)
        ax.set_ylabel("Amplitud Completa")
        ax.set_title(f"Aparición de ISI Severo al usar Filto RRC en lugar de RC (sps={sps}, span={span}, α={alpha})\n"
                     f"Los lóbulos de RRC no cruzan por cero en múltiplos de Ts", fontweight="bold")
        ax.legend(loc="upper right", fontsize=9)
        ax.grid(True, alpha=0.3)
        
        ax_zoom.set_xlim(-0.8, 0.8)
        ax_zoom.set_ylim(val_t0 - 0.4, val_t0 + 0.4)
        ax_zoom.set_xlabel("Tiempo Normalizado [Ts]")
        ax_zoom.set_ylabel("Amplitud (Zoom en t=0)")
        ax_zoom.set_title("Detalle del ISI: Desviación debido a Lóbulos Adyacentes", fontweight="bold")
        ax_zoom.legend(loc="upper left", fontsize=9)
        ax_zoom.grid(True, alpha=0.5)
        
        self._guardar(fig, "calculo_isi_concepto")

    def _p29_2_eye_diagram_isi_modulador(self, l2_bpsk):
        from lab2_modulacion import crear_filtro_rrc, sobremuestrear
        
        params = [(2, 4), (4, 8), (8, 32)]
        alphas = [0.0, 0.5, 1.0]
        fig, axes = plt.subplots(len(alphas), len(params), figsize=(14, 12), sharex=False, sharey=True)
        fig.subplots_adjust(hspace=0.4, wspace=0.2)
        
        n_syms = 200
        sims = l2_bpsk["simbolos_tx"][:n_syms]
        
        for i, alpha_val in enumerate(alphas):
            for j, (sps_val, span_val) in enumerate(params):
                ax = axes[i, j]
                h = crear_filtro_rrc(sps_val, span_val, alpha_val)
                up = sobremuestrear(sims, sps_val)
                tx_sig = np.convolve(up, h, mode="full").real
                
                n_traces = min(150, n_syms - 2)
                t_ojo = np.arange(2 * sps_val + 1) / sps_val - 1
                
                for k in range(n_traces):
                    start = k * sps_val + (len(h) - 1) // 2 - sps_val
                    if start >= 0 and start + 2 * sps_val + 1 <= len(tx_sig):
                        seg = tx_sig[start : start + 2 * sps_val + 1]
                        ax.plot(t_ojo, seg, color=C_TX, alpha=0.15, lw=1.2)
                        
                ax.axvline(0, color="red", ls="--", lw=1.0, alpha=0.8)
                if i == 0:
                    ax.set_title(f"SPS={sps_val}, Span={span_val}", fontweight="bold")
                if j == 0:
                    ax.set_ylabel(f"α = {alpha_val}\nAmplitud", fontweight="bold")
                
                ax.grid(True, alpha=0.3)
                ax.set_xlim(-1, 1)
                if i == len(alphas) - 1:
                    ax.set_xlabel("Tiempo [Ts]")
                    
        fig.suptitle("Impacto del ISI: Ojo a la Salida del Filtro RRC (Modulador)", fontsize=14, fontweight="bold")
        self._guardar(fig, "ojo_salida_rrc_modulador")

    def _p29_3_eye_diagram_isi_demodulador(self, l2_bpsk):
        from lab2_modulacion import crear_filtro_rrc, sobremuestrear
        
        params = [(2, 4), (4, 8), (8, 32)]
        alphas = [0.0, 0.5, 1.0]
        fig, axes = plt.subplots(len(alphas), len(params), figsize=(14, 12), sharex=False, sharey=True)
        fig.subplots_adjust(hspace=0.4, wspace=0.2)
        
        n_syms = 200
        sims = l2_bpsk["simbolos_tx"][:n_syms]
        
        for i, alpha_val in enumerate(alphas):
            for j, (sps_val, span_val) in enumerate(params):
                ax = axes[i, j]
                h_rrc = crear_filtro_rrc(sps_val, span_val, alpha_val)
                up = sobremuestrear(sims, sps_val)
                
                # Modulador + Demodulador acoplado (ideal, sin ruido)
                tx_sig = np.convolve(up, h_rrc, mode="full").real
                rx_sig = np.convolve(tx_sig, h_rrc, mode="full")
                
                n_traces = min(150, n_syms - 2)
                t_ojo = np.arange(2 * sps_val + 1) / sps_val - 1
                delay_total = len(h_rrc) - 1
                
                for k in range(n_traces):
                    start = k * sps_val + delay_total - sps_val
                    if start >= 0 and start + 2 * sps_val + 1 <= len(rx_sig):
                        seg = rx_sig[start : start + 2 * sps_val + 1]
                        ax.plot(t_ojo, seg, color=C_RX, alpha=0.15, lw=1.2)
                        
                ax.axvline(0, color="red", ls="--", lw=1.0, alpha=0.8)
                if i == 0:
                    ax.set_title(f"SPS={sps_val}, Span={span_val}", fontweight="bold")
                if j == 0:
                    ax.set_ylabel(f"α = {alpha_val}\nAmplitud", fontweight="bold")
                
                ax.grid(True, alpha=0.3)
                ax.set_xlim(-1, 1)
                if i == len(alphas) - 1:
                    ax.set_xlabel("Tiempo [Ts]")
                    
        fig.suptitle("Impacto del ISI: Ojo a la Salida del Filtro Acoplado (Demodulador Sin Ruido)", fontsize=14, fontweight="bold")
        self._guardar(fig, "ojo_salida_rrc_demodulador")

    def _p29_5_upsampling_bpsk_qpsk(self, l2_bpsk, l2_qpsk_rot):
        sps = self.cfg["lab2"]["sps"]
        span = self.cfg["lab2"]["filter_len_simbolos"]
        delay = (sps * span) // 2
        
        n_up = self.cfg["lab2"].get("num_muestras_plot_upsampling", 70)
        n_muestras = n_up + delay
        
        # Calculate exactly how many symbols are needed to generate 'n_muestras' (ceiling division)
        n_syms = (n_muestras + sps - 1) // sps
        
        fig, axes = plt.subplots(4, 1, figsize=(10, 12), sharex=True)
        fig.subplots_adjust(hspace=0.4)
        
        sims_b = l2_bpsk["simbolos_tx"][:n_syms]
        sims_q = l2_qpsk_rot["simbolos_tx"][:n_syms]
        
        up_b = np.zeros(len(sims_b) * sps, dtype=complex)
        up_b[::sps] = sims_b
        up_b = up_b[:n_muestras]
        
        up_q = np.zeros(len(sims_q) * sps, dtype=complex)
        up_q[::sps] = sims_q
        up_q = up_q[:n_muestras]
        
        t = np.arange(n_muestras)
        
        def plot_up(ax, sig_comp, sims_comp, color, lbl):
            markerline, stemlines, baseline = ax.stem(t, sig_comp, basefmt=" ", linefmt="C0-", markerfmt="C0o")
            plt.setp(markerline, color=color, markersize=4)
            plt.setp(stemlines, color=color, alpha=0.4, linestyle="-")
            
            # Dummy plot for legend
            ax.plot([], [], color=color, marker="o", ls="-", label="Upsampling (y[n])")
            
            cross_x = np.arange(n_syms) * sps
            valid_idx = cross_x < n_muestras
            cross_x = cross_x[valid_idx]
            cross_y = np.sign(sims_comp[:n_syms])[valid_idx] * 0.9
            
            if len(cross_x) > 0:
                ax.plot(cross_x, cross_y, "kx", markeredgewidth=2, markersize=7, label="Entrada Símbolos (Ref)")
                
            ax.set_ylim(-1.2, 1.2)
            ax.grid(True, alpha=0.3)
            ax.set_ylabel(lbl)
            ax.legend(loc="upper right", fontsize=8)
            
        plot_up(axes[0], up_b.real, sims_b.real, C_BPSK, "I (In-Phase)")
        axes[0].set_title(f"BPSK (Eje Real) — Upsampling (L={sps})", fontweight="bold")
        plot_up(axes[1], up_b.imag, sims_b.imag, C_BPSK, "Q (Quadrature)")
        
        plot_up(axes[2], up_q.real, sims_q.real, C_QPSK, "I (In-Phase)")
        axes[2].set_title(f"QPSK (Rotada) — Upsampling (L={sps})", fontweight="bold")
        plot_up(axes[3], up_q.imag, sims_q.imag, C_QPSK, "Q (Quadrature)")
        
        axes[-1].set_xlabel("Muestras (n)")
        self._guardar(fig, "upsampling_stem_bpsk_qpsk")

    def _p30_convolucion_rrc_bpsk_qpsk(self, l2_bpsk, l2_qpsk_rot):
        from lab2_modulacion import crear_filtro_rrc, sobremuestrear
        sps = self.cfg["lab2"]["sps"]
        span = self.cfg["lab2"]["filter_len_simbolos"]
        alpha = self.cfg["lab2"]["alpha"]
        
        h = crear_filtro_rrc(sps, span, alpha)
        delay = (len(h) - 1) // 2
        
        n_up = self.cfg["lab2"].get("num_muestras_plot_upsampling", 70)
        # La gráfica de convolución recibe las mismas muestras crudas que 33, pero desplazadas por D.
        n_muestras = n_up + delay
        
        n_syms = (n_up + sps - 1) // sps
        max_len = n_muestras
        
        sims_b = l2_bpsk["simbolos_tx"][:n_syms + span + 2]
        sims_q = l2_qpsk_rot["simbolos_tx"][:n_syms + span + 2]
        
        up_b = sobremuestrear(sims_b, sps)
        full_b = np.convolve(up_b, h, mode="full")
        
        up_q = sobremuestrear(sims_q, sps)
        full_q = np.convolve(up_q, h, mode="full")
        
        fig, axes = plt.subplots(4, 1, figsize=(10, 12), sharex=True)
        fig.subplots_adjust(hspace=0.4)
        
        def plot_conv(ax, sig_full, sims, is_imag, color, title):
            t = np.arange(max_len)
            sig = sig_full[:max_len]
            if is_imag:
                sig = sig.imag
                sims_real = sims.imag
            else:
                sig = sig.real
                sims_real = sims.real
                
            markerline, stemlines, baseline = ax.stem(t, sig, basefmt=" ", linefmt="C0-", markerfmt="C0o")
            plt.setp(markerline, color=color, markersize=4)
            plt.setp(stemlines, color=color, linestyle="-")
            
            # Dummy plot for legend
            ax.plot([], [], color=color, marker="o", ls="-", label="Tx (Salida Filtro)")
            
            cross_x = delay + np.arange(n_syms) * sps
            
            # Solo trazamos las cruces que caen dentro del dominio de n_muestras
            valid_idx = cross_x < max_len
            cross_x = cross_x[valid_idx]
            cross_y = np.sign(sims_real[:n_syms])[valid_idx] * 0.74
            
            if len(cross_x) > 0:
                ax.plot(cross_x, cross_y, "kx", markeredgewidth=2, markersize=7, label="Entrada (+Delay)")
            
            if delay < max_len:
                ax.axvline(delay, color="gray", ls="--", lw=1.5)
                ax.text(delay + max_len*0.02, 0.45, "Transitorio → Estable", color="black", fontsize=8)
            ax.set_title(title, fontweight="bold")
            ax.grid(True, alpha=0.3)
            ax.legend(loc="upper right", fontsize=8)
            ax.set_ylabel("Amplitud")
            ax.set_ylim(-0.9, 0.9)
            
        plot_conv(axes[0], full_b, sims_b, False, C_BPSK, "BPSK (Eje Real) — Comp. I Convolucionada")
        plot_conv(axes[1], full_b, sims_b, True,  C_BPSK, "BPSK (Eje Real) — Comp. Q Convolucionada")
        plot_conv(axes[2], full_q, sims_q, False, C_QPSK, "QPSK (Rotada) — Comp. I Convolucionada")
        plot_conv(axes[3], full_q, sims_q, True,  C_QPSK, "QPSK (Rotada) — Comp. Q Convolucionada")
        
        axes[-1].set_xlabel("Muestras (Tiempo real de Tx)")
        fig.suptitle(f"Secuencia Convolucionada en Tiempo con Pulso RRC (L/sps={sps}, Span={span} símbolos)", fontsize=14, fontweight="bold")
        self._guardar(fig, "secuencia_convolucionada_rrc")

    def _p34b_tx_vs_rx_ruidosa_bpsk_qpsk(self, l2_bpsk, l2_qpsk_rot, lab3_res):
        sps = self.cfg["lab2"]["sps"]
        span = self.cfg["lab2"]["filter_len_simbolos"]
        from lab2_modulacion import crear_filtro_rrc
        h = crear_filtro_rrc(sps, span, self.cfg["lab2"]["alpha"])
        delay = (len(h) - 1) // 2
        
        n_up = self.cfg["lab2"].get("num_muestras_plot_upsampling", 70)
        n_muestras = n_up + delay
        n_syms = (n_up + sps - 1) // sps
        max_len = n_muestras
        
        sims_b = l2_bpsk["simbolos_tx"][:n_syms + span + 2]
        sims_q = l2_qpsk_rot["simbolos_tx"][:n_syms + span + 2]
        
        from lab2_modulacion import sobremuestrear
        # Reconstruimos la señal convolucionada completa (con transitorio) para comparacion directa con _p30
        up_b = sobremuestrear(sims_b, sps)
        full_b = np.convolve(up_b, h, mode="full")
        tx_b = full_b[:max_len]
        
        up_q = sobremuestrear(sims_q, sps)
        full_q = np.convolve(up_q, h, mode="full")
        tx_q = full_q[:max_len]
        
        # El ruido del canal se añadió a la señal estable, lo replicamos aquí
        rx_b = np.copy(tx_b)
        ruido_b = lab3_res["senal_ruidosa_bpsk"][:n_up] - l2_bpsk["signal_iq"][:n_up]
        rx_b[delay : delay + n_up] += ruido_b
        
        rx_q = np.copy(tx_q)
        ruido_q = lab3_res["senal_ruidosa_qpsk_rot"][:n_up] - l2_qpsk_rot["signal_iq"][:n_up]
        rx_q[delay : delay + n_up] += ruido_q
        
        fig, axes = plt.subplots(4, 1, figsize=(10, 12), sharex=True)
        fig.subplots_adjust(hspace=0.4)
        
        def plot_comp(ax, sig_tx, sig_rx, sims, is_imag, color, title):
            t = np.arange(max_len)
            tx = sig_tx.imag if is_imag else sig_tx.real
            rx = sig_rx.imag if is_imag else sig_rx.real
            sims_real = sims.imag if is_imag else sims.real
            
            # STEM para Tx transparente: IDÉNTICO a la imagen 34_secuencia_convolucionada_rrc
            m_tx, s_tx, b_tx = ax.stem(t, tx, basefmt=" ", linefmt="C0-", markerfmt="C0o")
            plt.setp(m_tx, color=color, markersize=4, alpha=0.3)
            plt.setp(s_tx, color=color, linestyle="-", alpha=0.3)
            
            # STEM para Rx: Exactamente encima, mismo color, pero punteado y con cruces
            m_rx, s_rx, b_rx = ax.stem(t, rx, basefmt=" ", linefmt="C1-", markerfmt="C1x")
            plt.setp(m_rx, color=color, markersize=5, markeredgewidth=1.2, alpha=0.9)
            plt.setp(s_rx, color=color, linestyle=":", alpha=0.6)
            
            ax.plot([], [], color=color, marker="o", ls="-", alpha=0.4, label="Tx (Limpia RRC)")
            ax.plot([], [], color=color, marker="x", ls=":", alpha=0.9, label="Rx (Ruido AWGN)")
            
            cross_x = delay + np.arange(n_syms) * sps
            valid_idx = cross_x < max_len
            cross_x = cross_x[valid_idx]
            cross_y = np.sign(sims_real[:n_syms])[valid_idx] * 0.74
            
            if len(cross_x) > 0:
                ax.plot(cross_x, cross_y, "kx", markeredgewidth=2, markersize=7, label="Entrada (+Delay)")
                
            if delay < max_len:
                ax.axvline(delay, color="gray", ls="--", lw=1.5)
                
            ax.set_title(title, fontweight="bold")
            ax.set_ylabel("Amplitud")
            ax.grid(True, alpha=0.3)
            ax.legend(loc="upper right", fontsize=8)
            ax.set_ylim(-1.5, 1.5)
            
        plot_comp(axes[0], tx_b, rx_b, sims_b, False, C_BPSK, "BPSK — Comp. I (RX Superpuesta)")
        plot_comp(axes[1], tx_b, rx_b, sims_b, True,  C_BPSK, "BPSK — Comp. Q (RX Superpuesta)")
        plot_comp(axes[2], tx_q, rx_q, sims_q, False, C_QPSK, "QPSK (Rotada) — Comp. I (RX Superpuesta)")
        plot_comp(axes[3], tx_q, rx_q, sims_q, True,  C_QPSK, "QPSK (Rotada) — Comp. Q (RX Superpuesta)")
        
        axes[-1].set_xlabel("Muestras de Tiempo (n)")
        fig.suptitle("Comparativa: TX (RRC base) vs RX (AWGN Crudo, superposición perfecta)", fontsize=14, fontweight="bold")
        self._guardar(fig, "comparativa_tx_rx_noise_bpsk_qpsk")

    def _p34c_downsampling_rx_stem(self, l2_bpsk, l2_qpsk_rot, r_lab3):
        fig, axes = plt.subplots(4, 1, figsize=(10, 12), sharex=True)
        fig.subplots_adjust(hspace=0.4)
        
        sps = self.cfg["lab2"]["sps"]
        span = self.cfg["lab2"]["filter_len_simbolos"]
        delay = (sps * span) // 2
        
        n_up = self.cfg["lab2"].get("num_muestras_plot_upsampling", 70)
        n_muestras = n_up + delay
        
        n_syms = (n_muestras + sps - 1) // sps
        
        # Puntos de datos submuestreados/sincronizados directamente desde la salida r_lab3
        syms_b = r_lab3["rx_sym_bpsk"][:n_syms]
        syms_q = r_lab3["rx_sym_qpsk_rot"][:n_syms]
        
        tx_b = l2_bpsk["simbolos_tx"][:n_syms]
        tx_q = l2_qpsk_rot["simbolos_tx"][:n_syms]
        
        k = np.arange(n_syms)
        
        def plot_ds(ax, syms, tx_syms, is_imag, color, title):
            s = syms.imag if is_imag else syms.real
            tx_s = tx_syms.imag if is_imag else tx_syms.real
            
            markerline, stemlines, baseline = ax.stem(k, s, basefmt=" ", linefmt=color)
            plt.setp(markerline, color=color, markersize=5)
            plt.setp(stemlines, color=color, alpha=0.6, linestyle="-")
            
            ax.plot([], [], color=color, marker="o", ls="-", label="Rx (Downsampling)")
            
            cross_y = np.sign(tx_s) * 0.9
            ax.plot(k, cross_y, "kx", markeredgewidth=2, markersize=7, label="Entrada Símbolos (Ref)")
            
            ax.set_title(title, fontweight="bold")
            ax.set_ylabel("Amplitud Rx")
            ax.grid(True, alpha=0.3)
            ax.axhline(0, color="k", lw=1.2)
            ax.legend(loc="upper right", fontsize=8)
            y_max = max(1.5, np.max(np.abs(s)) * 1.3)
            ax.set_ylim(-y_max, y_max)
            
        plot_ds(axes[0], syms_b, tx_b, False, C_BPSK, "BPSK Sincronizado — Downsampling I")
        plot_ds(axes[1], syms_b, tx_b, True,  C_BPSK, "BPSK Sincronizado — Downsampling Q")
        plot_ds(axes[2], syms_q, tx_q, False, C_QPSK, "QPSK Sincronizado — Downsampling I")
        plot_ds(axes[3], syms_q, tx_q, True,  C_QPSK, "QPSK Sincronizado — Downsampling Q")
        
        axes[-1].set_xlabel("Instantes de Símbolo (k)")
        fig.suptitle("Señales I/Q en el Receptor (Sincronización Óptima y Downsampling)", fontsize=14, fontweight="bold")
        self._guardar(fig, "rx_downsampling_sincronizado_bpsk_qpsk")


    def _p35_iq_t(self, res_dict, nombre, titulo_prefijo="BPSK"):
        from lab2_modulacion import crear_filtro_rrc, sobremuestrear
        sims = res_dict["simbolos_tx"]
        sps = res_dict["sps"]
        alpha = res_dict["alpha"]
        
        span = self.cfg["lab2"]["filter_len_simbolos"]
        
        h = crear_filtro_rrc(sps, span, alpha)
        delay = (len(h) - 1) // 2
        
        n_up = self.cfg["lab2"].get("num_muestras_plot_upsampling", 70)
        n_muestras = n_up + delay
        n_syms = (n_up + sps - 1) // sps
        
        # Misma convolución cruda que _p30 para alinear muestra a muestra
        sims_used = sims[:n_syms + span + 2]
        up = sobremuestrear(sims_used, sps)
        full = np.convolve(up, h, mode="full")
        
        fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
        fig.subplots_adjust(hspace=0.3)
        
        t = np.arange(n_muestras)
        sig_real = full.real[:n_muestras]
        sig_imag = full.imag[:n_muestras]
        
        def plot_iq(ax, sig_comp, sims_comp, color, lbl):
            ax.plot(t, sig_comp, color=color, lw=2, label="I(t)/Q(t) (Banda Base Continua)")
            
            # Cruces en delay + k*sps (misma posición que en gráfica 34)
            cross_x = delay + np.arange(n_syms) * sps
            valid_idx = cross_x < n_muestras
            cross_x = cross_x[valid_idx]
            cross_y = np.sign(sims_comp[:n_syms])[valid_idx] * 0.74
            
            if len(cross_x) > 0:
                ax.plot(cross_x, cross_y, "kx", markeredgewidth=2, markersize=8, label="Símbolos (Desplazados +D)")
                
            if delay < n_muestras:
                ax.axvline(delay, color="gray", ls="--", lw=1.5)
                ax.text(delay + n_muestras*0.02, 0.45, "Transitorio → Estable", color="black", fontsize=8)
                
            y_max = max(np.max(np.abs(sig_comp)) * 1.3, 1.5)
            ax.set_ylim(-y_max, y_max)
            ax.grid(True, alpha=0.3)
            ax.set_ylabel(lbl)
            ax.legend(loc="upper right", fontsize=8)
            
        plot_iq(axes[0], sig_real, sims_used.real, "C0", "Amplitud I")
        axes[0].set_title(f"Componente Continua I(t) en Banda Base Filtrada - {titulo_prefijo}", fontweight="bold")
        
        plot_iq(axes[1], sig_imag, sims_used.imag, "C1", "Amplitud Q")
        axes[1].set_title(f"Componente Continua Q(t) en Banda Base Filtrada - {titulo_prefijo}", fontweight="bold")
        axes[1].set_xlabel("Muestras (n)")
        
        self._guardar(fig, f"banda_base_iq_{nombre}")

    def _p36_banda_paso(self, res_dict, nombre, titulo_prefijo="BPSK"):
        from scipy.signal import welch
        sig_iq = res_dict["signal_iq"]
        fs_tx = res_dict["fs_tx"]
        bw = res_dict["BW"]
        
        fc_GHz = self.cfg["lab2"].get("frecuencia_portadora_ghz", 2.2)
        
        fig, ax = plt.subplots(figsize=(10, 5))
        
        # PSD Teorema de Translación
        f_bb, Pxx_bb = welch(sig_iq, fs=fs_tx, nperseg=4096, return_onesided=False, scaling="density")
        f_bb = np.fft.fftshift(f_bb)
        Pxx_bb = np.fft.fftshift(Pxx_bb)
        
        # Traslación a +fc (Pxx/4)
        Pxx_rf = Pxx_bb / 4.0
        P_db_rf = 10 * np.log10(Pxx_rf + 1e-15)
        
        f_GHz_axis = fc_GHz + (f_bb / 1e9)
        bw_GHz = bw / 1e9
        
        valid = (f_GHz_axis >= fc_GHz - 0.00004) & (f_GHz_axis <= fc_GHz + 0.00004)
        ax.plot(f_GHz_axis[valid], P_db_rf[valid], color="purple", label="PSD de s(t)")
        ax.axvline(fc_GHz, color="k", ls="--", alpha=0.6, label=f"Portadora (fc = {fc_GHz} GHz)")
        
        # BW analítico que ya usa Rs y alpha (Rb, k, sps)
        ax.axvline(fc_GHz - bw_GHz/2, color="g", ls=":", alpha=0.8, label=f"Límite BW Teórico ({bw/1000:.1f} kHz)")
        ax.axvline(fc_GHz + bw_GHz/2, color="g", ls=":", alpha=0.8)
        
        ax.set_title(f"Densidad Espectral de Potencia en Banda S (Salida del Modulador) - {titulo_prefijo}", fontweight="bold")
        ax.set_xlabel("Frecuencia [GHz]")
        ax.set_ylabel("PSD [dB/Hz]")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right")
        
        import matplotlib.ticker as ticker
        ax.xaxis.set_major_formatter(ticker.FormatStrFormatter('%.6f'))
        
        self._guardar(fig, f"banda_paso_{nombre}")

    def _p37_constelacion_span_isi(self, res_dict, nombre, titulo_prefijo="BPSK"):
        """Muestra constelaciones Rx (sin ruido) para distintos spans del filtro RRC,
        evidenciando cómo el truncamiento del filtro introduce ISI.
        Usa los datos reales del pipeline (simbolos_tx de la señal procesada)."""
        from lab2_modulacion import crear_filtro_rrc, sobremuestrear, calcular_isi_db
        
        sps = res_dict["sps"]
        alpha = res_dict["alpha"]
        simbolos_tx = res_dict["simbolos_tx"]
        span_cfg = self.cfg["lab2"]["filter_len_simbolos"]

        # Siempre incluir el span elegido; mostrar dos menores como referencia de ISI
        sp_a = max(2, span_cfg // 4)
        sp_b = max(4, span_cfg // 2)
        spans = [sp_a, sp_b, span_cfg]

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        fig.subplots_adjust(wspace=0.30)
        
        for idx, sp in enumerate(spans):
            ax = axes[idx]
            
            # Filtro RRC con este span
            h = crear_filtro_rrc(sps, sp, alpha)
            delay = (len(h) - 1) // 2
            
            # Tx: upsampling + filtro RRC (datos reales del proyecto)
            up = sobremuestrear(simbolos_tx, sps)
            tx_full = np.convolve(up, h, mode="full")
            tx_sig = tx_full[delay: delay + len(up)]
            
            # Normalizar como hace lab2
            std = np.std(tx_sig)
            if std > 0:
                tx_sig /= std
            
            # Rx: filtro acoplado (mismo RRC) SIN ruido AWGN
            rx_full = np.convolve(tx_sig, h, mode="full")
            rx_sig = rx_full[delay: delay + len(tx_sig)]
            
            # Submuestreo en instantes óptimos — TODOS los símbolos
            rx_sym = rx_sig[::sps][:len(simbolos_tx)]
            
            # ISI analítico (misma función que usa el barrido de la gráfica 32)
            isi_db = calcular_isi_db(sps, sp, alpha)
            
            # Graficar TODAS las muestras reales recibidas
            ax.scatter(rx_sym.real, rx_sym.imag, s=2, alpha=0.25, color="steelblue")
            
            max_val = max(np.max(np.abs(rx_sym.real)), np.max(np.abs(rx_sym.imag))) * 1.3
            ax.set_xlim(-max_val, max_val)
            ax.set_ylim(-max_val, max_val)
            ax.axhline(0, color="gray", lw=0.8, ls="--")
            ax.axvline(0, color="gray", lw=0.8, ls="--")
            ax.set_aspect("equal")
            elegido = "  ✓ ELEGIDO" if sp == span_cfg else ""
            ax.set_title(f"Span = {sp} símbolos{elegido}\nISI = {isi_db:.1f} dB",
                         fontweight="bold", fontsize=11,
                         color="darkgreen" if sp == span_cfg else "black")
            ax.set_xlabel("In-Phase (I)")
            if idx == 0:
                ax.set_ylabel("Quadrature (Q)")
            ax.grid(True, alpha=0.3)
        
        fig.suptitle(f"Efecto del Truncamiento del Filtro RRC sobre la Constelación — {titulo_prefijo}\n"
                     f"(α={alpha}, sps={sps}, Sin Ruido AWGN — Solo ISI Residual)",
                     fontsize=13, fontweight="bold")
        self._guardar(fig, f"constelacion_span_isi_{nombre}")

    # ==========================================================
    # LAB 3: PIPELINE DEL RECEPTOR
    # ==========================================================

    def _p_canal_awgn_psd(self, l2, senal_ruidosa, nombre, titulo, ebnodb):
        """
        PSD de la señal en banda de paso limpia vs con AWGN.
        Muestra el piso de ruido introducido por el canal.
        """
        from scipy.signal import welch
        fc_GHz = self.cfg["lab2"].get("frecuencia_portadora_ghz", 2.2)
        fs_tx  = l2["fs_tx"]
        bw     = l2["BW"]

        fig, ax = plt.subplots(figsize=(10, 5))

        def _psd_db(sig):
            f_bb, Pxx = welch(sig, fs=fs_tx, nperseg=4096,
                              return_onesided=False, scaling="density")
            f_bb = np.fft.fftshift(f_bb)
            Pxx  = np.fft.fftshift(Pxx) / 4.0
            return fc_GHz + f_bb / 1e9, 10 * np.log10(Pxx + 1e-15)

        f_clean, P_clean = _psd_db(l2["signal_iq"])
        f_noisy, P_noisy = _psd_db(senal_ruidosa)

        bw_GHz = bw / 1e9
        valid = (f_clean >= fc_GHz - 0.00004) & (f_clean <= fc_GHz + 0.00004)

        # Eliminado TX limpia
        ax.plot(f_noisy[valid], P_noisy[valid], color=C_RX,  lw=1.5,
                alpha=0.85, label=f"TX + AWGN  (Eb/N₀ = {ebnodb:.1f} dB)")
        ax.axvline(fc_GHz, color="k", ls="--", alpha=0.6,
                   label=f"Portadora (fc = {fc_GHz} GHz)")
        ax.axvline(fc_GHz - bw_GHz / 2, color="g", ls=":",
                   label=f"BW teórico ±{bw/1e3:.1f} kHz")
        ax.axvline(fc_GHz + bw_GHz / 2, color="g", ls=":")

        ax.set_title(f"Canal AWGN — PSD Banda de Paso con Ruido — {titulo}\n"
                     f"Eb/N₀ = {ebnodb:.1f} dB  (ajustable en config.json → lab3.ebnodb_constelacion)",
                     fontweight="bold")
        ax.set_xlabel("Frecuencia [GHz]")
        ax.set_ylabel("PSD [dB/Hz]")
        ax.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.6f"))
        ax.legend(loc="upper right")
        ax.grid(True, alpha=0.3)
        self._guardar(fig, f"canal_awgn_psd_{nombre}")

    def _p_canal_awgn_psd_comparativa(self, l2_bpsk, l2_qpsk_rot,
                                       vis_bpsk_comp, vis_qpsk_rot_comp,
                                       ebnodb_comp_bpsk, ebnodb_comp_qpsk):
        """
        Comparativa PSD del canal AWGN para múltiples Eb/N₀.
        2 subplots (BPSK | QPSK), cada uno con N curvas superpuestas.
        """
        from scipy.signal import welch

        fc_GHz = self.cfg["lab2"].get("frecuencia_portadora_ghz", 2.2)
        colors_ebn = plt.cm.plasma(np.linspace(0.15, 0.85, len(ebnodb_comp_bpsk)))

        fig, (ax_b, ax_q) = plt.subplots(1, 2, figsize=(16, 6))
        fig.subplots_adjust(wspace=0.30)

        def _plot_multi(ax, l2, vis_comp, ebnodb_comp, titulo_mod):
            fs_tx = l2["fs_tx"]
            bw = l2["BW"]
            bw_GHz = bw / 1e9

            def _psd_db_fixed(sig):
                f_bb, Pxx = welch(sig, fs=fs_tx, nperseg=4096,
                                  return_onesided=False, scaling="density")
                f_bb = np.fft.fftshift(f_bb)
                Pxx = np.fft.fftshift(Pxx) / 4.0
                f = fc_GHz + f_bb / 1e9
                p_db = 10 * np.log10(Pxx + 1e-15)
                # Fijar piso de ruido a -60 dB
                mask_fuera = np.abs(f - fc_GHz) > (bw_GHz * 0.8)
                piso_actual = np.mean(p_db[mask_fuera]) if any(mask_fuera) else np.min(p_db)
                offset = -60.0 - piso_actual
                return f, p_db + offset

            # Ref limit
            f_clean, _ = welch(l2["signal_iq"], fs=fs_tx, nperseg=4096,
                               return_onesided=False, scaling="density")
            f_clean = np.fft.fftshift(f_clean)
            f_ref = fc_GHz + f_clean / 1e9
            valid = (f_ref >= fc_GHz - 0.00004) & (f_ref <= fc_GHz + 0.00004)

            for i, (vis, ebn) in enumerate(zip(vis_comp, ebnodb_comp)):
                f_n, P_n = _psd_db_fixed(vis["senal_ruidosa"])
                ax.plot(f_n[valid], P_n[valid], color=colors_ebn[i], lw=1.5,
                        alpha=0.85, label=f"Eb/N₀ = {ebn:.1f} dB")

            ax.axvline(fc_GHz, color="k", ls="--", alpha=0.4, lw=0.8)
            ax.axvline(fc_GHz - bw_GHz / 2, color="g", ls=":", alpha=0.8,
                       label=f"BW ±{bw/1e3:.1f} kHz")
            ax.axvline(fc_GHz + bw_GHz / 2, color="g", ls=":", alpha=0.8)

            ax.set_title(f"{titulo_mod}", fontweight="bold")
            ax.set_xlabel("Frecuencia [GHz]")
            ax.set_ylabel("PSD [dB/Hz]")
            ax.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.6f"))
            ax.legend(loc="upper right", fontsize=8)
            ax.grid(True, alpha=0.3)

        _plot_multi(ax_b, l2_bpsk, vis_bpsk_comp, ebnodb_comp_bpsk, "BPSK (Eje Real)")
        _plot_multi(ax_q, l2_qpsk_rot, vis_qpsk_rot_comp, ebnodb_comp_qpsk, "QPSK (Rotada 45°)")

        ebn_str_b = ", ".join(f"{e:.1f}" for e in ebnodb_comp_bpsk)
        ebn_str_q = ", ".join(f"{e:.1f}" for e in ebnodb_comp_qpsk)
        fig.suptitle(f"Comparativa Canal AWGN — PSD en Banda de Paso\n"
                     f"Eb/N₀ BPSK = {{{ebn_str_b}}} dB  |  Eb/N₀ QPSK = {{{ebn_str_q}}} dB",
                     fontsize=14, fontweight="bold")
        self._guardar(fig, "canal_awgn_psd_comparativa_bpsk_qpsk")

    def _p_canal_awgn_psd_subplots(self, l2, vis_comp, ebnodb_comp,
                                    nombre, titulo_mod):
        """
        PSD del canal AWGN en 3 subplots verticales (uno por Eb/N₀).
        Sin señal TX limpia de referencia.
        """
        from scipy.signal import welch

        fc_GHz = self.cfg["lab2"].get("frecuencia_portadora_ghz", 2.2)
        fs_tx = l2["fs_tx"]
        bw = l2["BW"]
        bw_GHz = bw / 1e9
        colors_ebn = plt.cm.plasma(np.linspace(0.15, 0.85, len(ebnodb_comp)))

        n_cases = len(ebnodb_comp)
        fig, axes = plt.subplots(n_cases, 1, figsize=(12, 4.5 * n_cases), sharex=True)
        fig.subplots_adjust(hspace=0.35)
        if n_cases == 1:
            axes = [axes]

        def _psd_db_fixed(sig):
            f_bb, Pxx = welch(sig, fs=fs_tx, nperseg=4096,
                              return_onesided=False, scaling="density")
            f_bb = np.fft.fftshift(f_bb)
            Pxx = np.fft.fftshift(Pxx) / 4.0
            f = fc_GHz + f_bb / 1e9
            p_db = 10 * np.log10(Pxx + 1e-15)
            # Ya no forzamos el piso de ruido. La potencia de la señal es constante (~1W)
            # y el piso de ruido subirá a medida que el Eb/No disminuya.
            return f, p_db

        # Compute valid range once
        f_clean, _ = welch(l2["signal_iq"], fs=fs_tx, nperseg=4096,
                           return_onesided=False, scaling="density")
        f_clean = np.fft.fftshift(f_clean)
        f_ref = fc_GHz + f_clean / 1e9
        valid = (f_ref >= fc_GHz - 0.00004) & (f_ref <= fc_GHz + 0.00004)

        for i, (vis, ebn) in enumerate(zip(vis_comp, ebnodb_comp)):
            ax = axes[i]
            f_n, P_n = _psd_db_fixed(vis["senal_ruidosa"])

            ax.plot(f_n[valid], P_n[valid], color=colors_ebn[i], lw=1.8,
                    alpha=0.9, label=f"TX + AWGN  (Eb/N₀ = {ebn:.1f} dB)")

            ax.axvline(fc_GHz, color="k", ls="--", alpha=0.4, lw=0.8)
            ax.axvline(fc_GHz - bw_GHz / 2, color="g", ls=":", alpha=0.8,
                       label=f"BW ±{bw/1e3:.1f} kHz")
            ax.axvline(fc_GHz + bw_GHz / 2, color="g", ls=":", alpha=0.8)

            ax.set_title(f"Eb/N₀ = {ebn:.1f} dB", fontweight="bold")
            ax.set_ylabel("PSD [dB/Hz]")
            ax.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.6f"))
            ax.legend(loc="upper right", fontsize=9)
            ax.grid(True, alpha=0.3)

        axes[-1].set_xlabel("Frecuencia [GHz]")

        ebn_str = ", ".join(f"{e:.1f}" for e in ebnodb_comp)
        fig.suptitle(f"Canal AWGN — PSD Banda de Paso — {titulo_mod}\n"
                     f"Eb/N₀ = {{{ebn_str}}} dB",
                     fontsize=14, fontweight="bold")
        self._guardar(fig, f"canal_awgn_psd_subplots_{nombre}")

    def _p_filtro_acoplado_visual(self, l2, senal_ruidosa, senal_filtrada,
                                   nombre, titulo):
        """
        Muestra I/Q de la señal en banda base antes y después del filtro RRC.
        4 paneles: I(ruidosa), Q(ruidosa), I(filtrada), Q(filtrada).
        """
        n_muestras = min(len(senal_ruidosa), l2["sps"] * 30)

        t = np.arange(n_muestras) / l2["fs_tx"] * 1e6  # µs

        fig, axes = plt.subplots(4, 1, figsize=(11, 10), sharex=True)
        fig.subplots_adjust(hspace=0.35)

        # Para igualar escalas 2=1 y 4=3
        def _panel(ax, sig, color, lbl, subtitulo, ref_sig=None):
            if ref_sig is None:
                ref_sig = sig
            ax.plot(t, sig[:n_muestras], color=color, lw=0.8, alpha=0.9)
            ax.set_ylabel(lbl, fontsize=9)
            ax.set_title(subtitulo, fontsize=9, fontweight="bold")
            ax.set_ylim(np.percentile(ref_sig[:n_muestras].real, 0.5) * 1.4,
                        np.percentile(ref_sig[:n_muestras].real, 99.5) * 1.4)
            ax.grid(True, alpha=0.3)

        _panel(axes[0], senal_ruidosa.real,  C_RX,  "I (Amp.)",
               "Entrada Filtro — Componente I  [Con Ruido AWGN]")
        _panel(axes[1], senal_ruidosa.imag,  C_QPSK, "Q (Amp.)",
               "Entrada Filtro — Componente Q  [Con Ruido AWGN]", ref_sig=senal_ruidosa.real)
        _panel(axes[2], senal_filtrada.real, C_TX,   "I (Amp.)",
               "Salida Filtro Acoplado RRC — Componente I  [Ruido Reducido]")
        _panel(axes[3], senal_filtrada.imag, C_BPSK, "Q (Amp.)",
               "Salida Filtro Acoplado RRC — Componente Q  [Ruido Reducido]", ref_sig=senal_filtrada.real)

        axes[-1].set_xlabel("Tiempo [µs]")
        fig.suptitle(
            f"Demodulación Coherente + Filtro Acoplado (RRC) — {titulo}\n"
            f"(α={l2['alpha']}, sps={l2['sps']}, span={self.cfg['lab2']['filter_len_simbolos']})",
            fontsize=12, fontweight="bold")
        self._guardar(fig, f"filtro_acoplado_visual_{nombre}")

    def _p_ojo(self, senal_filtrada, sps, nombre, titulo):
        """
        Diagrama de ojo (eye diagram) de la señal filtrada antes del downsampling.
        Superpone segmentos de 2·sps muestras; el instante óptimo es el centro (sps).
        """
        n_sym    = len(senal_filtrada) // sps
        n_traces = min(self.cfg["lab3"].get("num_trazas_ojo", 500), n_sym - 2)
        t        = np.arange(2 * sps)

        fig, (ax_i, ax_q) = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
        fig.subplots_adjust(hspace=0.30)

        for k in range(n_traces):
            seg = senal_filtrada[k * sps: (k + 2) * sps]
            if len(seg) < 2 * sps:
                break
            ax_i.plot(t, seg.real, color=C_TX,   lw=0.35, alpha=0.18)
            ax_q.plot(t, seg.imag, color=C_QPSK, lw=0.35, alpha=0.18)

        for ax, color in [(ax_i, C_TX), (ax_q, C_QPSK)]:
            ax.axvline(sps, color="red", ls="--", lw=1.8,
                       label=f"Instante óptimo (n={sps})")
            ax.set_ylabel("Amplitud")
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=9, loc="upper right")

        ax_i.set_title(f"Componente I — Diagrama de Ojo", fontweight="bold")
        ax_q.set_title(f"Componente Q — Diagrama de Ojo", fontweight="bold")
        ax_q.set_xlabel(f"Muestra dentro del período [0 … {2*sps-1}]")

        fig.suptitle(
            f"Diagrama de Ojo — {titulo}  ({n_traces} trazas)\n"
            f"Apertura en el instante óptimo confirma ISI mínimo (sps={sps}, span="
            f"{self.cfg['lab2']['filter_len_simbolos']})",
            fontsize=11, fontweight="bold")
        self._guardar(fig, f"diagrama_ojo_{nombre}")

    def _p_constelacion_rx_noisy(self, l2, rx_sym, nombre, titulo, ebnodb):
        """
        Diagrama de constelación: muestras recibidas (scatter) vs puntos ideales.
        Incluye fronteras de decisión (Hard Decision).
        """
        const    = l2["const"]
        idx2bits = l2["idx2bits"]

        fig, ax = plt.subplots(figsize=(7, 7))

        # Muestras recibidas reales del pipeline
        ax.scatter(rx_sym.real, rx_sym.imag,
                   s=4, alpha=0.35, color=C_RX, label=f"Muestras Rx ({len(rx_sym)})")

        # Puntos ideales
        ax.scatter(const.real, const.imag,
                   s=90, color="black", marker="o", zorder=6, label="Constelación ideal")
        for i, c in enumerate(const):
            ax.annotate(idx2bits.get(i, "?"), (c.real, c.imag),
                        xytext=(8, 8), textcoords="offset points",
                        fontsize=11, fontweight="bold", color="black")

        # Fronteras de decisión según modulación
        max_val = max(np.max(np.abs(rx_sym.real)), np.max(np.abs(rx_sym.imag)),
                      np.max(np.abs(const))) * 1.25
        mod = l2.get("modulacion", "")
        if "BPSK" in mod:
            ax.axvline(0, color="green", ls="--", lw=1.8, label="Frontera decisión (I=0)")
        elif mod == "QPSK_ROT":
            # Puntos en diagonales → fronteras Voronoi = ejes I=0 y Q=0
            ax.axvline(0, color="green", ls="--", lw=1.5, label="Fronteras decisión")
            ax.axhline(0, color="green", ls="--", lw=1.5)
        else:
            # QPSK estándar: puntos en ejes → fronteras = diagonales Q=±I
            lim = max_val
            ax.plot([-lim, lim], [-lim, lim], color="green", ls="--",
                    lw=1.5, label="Fronteras decisión")
            ax.plot([-lim, lim], [lim, -lim], color="green", ls="--", lw=1.5)

        ax.axhline(0, color="gray", lw=0.8, ls=":")
        ax.axvline(0, color="gray", lw=0.8, ls=":")
        ax.set_xlim(-max_val, max_val)
        ax.set_ylim(-max_val, max_val)
        ax.set_aspect("equal")
        ax.set_xlabel("In-Phase (I)")
        ax.set_ylabel("Quadrature (Q)")
        ax.set_title(
            f"Constelación Recibida (Hard Decision) — {titulo}\n"
            f"Eb/N₀ = {ebnodb:.1f} dB  — Muestras reales del pipeline RX",
            fontweight="bold")
        ax.legend(fontsize=9, loc="upper right")
        ax.grid(True, alpha=0.3)
        self._guardar(fig, f"constelacion_rx_noisy_{nombre}")

    def _p_variacion_no_psd(self, l2, vis_comp_list, ebnodb_comp, nombre, titulo):
        """
        Una figura con 3 subplots (1×3): PSD TX+AWGN para 3 valores de Eb/N₀ distintos.
        """
        from scipy.signal import welch
        fc_ghz = self.cfg["lab2"].get("frecuencia_portadora_ghz", 2.2)
        fc     = fc_ghz * 1e9
        fs_tx  = l2["fs_tx"]

        n_cases = len(ebnodb_comp)
        fig, axes = plt.subplots(1, n_cases, figsize=(5 * n_cases, 5))
        fig.subplots_adjust(wspace=0.35)

        colors = plt.cm.plasma(np.linspace(0.2, 0.85, len(ebnodb_comp)))

        for idx, (vis, eb) in enumerate(zip(vis_comp_list, ebnodb_comp)):
            ax = axes[idx]
            sig_ruidosa = vis["senal_ruidosa"]
            nfft = min(4096, len(sig_ruidosa))
            f_bb, psd_rx = welch(sig_ruidosa, fs=fs_tx, nperseg=nfft, return_onesided=False)
            f_bp = np.fft.fftshift(f_bb) + fc

            # PSD TX limpia de referencia
            f_tx, psd_tx = welch(l2["signal_iq"], fs=fs_tx, nperseg=nfft, return_onesided=False)
            f_tx_bp = np.fft.fftshift(f_tx) + fc

            ax.plot(np.fft.fftshift(f_bp) / 1e9, 10 * np.log10(np.fft.fftshift(psd_rx) + 1e-20),
                    color=colors[idx], lw=1.2, label=f"TX+AWGN")
            ax.plot(np.fft.fftshift(f_tx_bp) / 1e9, 10 * np.log10(np.fft.fftshift(psd_tx) + 1e-20),
                    color=C_TX, lw=1.5, ls="--", alpha=0.7, label="TX limpia")

            ax.set_xlabel("Frecuencia [GHz]")
            ax.set_ylabel("PSD [dB]")
            ax.set_title(f"Eb/N₀ = {eb:.1f} dB", fontweight="bold")
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)

        fig.suptitle(f"Impacto del Ruido AWGN en la PSD — {titulo}\n"
                     f"Variación de N₀ (3 condiciones de canal)", fontsize=12, fontweight="bold")
        self._guardar(fig, f"variacion_no_psd_{nombre}")

    def _p_variacion_no_ojo(self, vis_comp_list, ebnodb_comp, sps, nombre, titulo):
        """
        Una figura con 2 filas × 3 columnas: diagramas de ojo (I arriba, Q abajo)
        para 3 valores de Eb/N₀.
        """
        n_trazas = self.cfg["lab3"].get("num_trazas_ojo", 500)
        n_cases = len(ebnodb_comp)
        fig, axes = plt.subplots(2, n_cases, figsize=(5 * n_cases, 8))
        fig.subplots_adjust(hspace=0.4, wspace=0.3)
        t = np.arange(2 * sps)

        colors = plt.cm.plasma(np.linspace(0.2, 0.85, len(ebnodb_comp)))

        for col, (vis, eb) in enumerate(zip(vis_comp_list, ebnodb_comp)):
            senal = vis["senal_filtrada"]
            n_sym = len(senal) // sps
            trazas = min(n_trazas, n_sym - 2)

            ax_i = axes[0, col]
            ax_q = axes[1, col]

            for k in range(trazas):
                seg = senal[k * sps: (k + 2) * sps]
                if len(seg) == 2 * sps:
                    ax_i.plot(t, seg.real, color=colors[col], lw=0.4, alpha=0.15)
                    ax_q.plot(t, seg.imag, color=colors[col], lw=0.4, alpha=0.15)

            for ax, comp in [(ax_i, "I (Real)"), (ax_q, "Q (Imag)")]:
                ax.axvline(sps, color="red", ls="--", lw=1.5, label="Instante óptimo")
                ax.set_xlabel("Muestra")
                ax.set_ylabel("Amplitud")
                ax.set_title(f"Eb/N₀ = {eb:.1f} dB — {comp}", fontweight="bold")
                ax.grid(True, alpha=0.3)
                ax.legend(fontsize=8)

        fig.suptitle(f"Diagrama de Ojo — {titulo}\nVariación de N₀ (efecto del ruido sobre apertura)",
                     fontsize=12, fontweight="bold")
        self._guardar(fig, f"variacion_no_ojo_{nombre}")

    def _p_variacion_no_constelacion(self, l2, vis_comp_list, ebnodb_comp, nombre, titulo):
        """
        Una figura con 1×3 subplots: constelación recibida para 3 valores de Eb/N₀.
        """
        const    = l2["const"]
        idx2bits = l2["idx2bits"]
        mod      = l2.get("modulacion", "")

        n_cases = len(ebnodb_comp)
        fig, axes = plt.subplots(1, n_cases, figsize=(5 * n_cases, 5))
        fig.subplots_adjust(wspace=0.3)
        colors = plt.cm.plasma(np.linspace(0.2, 0.85, len(ebnodb_comp)))

        for col, (vis, eb) in enumerate(zip(vis_comp_list, ebnodb_comp)):
            ax = axes[col]
            rx_sym = vis["rx_sym"]

            p_rx    = np.mean(np.abs(rx_sym) ** 2)
            p_const = np.mean(np.abs(const) ** 2)
            rx_norm = rx_sym * np.sqrt(p_const / (p_rx + 1e-30))

            ax.scatter(rx_norm.real, rx_norm.imag,
                       s=3, alpha=0.3, color=colors[col], label="Muestras Rx")
            ax.scatter(const.real, const.imag,
                       s=90, color="black", marker="o", zorder=6, label="Ideal")
            for i, c in enumerate(const):
                ax.annotate(idx2bits.get(i, "?"), (c.real, c.imag),
                            xytext=(7, 7), textcoords="offset points",
                            fontsize=10, fontweight="bold")

            max_val = max(np.max(np.abs(rx_norm.real)), np.max(np.abs(rx_norm.imag)),
                          np.max(np.abs(const))) * 1.3

            # Fronteras de decisión
            if "BPSK" in mod:
                ax.axvline(0, color="green", ls="--", lw=1.5, label="Frontera (I=0)")
            elif mod == "QPSK_ROT":
                ax.axvline(0, color="green", ls="--", lw=1.5, label="Fronteras")
                ax.axhline(0, color="green", ls="--", lw=1.5)
            else:
                lim = max_val
                ax.plot([-lim, lim], [-lim, lim], color="green", ls="--", lw=1.5)
                ax.plot([-lim, lim], [lim, -lim], color="green", ls="--", lw=1.5)

            ax.axhline(0, color="gray", lw=0.6, ls=":")
            ax.axvline(0, color="gray", lw=0.6, ls=":")
            ax.set_xlim(-max_val, max_val)
            ax.set_ylim(-max_val, max_val)
            ax.set_aspect("equal")
            ax.set_title(f"Eb/N₀ = {eb:.1f} dB", fontweight="bold")
            ax.set_xlabel("In-Phase (I)")
            if col == 0:
                ax.set_ylabel("Quadrature (Q)")
            ax.legend(fontsize=8, loc="upper right")
            ax.grid(True, alpha=0.3)

        fig.suptitle(f"Constelación Recibida — {titulo}\n"
                     f"Efecto del ruido AWGN (3 condiciones de canal)",
                     fontsize=12, fontweight="bold")
        self._guardar(fig, f"variacion_no_constelacion_{nombre}")

    # ==========================================================
    # CÁLCULOS BER
    # ==========================================================

    def _p_presupuesto_enlace(self, enlace):
        """
        Diagrama de cascada (waterfall) del presupuesto de enlace ATENEA.
        Muestra cada etapa del link budget con su valor en dB.
        """
        fig, (ax_cascade, ax_text) = plt.subplots(1, 2, figsize=(14, 7),
                                                    gridspec_kw={"width_ratios": [1.4, 1]})
        fig.subplots_adjust(wspace=0.08)

        # ── Cascada (waterfall) ──────────────────────────────────
        etapas = [
            ("P_tx\n(CubeSat)",     enlace["p_tx_dbm"],                   C_TX,   "+"),
            ("G_tx\n(Antena Tx)",   enlace["g_tx_dbi"],                   C_BPSK, "+"),
            ("FSPL\n(70 000 km)",  -enlace["fspl_db"],                    "tomato", "−"),
            ("G_rx\n(Parábola 13.5 m)", enlace["g_rx_dbi"],               C_RX,   "+"),
            ("P_rx\n(Recibida)",    enlace["p_rx_dbm"],                    "purple", "="),
        ]

        valores  = [e[1] for e in etapas]
        etiquetas = [e[0] for e in etapas]
        colores  = [e[2] for e in etapas]
        signos   = [e[3] for e in etapas]

        # Normalize to show as bar chart: last bar is absolute, others show cumulative
        bars_bottom = [0.0] * len(etapas)
        bars_height = list(valores)
        # Cumulative waterfall: each bar starts where previous ends, except last (absolute)
        running = 0.0
        for i in range(len(etapas) - 1):
            bars_bottom[i] = running if valores[i] > 0 else running + valores[i]
            bars_height[i] = abs(valores[i])
            running += valores[i]
        # Last bar: absolute P_rx (starts at 0, centered)
        bars_bottom[-1] = enlace["p_rx_dbm"]
        bars_height[-1] = 0  # just a marker

        x = np.arange(len(etapas))
        bar_w = 0.55

        for i, (bot, h, col, val, sgn) in enumerate(
                zip(bars_bottom, bars_height, colores, valores, signos)):
            if i < len(etapas) - 1:
                ax_cascade.bar(x[i], h, bottom=bot, width=bar_w, color=col,
                               alpha=0.8, edgecolor="black", lw=0.8)
                ax_cascade.text(x[i], bot + h + 0.5, f"{sgn}{abs(val):.1f} dBm",
                                ha="center", va="bottom", fontsize=9, fontweight="bold")
            else:
                # P_rx marker line
                ax_cascade.axhline(val, color=col, ls="--", lw=2.5,
                                   label=f"P_rx = {val:.1f} dBm", xmin=0.02, xmax=0.98)
                ax_cascade.text(x[i], val + 0.8, f"P_rx = {val:.1f} dBm",
                                ha="center", fontsize=10, fontweight="bold", color=col)

        ax_cascade.set_xticks(x[:-1])
        ax_cascade.set_xticklabels(etiquetas[:-1], fontsize=9)
        ax_cascade.set_ylabel("Nivel [dBm / dBi / dB]")
        ax_cascade.set_title("Cascada del Presupuesto de Enlace", fontweight="bold")
        ax_cascade.axhline(0, color="gray", lw=0.8, ls=":")
        ax_cascade.grid(True, alpha=0.3, axis="y")

        # ── Tabla resumen (texto) ───────────────────────────────
        ax_text.axis("off")
        lineas = [
            "PRESUPUESTO DE ENLACE — ATENEA",
            "─" * 34,
            f"Frecuencia:         {enlace['fc_ghz']:.1f} GHz (Banda S)",
            f"Distancia:          {enlace['d_km']:,.0f} km",
            f"                    (récord nacional)",
            "",
            "── TRANSMISOR (CubeSat) ──────────",
            f"  P_tx:      {enlace['p_tx_dbm']:+.1f} dBm  ({enlace['p_tx_w']*1000:.0f} mW)",
            f"  G_tx:      {enlace['g_tx_dbi']:+.1f} dBi  (antena de parche)",
            f"  EIRP:      {enlace['eirp_dbm']:+.1f} dBm",
            "",
            "── CANAL ─────────────────────────",
            f"  FSPL:     {enlace['fspl_db']:.1f} dB",
            f"  (señal ÷ {10**(enlace['fspl_db']/10):.2e})",
            "",
            f"── RECEPTOR ({enlace['estacion']}) ──",
            f"  Parábola: ∅ {enlace['diametro_m']:.1f} m",
            f"  G_rx:     {enlace['g_rx_dbi']:+.1f} dBi",
            f"  P_rx:     {enlace['p_rx_dbm']:.1f} dBm",
            f"  ({enlace['p_rx_w']:.2e} W)",
            "",
            "── RUIDO DEL SISTEMA ─────────────",
            f"  T_sys:    {enlace['t_sys_k']:.0f} K",
            f"  N₀:       {enlace['n0_dbm_hz']:.1f} dBm/Hz",
            "",
            "── RESULTADO ─────────────────────",
            f"  Rb:       {enlace['rb_bps']:,} bps",
            f"  10·log(Rb): {enlace['rb_db']:.1f} dB",
            "─" * 34,
            f"  Eb/N₀ REAL = {enlace['ebnodb_real']:.1f} dB",
            f"  (operación con margen amplio)",
        ]
        ax_text.text(0.02, 0.98, "\n".join(lineas),
                     transform=ax_text.transAxes,
                     va="top", ha="left", fontsize=8.5,
                     fontfamily="monospace",
                     bbox=dict(boxstyle="round,pad=0.5", facecolor="#f0f4ff",
                               edgecolor="#aabbdd", lw=1.5))

        fig.suptitle(
            f"ATENEA — Presupuesto de Enlace Real  ·  Eb/N₀ = {enlace['ebnodb_real']:.1f} dB",
            fontsize=13, fontweight="bold")
        self._guardar(fig, "presupuesto_enlace")

    def _p32_ber_bpsk(self, r):
        fig, ax = self._fig(10, 6)
        eb = r["ebnodb_arr"]
        eb_op = self.cfg["lab3"]["ebnodb_constelacion"]
        from scipy.special import erfc

        # Número de bits usados en la simulación (para calcular piso)
        n_bits_bpsk = len(r["ber_bpsk"]) and r.get("_n_bits_bpsk", None)
        # Estimamos n_bits desde el largo de la trama original
        n_bits_est = len(r["ber_bpsk"])  # por si no existe
        # Piso de simulación: si 0 errores → BER < 1/N_bits
        sim_floor = 1.0 / 240200  # BPSK: 240200 bits

        # Curva teórica extendida
        eb_teo = np.linspace(eb[0], eb[-1], 500)
        ber_teo_ext = 0.5 * erfc(np.sqrt(10 ** (eb_teo / 10)))
        ax.semilogy(eb_teo, ber_teo_ext, color="black", lw=2, ls="-", label="Teórica BPSK/QPSK")

        # BPSK simulado
        ber_b = r["ber_bpsk"].copy()
        mask_b = ber_b > (sim_floor * 1.1)
        if any(mask_b):
            ax.semilogy(eb[mask_b], ber_b[mask_b], "o", color=C_TX, ms=6,
                        label="BPSK (simulado)")

        # BPSK Rotada simulado
        ber_br = r["ber_bpsk_rot"].copy()
        mask_br = ber_br > (sim_floor * 1.1)
        if any(mask_br):
            ax.semilogy(eb[mask_br], ber_br[mask_br], "x", color=C_BPSK, ms=6,
                        label="BPSK Rotada 45° (simulado)")

        # Piso de simulación
        ax.axhline(sim_floor, color="gray", ls=":", lw=1.2, alpha=0.7,
                   label=f"Piso simulación (1/{240200} ≈ {sim_floor:.1e})")

        # Punto de operación y límite eliminados a petición.

        ax.set_xlabel("Eb/N₀ [dB]")
        ax.set_ylabel("BER")
        ax.set_ylim(sim_floor / 5, 1.0)
        ax.set_xlim(eb[0], 12.5)
        ax.set_title("Curva BER — BPSK vs BPSK Rotada\n(La rotación no afecta la inmunidad al ruido)")
        ax.legend(fontsize=8, loc="upper right")
        ax.grid(True, alpha=0.3)
        self._guardar(fig, "curva_ber_bpsk_comparativa")

    def _p29_4_isi_temporal_sum(self):
        from lab2_modulacion import crear_filtro_rrc, calcular_isi_db
        
        alpha = self.cfg["lab2"]["alpha"]
        casos = [(2, 2), (8, 4)]
        secuencia = np.array([-1, 1, 1, -1, 1])
        centros_k = [-2, -1, 0, 1, 2]
        colores_ady = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#8c564b"]
        
        fig, axes = plt.subplots(len(casos), 1, figsize=(10, 5 * len(casos)))
        fig.subplots_adjust(hspace=0.4)
        if len(casos) == 1:
            axes = [axes]
            
        for ax, (span, sps) in zip(axes, casos):
            h = crear_filtro_rrc(sps, span, alpha)
            rc = np.convolve(h, h)
            c = len(rc) // 2
            t_base = (np.arange(len(rc)) - c) / sps
            
            t_min = t_base[0] - 2
            t_max = t_base[-1] + 2
            t_sum = np.arange(t_min, t_max + 1/sps, 1/sps)
            suma_ideal = np.zeros_like(t_sum)
            
            for k_val, sym in zip(centros_k, secuencia):
                t_desplazado = t_base + k_val
                pulso = sym * rc
                suma_ideal += np.interp(t_sum, t_desplazado, pulso, left=0, right=0)
            
            ax.plot(t_sum, suma_ideal, color="black", lw=2, label="Suma de todos los símbolos", zorder=3)
            
            for k_val, sym, color in zip(centros_k, secuencia, colores_ady):
                t_desplazado = t_base + k_val
                pulso = sym * rc
                
                if k_val == 0:
                    lbl = "Pulso de Interés (Ideal, k=0)"
                    lw = 2.5
                    alpha_p = 1.0
                    z = 4
                else:
                    lbl = f"Pulso adyacente (k={k_val})"
                    lw = 1.5
                    alpha_p = 0.6
                    z = 2
                    
                ax.plot(t_desplazado, pulso, color=color, lw=lw, label=lbl, alpha=alpha_p, zorder=z, ls="--")
                
            ax.set_title(f"Suma Analítica e Interferencia Intersimbólica (Span={span}, SPS={sps})")
            ax.set_xlabel("Tiempo [Símbolos]")
            ax.set_ylabel("Amplitud")
            ax.set_xlim(-2.5, 2.5)
            ax.grid(True, alpha=0.3)
            ax.legend(loc="upper right", fontsize=8)
            ax.axvline(0, color="red", ls=":", lw=1.5, alpha=0.5)
            
            val_interes = np.interp(0, t_base, secuencia[2] * rc)
            val_sum = np.interp(0, t_sum, suma_ideal)
            ax.plot([0], [val_interes], 'o', color="#2ca02c", markersize=6, zorder=5)
            ax.plot([0], [val_sum], 'o', color="black", markersize=6, zorder=5)
            
            isi_db = calcular_isi_db(sps, span, alpha)
            ax.set_title(f"Suma Analítica e Interferencia Intersimbólica (Span={span}, SPS={sps}) | ISI Residual = {isi_db:.2f} dB", fontweight="bold")
            
            ax.annotate("Muestra (t=0)", xy=(0, val_sum), xytext=(-1.8, val_sum + 0.1),
                        color="black", fontsize=9, fontweight="bold", arrowprops=dict(arrowstyle="->", color="black"))
            
        self._guardar(fig, "33b_isi_temporal_suma")

    def _p29_4b_isi_temporal_sum_rrc(self):
        from lab2_modulacion import crear_filtro_rrc
        
        alpha = self.cfg["lab2"]["alpha"]
        casos = [(2, 2), (8, 4)]
        secuencia = np.array([-1, 1, 1, -1, 1])
        centros_k = [-2, -1, 0, 1, 2]
        colores_ady = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#8c564b"]
        
        fig, axes = plt.subplots(len(casos), 1, figsize=(10, 5 * len(casos)))
        fig.subplots_adjust(hspace=0.4)
        if len(casos) == 1:
            axes = [axes]
            
        for ax, (span, sps) in zip(axes, casos):
            h = crear_filtro_rrc(sps, span, alpha)
            rc = h 
            c = len(rc) // 2
            t_base = (np.arange(len(rc)) - c) / sps
            
            t_min = t_base[0] - 2
            t_max = t_base[-1] + 2
            t_sum = np.arange(t_min, t_max + 1/sps, 1/sps)
            suma_ideal = np.zeros_like(t_sum)
            
            for k_val, sym in zip(centros_k, secuencia):
                t_desplazado = t_base + k_val
                pulso = sym * rc
                suma_ideal += np.interp(t_sum, t_desplazado, pulso, left=0, right=0)
            
            ax.plot(t_sum, suma_ideal, color="black", lw=2, label="Suma de todos los símbolos", zorder=3)
            
            for k_val, sym, color in zip(centros_k, secuencia, colores_ady):
                t_desplazado = t_base + k_val
                pulso = sym * rc
                
                if k_val == 0:
                    lbl = "Pulso de Interés (RRC, k=0)"
                    lw = 2.5
                    alpha_p = 1.0
                    z = 4
                else:
                    lbl = f"Pulso adyacente (k={k_val})"
                    lw = 1.5
                    alpha_p = 0.6
                    z = 2
                    
                ax.plot(t_desplazado, pulso, color=color, lw=lw, label=lbl, alpha=alpha_p, zorder=z, ls="--")
                
            ax.set_xlabel("Tiempo [Símbolos]")
            ax.set_ylabel("Amplitud")
            ax.set_xlim(-2.5, 2.5)
            ax.grid(True, alpha=0.3)
            ax.legend(loc="upper right", fontsize=8)
            ax.axvline(0, color="red", ls=":", lw=1.5, alpha=0.5)
            
            val_interes = np.interp(0, t_base, secuencia[2] * rc)
            val_sum = np.interp(0, t_sum, suma_ideal)
            ax.plot([0], [val_interes], 'o', color="#2ca02c", markersize=6, zorder=5)
            ax.plot([0], [val_sum], 'o', color="black", markersize=6, zorder=5)
            
            ks = np.arange(-span, span + 1)
            idxs = c + ks * sps
            idxs = idxs[(idxs >= 0) & (idxs < len(rc))]
            p = rc[idxs]
            p0_idx = np.argmin(np.abs(idxs - c))
            p0 = p[p0_idx]
            isi_lin = np.max(np.abs(np.delete(p, p0_idx))) / (np.abs(p0) + 1e-30)
            isi_db_mod = 20 * np.log10(isi_lin + 1e-15)
            
            ax.set_title(f"A la salida del Modulador (Solo RRC! Span={span}, SPS={sps}) | ISI Residual = {isi_db_mod:.2f} dB", fontweight="bold")
            
            ax.annotate("Muestra (t=0)", xy=(0, val_sum), xytext=(-1.8, val_sum + 0.1),
                        color="black", fontsize=9, fontweight="bold", arrowprops=dict(arrowstyle="->", color="black"))
            
        self._guardar(fig, "33c_isi_temporal_suma_rrc")

    def _p33_ber_qpsk(self, r):
        fig, ax = self._fig(10, 6)
        eb = r["ebnodb_arr"]
        eb_op = self.cfg["lab3"]["ebnodb_constelacion"] - 10 * np.log10(2)
        from scipy.special import erfc

        # QPSK: 120100 símbolos × 2 bits = 240200 bits
        sim_floor = 1.0 / 240200

        # Curva teórica extendida
        eb_teo = np.linspace(eb[0], eb[-1], 500)
        ber_teo_ext = 0.5 * erfc(np.sqrt(10 ** (eb_teo / 10)))
        ax.semilogy(eb_teo, ber_teo_ext, color="black", lw=2, ls="-", label="Teórica BPSK/QPSK")

        # QPSK simulado
        ber_q = r["ber_qpsk"].copy()
        mask_q = ber_q > (sim_floor * 1.1)
        if any(mask_q):
            ax.semilogy(eb[mask_q], ber_q[mask_q], "s", color=C_QPSK, ms=6,
                        label="QPSK Sobre Ejes (simulado)")

        # QPSK Rotada simulado
        ber_qr = r["ber_qpsk_rot"].copy()
        mask_qr = ber_qr > (sim_floor * 1.1)
        if any(mask_qr):
            ax.semilogy(eb[mask_qr], ber_qr[mask_qr], "+", color=C_RX, ms=6,
                        label="QPSK Rotada 45° (simulado)")

        # Piso de simulación
        ax.axhline(sim_floor, color="gray", ls=":", lw=1.2, alpha=0.7,
                   label=f"Piso simulación (1/{240200} ≈ {sim_floor:.1e})")

        # Punto de operación y límite eliminados a petición.

        ax.set_xlabel("Eb/N₀ [dB]")
        ax.set_ylabel("BER")
        ax.set_ylim(sim_floor / 5, 1.0)
        ax.set_xlim(eb[0], 12.5)
        ax.set_title("Curva BER — QPSK vs QPSK Rotada\n(La rotación no afecta la inmunidad al ruido)")
        ax.legend(fontsize=8, loc="upper right")
        ax.grid(True, alpha=0.3)
        self._guardar(fig, "curva_ber_qpsk_comparativa")

    def _p56_descrambling_visual(self, lab1, lab3):
        """
        Muestra la eficacia del descrambling midiendo el histograma de bits para 15 dB.
        Solo usa cuantización no uniforme unipolar.
        """
        fig, axes = plt.subplots(1, 2, figsize=(11, 6))
        fig.subplots_adjust(top=0.82, wspace=0.3)
        
        # BPSK data is representative (no bit transmission errors at 15 dB)
        bits_scram = lab3["bits_rx_scram_bpsk"]
        bits_desc = lab3["bits_rx_descram_bpsk"]
        
        def cnt(bits):
            return np.sum(bits == 0), np.sum(bits == 1)
            
        s_0, s_1 = cnt(bits_scram)
        d_0, d_1 = cnt(bits_desc)
        
        x = np.arange(2)
        width = 0.4
        
        # Plot 1: Scrambled
        axes[0].bar(x, [s_0, s_1], width, color=C_BPSK)
        axes[0].set_title("Recepción ANTES del Descrambler", fontweight="bold")
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(['Bits "0"', 'Bits "1"'])
        axes[0].set_ylabel("Frecuencia (cantidad)")
        axes[0].grid(axis='y', linestyle='--', alpha=0.5)

        # Plot 2: Descrambled
        axes[1].bar(x, [d_0, d_1], width, color=C_BPSK)
        axes[1].set_title("Recepción DESPUÉS del Descrambler", fontweight="bold")
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(['Bits "0"', 'Bits "1"'])
        axes[1].set_ylabel("Frecuencia (cantidad)")
        axes[1].grid(axis='y', linestyle='--', alpha=0.5)
        
        eb_op = self.cfg["lab3"]["ebnodb_constelacion"]
        fig.suptitle(f"Efecto del Descrambling en Recepción — Eb/N₀ = {eb_op:.1f} dB\n"
                     f"(Solo Cuantización No Uniforme Unipolar)", 
                     fontsize=14, fontweight="bold")
        
        self._guardar(fig, "descrambling_visual")

    def _p57_senal_recuperada_final(self, lab1, bits_rx_descram, eb_op, nombre, mod_title):
        """
        Reconstruye la señal analógica original a partir de los bits recibidos
        en la constelación operando al Eb/N0 indicado, y la muestra temporalmente
        con el mismo span que la imagen 01_senal_temporal_dosimetro.png
        """
        from lab1_fuente import expandir_mu_unipolar
        
        t = lab1["t"]
        senal_orig = lab1["senal_orig"]
        L = self.cfg["lab1"]["num_niveles"]
        mu_optimo_unip = lab1["mu_optimo_unip"]
        
        N_samples = len(senal_orig)
        bits_rx = bits_rx_descram[:N_samples * 8]
        
        idx_rx = np.packbits(bits_rx)
        recon_comp_rx = idx_rx.astype(float) / (L - 1)
        senal_rx = expandir_mu_unipolar(recon_comp_rx, mu_optimo_unip)
        
        fig, ax = self._fig(9, 4)
        ax.plot(t, senal_rx, color=C_RX, lw=0.9, alpha=0.9, ls="-", label="Reconstruida (Receptor D/A)")
        
        ax.set_title(f"Señal del Dosímetro Recuperada en el Receptor — {mod_title} (Eb/N₀ = {eb_op:.1f} dB)")
        ax.set_xlabel("Tiempo (s)")
        ax.set_ylabel("Amplitud Normalizada")
        ax.set_xlim(t[0], t[-1])
        ax.legend()
        
        self._guardar(fig, f"senal_temporal_recuperada_final_{nombre}")

    def _p58_senal_recuperada_comparativa_conjunta(self, lab1, vis_bpsk, vis_qpsk, ebnodb_bpsk, ebnodb_qpsk):
        """
        Reconstruye y compara visualmente la señal temporal recibida para 4 subplots:
        1. BPSK a 4.0 dB (o índice 0)
        2. QPSK a 1.0 dB (o índice 0)
        3. BPSK a 12.6 dB (o índice 2)
        4. QPSK a 9.6 dB (o índice 2)
        """
        from lab1_fuente import expandir_mu_unipolar
        
        t = lab1["t"]
        senal_orig = lab1["senal_orig"]
        L = self.cfg["lab1"]["num_niveles"]
        mu_optimo_unip = lab1["mu_optimo_unip"]
        
        # Obtener los índices correspondientes a 4.0 dB y 12.6 dB en BPSK
        # Si no existen los valores exactos, usamos 0 y 2 por defecto.
        idx_4db = ebnodb_bpsk.index(4.0) if 4.0 in ebnodb_bpsk else 0
        idx_12db = ebnodb_bpsk.index(12.6) if 12.6 in ebnodb_bpsk else 2
        
        eb_b_4 = ebnodb_bpsk[idx_4db]
        eb_q_4 = ebnodb_qpsk[idx_4db]
        eb_b_12 = ebnodb_bpsk[idx_12db]
        eb_q_12 = ebnodb_qpsk[idx_12db]
        
        # Extraer y decodificar señales
        N_samples = len(senal_orig)
        def _get_recon(vis_comp, idx):
            bits = vis_comp[idx]["bits_rx_descram"][:N_samples * 8]
            idx_rx = np.packbits(bits)
            recon_comp_rx = idx_rx.astype(float) / (L - 1)
            return expandir_mu_unipolar(recon_comp_rx, mu_optimo_unip)

        rx_b_4 = _get_recon(vis_bpsk, idx_4db)
        rx_q_4 = _get_recon(vis_qpsk, idx_4db)
        rx_b_12 = _get_recon(vis_bpsk, idx_12db)
        rx_q_12 = _get_recon(vis_qpsk, idx_12db)
        
        fig, axes = plt.subplots(4, 1, figsize=(10, 12), sharex=True)
        fig.subplots_adjust(hspace=0.4)
        
        def _plot_ax(ax, sig, color, title):
            ax.plot(t, sig, color=color, lw=0.9, alpha=0.9)
            ax.set_title(title, fontweight="bold")
            ax.set_ylabel("Amplitud Norm.")
            ax.grid(True, alpha=0.3)

        _plot_ax(axes[0], rx_b_4, C_TX, f"BPSK — Ruido Severo (Eb/N₀ = {eb_b_4:.1f} dB)")
        _plot_ax(axes[1], rx_q_4, C_QPSK, f"QPSK — Ruido Severo (Eb/N₀ = {eb_q_4:.1f} dB)")
        _plot_ax(axes[2], rx_b_12, C_TX, f"BPSK — Operación Nominal (Eb/N₀ = {eb_b_12:.1f} dB)")
        _plot_ax(axes[3], rx_q_12, C_QPSK, f"QPSK — Operación Nominal (Eb/N₀ = {eb_q_12:.1f} dB)")
        
        axes[3].set_xlabel("Tiempo (s)")
        axes[3].set_xlim(t[0], t[-1])
        
        fig.suptitle("Impacto del Canal AWGN en la Reconstrucción Analógica: BPSK vs QPSK", fontsize=14, fontweight="bold")
        self._guardar(fig, "senal_recuperada_comparativa_conjunta")

    def _p60_resumen_operativo_shannon(self):
        """
        Gráfica analítica final que muestra:
        1. El movimiento sobre la curva BER teórica (pérdida de 3 dB en Eb/No).
        2. El salto en el plano de eficiencia de Shannon (R/W se duplica, Eb/No cae).
        """
        from scipy.special import erfc
        
        # Parámetros operativos indicados por el usuario
        eb_bpsk = 9.6  # dB
        eb_qpsk = 9.6  # dB
        
        # Eficiencias espectrales prácticas M-PSK con RRC (alpha=0.5)
        rw_bpsk_ideal = 0.66 # BPSK
        rw_qpsk_ideal = 1.33 # QPSK

        fig, (ax_ber, ax_sh) = plt.subplots(1, 2, figsize=(14, 6))
        fig.subplots_adjust(wspace=0.25)
        
        # --- SUBPLOT 1: Curva BER Teórica ---
        eb_arr = np.linspace(0, 14, 200)
        ber_teo = 0.5 * erfc(np.sqrt(10 ** (eb_arr / 10)))
        
        ax_ber.semilogy(eb_arr, ber_teo, color='black', lw=2, label=r'Teórica $P_b = Q(\sqrt{2E_b/N_0})$')
        
        # Puntos
        ber_b = 0.5 * erfc(np.sqrt(10 ** (eb_bpsk / 10)))
        ber_q = 0.5 * erfc(np.sqrt(10 ** (eb_qpsk / 10)))
        
        if eb_bpsk == eb_qpsk:
            ax_ber.plot(eb_bpsk, ber_b, 'D', color="purple", markersize=10, label=f'BPSK y QPSK ({eb_bpsk:.1f} dB)')
            ax_ber.text(eb_bpsk, ber_b * 3, "BPSK y QPSK coinciden\n(Mismo desempeño BER)", 
                        color="purple", fontsize=10, ha="center", va="bottom", fontweight="bold")
        else:
            ax_ber.plot(eb_bpsk, ber_b, 'o', color=C_TX, markersize=10, label=f'BPSK ({eb_bpsk:.1f} dB)')
            ax_ber.plot(eb_qpsk, ber_q, 's', color=C_QPSK, markersize=10, label=f'QPSK ({eb_qpsk:.1f} dB)')
            
            # Flecha indicando transición
            ax_ber.annotate(
                "", xy=(eb_qpsk, ber_q), xytext=(eb_bpsk, ber_b),
                arrowprops=dict(arrowstyle="->", color="red", lw=2, ls="dashed", connectionstyle="arc3,rad=0.2")
            )
            ax_ber.text((eb_bpsk + eb_qpsk)/2, ber_q * 5, "-3 dB en $E_b/N_0$\n(Deterioro de BER)", 
                        color="red", fontsize=10, ha="center", va="bottom", fontweight="bold")
        
        ax_ber.set_title("Transición Operativa sobre Curva BER", fontweight="bold")
        ax_ber.set_xlabel("$E_b/N_0$ [dB]")
        ax_ber.set_ylabel("Probabilidad de Error (BER)")
        ax_ber.set_xlim(0, 14)
        ax_ber.set_ylim(1e-7, 1e-1)
        ax_ber.grid(True, which="both", ls="--", alpha=0.5)
        ax_ber.legend(loc="lower left")
        
        # --- SUBPLOT 2: Plano de Shannon ---
        rw_arr = np.logspace(np.log10(0.25), np.log10(16), 400)
        # Shannon Limit: Eb/No = (2^(R/W) - 1) / (R/W)
        ebno_shannon_lin = (2**rw_arr - 1) / rw_arr
        ebno_shannon_db = 10 * np.log10(ebno_shannon_lin)
        
        # Región inalcanzable
        ax_sh.fill_betweenx(rw_arr, -10, ebno_shannon_db, color="lightgray", alpha=0.7, label="Región Inalcanzable ($R > C$)")
        
        ax_sh.plot(ebno_shannon_db, rw_arr, 'k-', lw=2, label="Capacity Boundary ($R=C$)")
        ax_sh.axvline(-1.59, color="k", ls=":", alpha=0.6, label="Shannon Limit (-1.59 dB)")
        
        # Puntos Teóricos en Plano de Eficiencia
        ax_sh.plot(eb_bpsk, rw_bpsk_ideal, 'o', color=C_TX, markersize=10, label=f'BPSK ($R/W={rw_bpsk_ideal:.2f}$, Eb/N0={eb_bpsk:.1f}dB)')
        ax_sh.plot(eb_qpsk, rw_qpsk_ideal, 's', color=C_QPSK, markersize=10, label=f'QPSK ($R/W={rw_qpsk_ideal:.2f}$, Eb/N0={eb_qpsk:.1f}dB)')
        
        # Anotaciones de BER (estrictamente arriba a la izquierda para no tapar)
        ax_sh.annotate(f"$P_B = {ber_b:.1e}$", xy=(eb_bpsk, rw_bpsk_ideal), xytext=(-15, -15 if eb_bpsk==eb_qpsk else 15),
                       textcoords="offset points", color=C_TX, fontweight="bold", fontsize=10, ha="right")
        ax_sh.annotate(f"$P_B = {ber_q:.1e}$", xy=(eb_qpsk, rw_qpsk_ideal), xytext=(-15, 15),
                       textcoords="offset points", color=C_QPSK, fontweight="bold", fontsize=10, ha="right")
                       
        # Flecha indicando transición
        if eb_bpsk == eb_qpsk:
            ax_sh.annotate(
                "", xy=(eb_qpsk, rw_qpsk_ideal), xytext=(eb_bpsk, rw_bpsk_ideal),
                arrowprops=dict(arrowstyle="->", color="blue", lw=2, ls="dashed", connectionstyle="arc3,rad=0.0")
            )
            ax_sh.text(eb_bpsk + 0.5, (rw_bpsk_ideal + rw_qpsk_ideal)/2, 
                       "Eficiencia Espectral x2\n(Misma Eficiencia Energética)", 
                       color="blue", fontsize=10, ha="left", va="center", fontweight="bold")
        else:
            ax_sh.annotate(
                "", xy=(eb_qpsk, rw_qpsk_ideal), xytext=(eb_bpsk, rw_bpsk_ideal),
                arrowprops=dict(arrowstyle="->", color="blue", lw=2, ls="dashed", connectionstyle="arc3,rad=-0.1")
            )
            ax_sh.text(eb_bpsk + 0.5, (rw_bpsk_ideal + rw_qpsk_ideal)/2, 
                       "Eficiencia Espectral x2\n(A costa de Eb/No)", 
                       color="blue", fontsize=10, ha="left", va="center", fontweight="bold")
        
        ax_sh.set_yscale('log', base=2)
        ax_sh.set_yticks([0.5, 1, 2, 4, 8, 16])
        ax_sh.set_yticklabels(["1/2", "1", "2", "4", "8", "16"])
        
        ax_sh.set_title("Bandwidth-Efficiency Plane", fontweight="bold")
        ax_sh.set_xlabel("$E_b/N_0$ [dB]")
        ax_sh.set_ylabel("$R/W$ [bits/s/Hz]")
        ax_sh.set_xlim(-5, 20)
        ax_sh.set_ylim(0.5, 16)
        
        # Lineas de grilla personalizadas como el libro
        ax_sh.axhline(1, color='black', lw=0.8)
        ax_sh.axvline(0, color='black', lw=0.8)
        
        ax_sh.grid(True, which="major", ls="--", alpha=0.5)
        ax_sh.legend(loc="upper left", fontsize=9)
        
        fig.suptitle("Análisis Analítico Final: Trade-off BPSK vs QPSK", fontsize=16, fontweight="bold")
        self._guardar(fig, "resumen_operativo_shannon")

    # ==========================================================
    # RESUMEN FINAL
    # ==========================================================

    def mostrar(self):
        """Imprime resumen de archivos guardados."""
        print(f"\n{'='*58}")
        print(f"  {len(self._rutas)} gráficas guardadas en:")
        print(f"  {self.carpeta.resolve()}")
        print(f"{'='*58}\n")

    def generar_analisis(self, lab1, lab2_bpsk, lab2_bpsk_rot, lab2_qpsk, lab2_qpsk_rot, lab3):
        """Genera el archivo analisis_parametros.txt en la carpeta de resultados."""
        from lab2_modulacion import barrido_isi
        isi_dict, _, _ = barrido_isi(self.cfg["lab2"])
        sps_op  = self.cfg["lab2"]["sps"]
        span_op = self.cfg["lab2"]["filter_len_simbolos"]
        isi_op  = isi_dict.get((sps_op, span_op), float("nan"))
        mu_opt   = lab1["mu_optimo"]
        mu_opt_unip = lab1.get("mu_optimo_unip", mu_opt)
        mse_opt  = lab1["mse_vals"][np.argmin(lab1["mse_vals"])]
        sqnr_opt = lab1["sqnr_vals"][np.argmax(lab1["sqnr_vals"])]
        mse_uni   = lab1["mse_uni"]
        sqnr_uni  = lab1["sqnr_uni"]
        mse_nuni  = lab1["mse_nuni"]
        sqnr_nuni = lab1["sqnr_nuni"]
        mse_unip  = lab1.get("mse_unip",  float("nan"))
        sqnr_unip = lab1.get("sqnr_unip", float("nan"))
        
        # 7 bit unipolar metrics
        if "L_vals" in lab1 and 128 in lab1["L_vals"]:
            idx_128 = lab1["L_vals"].index(128)
            sqnr_unip_7b = lab1["sqnr_unip_L"][idx_128]
            mse_unip_7b  = lab1["mse_unip_L"][idx_128]
        else:
            sqnr_unip_7b = float("nan")
            mse_unip_7b = float("nan")
        # ganancias relativas al esquema UNIFORME (caso base)
        g_sqnr_nuni = sqnr_nuni - sqnr_uni
        g_sqnr_unip = sqnr_unip - sqnr_uni
        g_mse_nuni  = mse_uni / mse_nuni  if mse_nuni  > 0 else float("inf")
        g_mse_unip  = mse_uni / mse_unip  if mse_unip  > 0 else float("inf")
        # ganancia incremental unipolar sobre bipolar
        g_sqnr_incr = sqnr_unip - sqnr_nuni
        g_mse_incr  = mse_nuni  / mse_unip if mse_unip  > 0 else float("inf")
        alpha   = lab2_qpsk["alpha"]
        isi_thr = self.cfg["lab2"]["isi_umbral_db"]
        c1      = self.cfg["lab1"]
        dur     = c1["duracion_s"]
        fs_s    = c1["fs_sensor"]
        N_muestras = int(fs_s * dur)

        txt = f"""
═══════════════════════════════════════════════════════
  ANÁLISIS DE PARÁMETROS — PROYECTO ATENEA
  Capa Física de Telemetría de Espacio Profundo
  Generado: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
═══════════════════════════════════════════════════════

┌─ LAB 1: Acondicionamiento de la Fuente ─────────────
│
│  SEÑAL DEL DOSÍMETRO:
│    fs = {int(fs_s)} Hz, duración = {dur} s → N = {N_muestras} muestras
│    Modelo: ruido gaussiano (σ={c1['ruido_gaussiano_sigma']}) + impactos Poisson
│    (λ={c1['poisson_tasa']}/s, amplitud exponencial, decaimiento τ={c1['decaimiento_tau_s']} s)
│
│  COMPRESIÓN LEY-μ (barrido μ = {c1['mu_min']}…{c1['mu_max']}):
│    μ óptimo    = {mu_opt:.0f}   (minimiza MSE, maximiza SQNR)
│    MSE mínimo  = {mse_opt:.4e}
│    SQNR máx.   = {sqnr_opt:.2f} dB
│
│    INTERPRETACIÓN:
│    La señal del dosímetro tiene distribución muy asimétrica
│    (fondo casi nulo con impactos esporádicos de alta amplitud).
│    El barrido muestra que μ≈{mu_opt:.0f} minimiza el ECM: comprime
│    suficientemente el fondo sin distorsionar los picos.
│    A diferencia de voz (ITU-T G.711 fija μ=255), el valor
│    óptimo depende de la estadística particular de la señal.
│
│  CUANTIZACIÓN — COMPARATIVA 3 ESQUEMAS (L={c1['num_niveles']}, 8 bits — FIJO):
│
│  Los 3 esquemas se evalúan con el mismo L={c1['num_niveles']}:
│
│  ┌──────────────────────────────┬────────────────┬──────────────┬──────────────┐
│  │ Esquema                      │   MSE          │  SQNR        │  vs Uniforme │
│  ├──────────────────────────────┼────────────────┼──────────────┼──────────────┤
│  │ [1] Uniforme                 │ {mse_uni:.4e}  │ {sqnr_uni:.2f} dB  │ (base)       │
│  │ [2] No Unif. Bipolar (μ={mu_opt:.0f}) │ {mse_nuni:.4e}  │ {sqnr_nuni:.2f} dB  │ +{g_sqnr_nuni:.2f} dB    │
│  │ [3] No Unif. Unipolar (μ={mu_opt_unip:.0f})│ {mse_unip:.4e}  │ {sqnr_unip:.2f} dB  │ +{g_sqnr_unip:.2f} dB    │
│  ├──────────────────────────────┼────────────────┼──────────────┼──────────────┤
│  │ Mejora [2] sobre [1]         │ ×{g_mse_nuni:.1f} menor   │ +{g_sqnr_nuni:.2f} dB  │ ~{g_sqnr_nuni/6.02:.1f} bit(s) ef. │
│  │ Mejora [3] sobre [2]         │ ×{g_mse_incr:.1f} menor   │ +{g_sqnr_incr:.2f} dB  │ ~{g_sqnr_incr/6.02:.1f} bit(s) ef. │
│  │ Mejora [3] sobre [1]         │ ×{g_mse_unip:.1f} menor   │ +{g_sqnr_unip:.2f} dB  │ ~{g_sqnr_unip/6.02:.1f} bit(s) ef. │
│  └──────────────────────────────┴────────────────┴──────────────┴──────────────┘
│
│  COMPARATIVA: UNIPOLAR 7 BITS vs BIPOLAR 8 BITS
│  Si utilizamos L=128 (7 bits) en el Unipolar, logramos SQNR = {sqnr_unip_7b:.2f} dB.
│  Esto significa que Unipolar a 7 bits es {(sqnr_unip_7b - sqnr_nuni):+.2f} dB relativo al Bipolar a 8 bits ({sqnr_nuni:.2f} dB).
│  ¡Es posible lograr una calidad ligeramente superior ahorrando 1 bit entero por muestra!
│  Este ahorro del 12.5% reduce directamente la tasa Rb de Tx y Rx, permitiendo
│  mayor robustez en la modulación/canal operando en menor Tasa de Símbolos.
│
│  ANÁLISIS POR ESQUEMA:
│
│  [1] UNIFORME — caso base de referencia:
│    Divide [-1,1] en {c1['num_niveles']} niveles equiespaciados (paso q={2/c1['num_niveles']:.5f}).
│    Para señal de dosímetro (concentrada en [0,1]) desperdicia ~{c1['num_niveles']//2}
│    niveles en [-1,0) y sobre-cuantiza la región de alta densidad.
│
│  [2] NO UNIFORME BIPOLAR — error de diseño documentado:
│    Aplica Ley-μ (μ={mu_opt:.0f}) en rango bipolar [-1,1].
│    La compresión logarítmica concentra niveles cerca de 0, mejorando
│    la representación del fondo gaussiano. Sin embargo, al operar en
│    rango bipolar sobre una señal positiva, ~{c1['num_niveles']//2} niveles
│    negativos permanecen desaprovechados. Ganancia real vs [1]: +{g_sqnr_nuni:.2f} dB.
│
│  [3] NO UNIFORME UNIPOLAR — diseño óptimo para esta señal:
│    Aplica Ley-μ en rango [0,1]: y = ln(1+μx)/ln(1+μ) (μ={mu_opt_unip:.0f}).
│    Los {c1['num_niveles']} niveles quedan distribuidos TODOS en la región
│    de la señal [0,1], con paso efectivo q={1/c1['num_niveles']:.5f} (×2 fino
│    respecto al bipolar en la misma región). Esta corrección aporta
│    +{g_sqnr_incr:.2f} dB adicionales sobre el bipolar sin costo extra de bits.
│    Es el esquema seleccionado para la trama de telemetría.
│
│  SCRAMBLING PRBS-7 (x^7+x^6+1, semilla={c1['prbs_semilla']}):
│    Antes del scrambler: P(0)≈{1-float(np.mean(lab1['trama'])):.3f}, P(1)≈{float(np.mean(lab1['trama'])):.3f}
│    Después del scrambler: P(0)≈{1-float(np.mean(lab1['trama_scrambled'])):.3f}, P(1)≈{float(np.mean(lab1['trama_scrambled'])):.3f}
│    El scrambler aproxima la distribución a 50/50 (H→1 bit/símbolo).
│
└─────────────────────────────────────────────────────

┌─ LAB 2: Modulación y Conformación ──────────────────
│
│  MODULACIONES COMPARADAS:
│    BPSK (k=1): Rb = {int(lab2_bpsk['Rb'])} bps, Rs = {int(lab2_bpsk['Rs'])} síms/s, BW = {lab2_bpsk['BW']/1e3:.1f} kHz
│    QPSK (k=2): Rb = {int(lab2_qpsk['Rb'])} bps, Rs = {int(lab2_qpsk['Rs'])} síms/s, BW = {lab2_qpsk['BW']/1e3:.1f} kHz
│    (mismo Rb, distinto Rs → QPSK usa la mitad del ancho de banda)
│
│  TASA DE SÍMBOLO:
│    Rs = Rb / k → BPSK: {int(lab2_bpsk['Rb'])}/1 = {int(lab2_bpsk['Rs'])} síms/s
│                → QPSK: {int(lab2_qpsk['Rb'])}/2 = {int(lab2_qpsk['Rs'])} síms/s
│
│  FILTRO RRC — ROLL-OFF α = {alpha}  (FIJO por enunciado):
│    BW = Rs·(1+α)
│      BPSK: {int(lab2_bpsk['Rs'])}·{1+alpha} = {lab2_bpsk['BW']:.0f} Hz = {lab2_bpsk['BW']/1e3:.1f} kHz
│      QPSK: {int(lab2_qpsk['Rs'])}·{1+alpha} = {lab2_qpsk['BW']:.0f} Hz = {lab2_qpsk['BW']/1e3:.1f} kHz
│    El barrido de α muestra el trade-off:
│      α bajo  → menor BW pero mayor sensibilidad al jitter.
│      α alto  → BW mayor pero pulso más robusto al timing.
│    α=0.5 es un compromiso óptimo para este sistema.
│
│  FACTOR SPS y SPAN — Barrido ISI (umbral {isi_thr} dB):
│    sps={sps_op}, span={span_op} → ISI residual ≈ {isi_op:.1f} dB
│    Cumple el criterio (ISI < {isi_thr} dB, equivalente a <10⁻³ lineal).
│    El barrido muestra que sps=4 ya cumple con span=8; sps=8 es
│    más conservador y fue fijado así por el enunciado.
│    (Longitud del filtro: Ntaps = sps·span+1 = {sps_op*span_op+1} coeficientes)
│
│  fs_tx = Rs · sps → BPSK: {int(lab2_bpsk['fs_tx'])} Hz | QPSK: {int(lab2_qpsk['fs_tx'])} Hz
│
└─────────────────────────────────────────────────────

┌─ LAB 3: Canal y Recepción Óptima ───────────────────
│
│  CANAL AWGN — Barrido Eb/N0: {self.cfg['lab3']['ebnodb_min']}…{self.cfg['lab3']['ebnodb_max']} dB
│  Filtro acoplado: mismo RRC → RC completo (ISI=0 en instantes óptimos)
│  Decisión: mínima distancia euclidiana (Hard Decision ML)
│
│  COMPARACIÓN BPSK vs QPSK:
│    - BER teórica: IDÉNTICA para ambas = (1/2)·erfc(√(Eb/N0))
│      → Misma robustez energética por bit.
│    - DIFERENCIA CLAVE: eficiencia espectral.
│      BPSK: η = 1 bit/s/Hz  →  BW = {lab2_bpsk['BW']/1e3:.1f} kHz para {int(lab2_bpsk['Rb'])} bps
│      QPSK: η = 2 bits/s/Hz →  BW = {lab2_qpsk['BW']/1e3:.1f} kHz para {int(lab2_qpsk['Rb'])} bps
│      QPSK logra los mismos {int(lab2_qpsk['Rb'])} bps en la mitad del ancho de banda.
│    - Elección para Atenea: QPSK es óptima dado que el canal
│      de {lab2_qpsk['BW']/1e3:.1f} kHz soporta los {int(lab2_qpsk['Rb'])} bps requeridos.
│      Con BPSK se necesitaría {lab2_bpsk['BW']/1e3:.1f} kHz para la misma tasa.
│
└─────────────────────────────────────────────────────

┌─ PRESUPUESTO DE ENLACE REAL — ATENEA ───────────────
│
│  Récord nacional: distancia = {lab3['enlace']['d_km']:,.0f} km
│  (2× altitud geoestacionaria, espacio profundo)
│
│  TRANSMISOR (CubeSat ATENEA):
│    P_tx = {lab3['enlace']['p_tx_dbm']:.1f} dBm  ({lab3['enlace']['p_tx_w']*1000:.0f} mW — estándar conservador)
│    G_tx = {lab3['enlace']['g_tx_dbi']:.1f} dBi  (antena de parche, Banda S)
│    EIRP = P_tx + G_tx = {lab3['enlace']['eirp_dbm']:.1f} dBm
│
│  CANAL (espacio libre):
│    f    = {lab3['enlace']['fc_ghz']:.1f} GHz (Banda S)
│    FSPL = 32.44 + 20·log₁₀({lab3['enlace']['fc_ghz']*1e3:.0f} MHz)
│           + 20·log₁₀({lab3['enlace']['d_km']:,.0f} km)
│         = {lab3['enlace']['fspl_db']:.2f} dB
│    (señal atenuada ×{10**(lab3['enlace']['fspl_db']/10):.2e})
│
│  RECEPTOR ({lab3['enlace']['estacion']}):
│    Parábola ∅ = {lab3['enlace']['diametro_m']:.1f} m
│    G_rx = {lab3['enlace']['g_rx_dbi']:.1f} dBi
│    P_rx = EIRP − FSPL + G_rx
│         = {lab3['enlace']['eirp_dbm']:.1f} − {lab3['enlace']['fspl_db']:.2f} + {lab3['enlace']['g_rx_dbi']:.1f}
│         = {lab3['enlace']['p_rx_dbm']:.2f} dBm  ({lab3['enlace']['p_rx_w']:.2e} W)
│
│  RUIDO DEL SISTEMA:
│    T_sys = {lab3['enlace']['t_sys_k']:.0f} K (amplificador criogénico LNA)
│    N₀    = k·T_sys = {lab3['enlace']['n0_dbm_hz']:.2f} dBm/Hz
│
│  Eb/N₀ REAL:
│    Eb/N₀ = P_rx − 10·log₁₀(Rb) − N₀
│           = {lab3['enlace']['p_rx_dbm']:.2f} − {lab3['enlace']['rb_db']:.2f} − ({lab3['enlace']['n0_dbm_hz']:.2f})
│           = {lab3['enlace']['ebnodb_real']:.2f} dB
│
│  ► La simulación (0…{self.cfg['lab3']['ebnodb_max']} dB) cubre el peor caso.
│    En la misión real: Eb/N₀ ≈ {lab3['enlace']['ebnodb_real']:.1f} dB → BER ≈ 0 (comunicación confiable).
│
└─────────────────────────────────────────────────────

 DECISIONES FIJAS (parámetros del enunciado):
  fs_sensor={int(fs_s)} Hz, duracion={dur}s, L={c1['num_niveles']}, sps={sps_op}, α={alpha},
  Rb={int(lab2_qpsk['Rb'])} bps, Eb/N0 ∈ [{self.cfg['lab3']['ebnodb_min']},{self.cfg['lab3']['ebnodb_max']}] dB.
 DECISIONES POR BARRIDO (determinadas automáticamente):
  μ óptimo, confirmación de ISI para (sps, span) elegidos.
 PARÁMETROS DE ENLACE (misión real):
  f={lab3['enlace']['fc_ghz']:.1f} GHz, d={lab3['enlace']['d_km']:,.0f} km, P_tx={lab3['enlace']['p_tx_dbm']:.0f} dBm,
  G_tx={lab3['enlace']['g_tx_dbi']:.0f} dBi, G_rx={lab3['enlace']['g_rx_dbi']:.0f} dBi, T_sys={lab3['enlace']['t_sys_k']:.0f} K
  → Eb/N₀ = {lab3['enlace']['ebnodb_real']:.1f} dB (punto de operación real).
═══════════════════════════════════════════════════════
"""
        ruta = self.carpeta / "analisis_parametros.txt"
        with open(ruta, "w", encoding="utf-8") as f:
            f.write(txt)
        print(f"  [txt] analisis_parametros.txt\n")
        print(txt)
        return ruta


# ── Helper para usar fuera de la clase ───────────────────────
def calcular_isi_db_ext(sps, span, alpha):
    from lab2_modulacion import calcular_isi_db
    return calcular_isi_db(sps, span, alpha)
