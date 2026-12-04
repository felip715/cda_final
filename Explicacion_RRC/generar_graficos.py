import numpy as np
import matplotlib.pyplot as plt
import os
from datetime import datetime
import matplotlib as mpl

# Configuración de estilo similar a la imagen de referencia
mpl.rcParams['figure.facecolor'] = 'white'
mpl.rcParams['axes.facecolor'] = 'white'
mpl.rcParams['axes.grid'] = True
mpl.rcParams['grid.color'] = '#EEEEEE' 
mpl.rcParams['grid.linestyle'] = '--'
mpl.rcParams['grid.alpha'] = 0.8
mpl.rcParams['axes.titlesize'] = 14
mpl.rcParams['axes.labelsize'] = 12
mpl.rcParams['xtick.labelsize'] = 11
mpl.rcParams['ytick.labelsize'] = 11
mpl.rcParams['lines.linewidth'] = 2.5

# Directorio de resultados con fecha de ejecución
timestamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
base_results_dir = 'resultados'
results_dir = os.path.join(base_results_dir, timestamp)
os.makedirs(results_dir, exist_ok=True)
print(f"Carpeta de resultados creada: {results_dir}")

# --- PARÁMETROS GLOBALES ---
T0 = 1.0       # Duración del símbolo / Ts
A = 1.0        # Amplitud
fs = 200.0     # Frecuencia de muestreo
N = 8192 * 2   # Número de puntos para alta resolución
t = np.arange(-N/2, N/2) / fs

# =============================================================================
# IMAGEN 1: Explicación Pulso Cuadrado y Limitación de Banda
# =============================================================================
def generar_imagen_1():
    pulse1 = np.where((t >= -T0/2) & (t < T0/2), A, 0.0)

    frequencies = np.fft.fftfreq(N, 1/fs)
    frequencies_shifted = np.fft.fftshift(frequencies)
    spectrum = np.fft.fft(pulse1)
    spectrum_shifted = np.fft.fftshift(spectrum)
    
    real_spectrum_plot = A * T0 * np.sinc(frequencies_shifted * T0)

    cutoff = 1 / T0

    truncated_spectrum_shifted = np.copy(spectrum_shifted)
    truncated_spectrum_shifted[np.abs(frequencies_shifted) > cutoff] = 0

    truncated_real_spectrum_plot = np.copy(real_spectrum_plot)
    truncated_real_spectrum_plot[np.abs(frequencies_shifted) > cutoff] = 0

    truncated_spectrum = np.fft.ifftshift(truncated_spectrum_shifted)
    filtered_pulse1 = np.real(np.fft.ifft(truncated_spectrum))

    pulse2 = np.where((t >= T0 - T0/2) & (t < T0 + T0/2), A, 0.0)
    spectrum2 = np.fft.fft(pulse2)
    spectrum2_shifted = np.fft.fftshift(spectrum2)
    truncated_spectrum2_shifted = np.copy(spectrum2_shifted)
    truncated_spectrum2_shifted[np.abs(frequencies_shifted) > cutoff] = 0
    filtered_pulse2 = np.real(np.fft.ifft(np.fft.ifftshift(truncated_spectrum2_shifted)))

    fig, axs = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('1. Análisis de Pulso Cuadrado y Limitación de Banda', fontsize=18, fontweight='bold', y=0.96)

    color_time = 'tab:blue'
    color_freq = 'tab:orange'

    axs[0, 0].plot(t, pulse1, color=color_time)
    axs[0, 0].axhline(0, color='black', linewidth=1, alpha=0.5)
    axs[0, 0].set_title('Dominio Temporal - Pulso Cuadrado')
    axs[0, 0].set_xlabel('Tiempo [Ts]')
    axs[0, 0].set_ylabel('Amplitud')
    axs[0, 0].set_xlim(-2*T0, 3*T0)
    axs[0, 0].set_ylim(-0.2, A + 0.2)

    axs[0, 1].plot(frequencies_shifted, real_spectrum_plot, color=color_freq)
    axs[0, 1].axhline(0, color='black', linewidth=1, alpha=0.5)
    axs[0, 1].axvline(x=cutoff, color='k', linestyle='--', linewidth=1.5, alpha=0.5, label='Límite por Convenio')
    axs[0, 1].axvline(x=-cutoff, color='k', linestyle='--', linewidth=1.5, alpha=0.5)
    axs[0, 1].set_title('Dominio Espectral - Sinc (Teórico)')
    axs[0, 1].set_xlabel('Frecuencia [1/Ts]')
    axs[0, 1].set_ylabel('Amplitud Espectral')
    axs[0, 1].set_xlim(-4/T0, 4/T0)
    axs[0, 1].legend(loc='upper right')

    axs[1, 0].plot(t, filtered_pulse1, color=color_time, label='Pulso 1 Limitado (Sinc)')
    axs[1, 0].plot(t, filtered_pulse2, color='tab:green', linestyle='--', label='Pulso 2 Limitado')
    axs[1, 0].plot(t, filtered_pulse1 + filtered_pulse2, color='k', linewidth=2, alpha=0.6, label='Señal Suma (ISI)')
    axs[1, 0].axhline(0, color='black', linewidth=1, alpha=0.5)
    t_samp1, t_samp2 = 0, T0
    axs[1, 0].plot(t_samp1, np.interp(t_samp1, t, filtered_pulse1), 'ro', markersize=8)
    axs[1, 0].plot(t_samp2, np.interp(t_samp2, t, filtered_pulse2), 'ro', markersize=8, label='Instantes de Muestreo')
    axs[1, 0].set_title('Dominio Temporal - Efecto de Interferencia (ISI)')
    axs[1, 0].set_xlabel('Tiempo [Ts]')
    axs[1, 0].set_ylabel('Amplitud')
    axs[1, 0].set_xlim(-2*T0, 3*T0)
    axs[1, 0].legend(loc='upper right')

    axs[1, 1].plot(frequencies_shifted, truncated_real_spectrum_plot, color=color_freq)
    axs[1, 1].axhline(0, color='black', linewidth=1, alpha=0.5)
    axs[1, 1].set_title('Dominio Espectral - Lóbulo Principal')
    axs[1, 1].set_xlabel('Frecuencia [1/Ts]')
    axs[1, 1].set_ylabel('Amplitud Espectral')
    axs[1, 1].set_xlim(-4/T0, 4/T0)

    plt.tight_layout(rect=[0, 0.03, 1, 0.93])
    output_path = os.path.join(results_dir, '01_pulso_cuadrado_isi.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Imagen 1 guardada: {output_path}")
    plt.close()

# =============================================================================
# IMAGEN 2: Pulsos de Nyquist (Coseno Alzado) y condición de ISI nulo
# =============================================================================
def rc_pulse_time(t, Ts, alpha):
    """ Función teórica del pulso Coseno Alzado en el tiempo """
    t_safe = np.where(np.abs(1 - (2*alpha*t/Ts)**2) < 1e-10, t + 1e-8, t)
    sinc_part = np.sinc(t_safe / Ts)
    cos_part = np.cos(np.pi * alpha * t_safe / Ts)
    den = 1 - (2 * alpha * t_safe / Ts)**2
    return sinc_part * cos_part / den

def rc_pulse_freq(f, Ts, alpha):
    """ Función teórica del pulso Coseno Alzado en frecuencia """
    f_abs = np.abs(f)
    H = np.zeros_like(f)
    
    if alpha == 0:
        H[f_abs <= 1/(2*Ts)] = Ts
        return H
        
    f1 = (1 - alpha) / (2 * Ts)
    f2 = (1 + alpha) / (2 * Ts)
    
    idx1 = f_abs <= f1
    H[idx1] = Ts
    
    idx2 = (f_abs > f1) & (f_abs <= f2)
    H[idx2] = (Ts / 2) * (1 + np.cos((np.pi * Ts / alpha) * (f_abs[idx2] - f1)))
    
    return H

def generar_imagen_2():
    t_plot = np.linspace(-3*T0, 3*T0, 1000)
    f_plot = np.linspace(-1.5/T0, 1.5/T0, 1000)
    
    pulse_r0 = rc_pulse_time(t_plot, T0, 0.0) # Sinc puro (alpha=0)
    pulse_r05 = rc_pulse_time(t_plot, T0, 0.5) # alpha=0.5
    pulse_r1 = rc_pulse_time(t_plot, T0, 1.0) # Coseno alzado (alpha=1)
    
    # Un pulso vecino desplazado en Ts
    pulse_vecino_r1 = rc_pulse_time(t_plot - T0, T0, 1.0) 

    spec_r0 = rc_pulse_freq(f_plot, T0, 0.0)
    spec_r05 = rc_pulse_freq(f_plot, T0, 0.5)
    spec_r1 = rc_pulse_freq(f_plot, T0, 1.0)

    fig, axs = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle('2. Pulsos de Nyquist (Coseno Alzado): Banda Limitada con ISI Nulo', fontsize=18, fontweight='bold', y=1.02)

    # --- Subplot Izquierdo: Dominio Temporal ---
    axs[0].plot(t_plot, pulse_r0, color='tab:blue', alpha=0.6, label=r'$r=0$ (Sinc, $\alpha=0$)')
    axs[0].plot(t_plot, pulse_r05, color='tab:orange', linewidth=2.5, linestyle='--', label=r'$r=0.5$ ($\alpha=0.5$)')
    axs[0].plot(t_plot, pulse_r1, color='tab:green', linewidth=3, label=r'$r=1$ (Coseno Alzado, $\alpha=1$)')
    axs[0].plot(t_plot, pulse_vecino_r1, color='k', linewidth=1.5, alpha=0.7, label=r'Pulso Vecino en $T_s$ ($r=1$)')
    
    # Ejes principales como en el dibujo a mano
    axs[0].axhline(0, color='black', linewidth=1.2)
    axs[0].axvline(0, color='black', linewidth=1.2)
    
    # Marcador de cruce por cero en Ts
    axs[0].plot(T0, 0, 'ko', markersize=8)
    axs[0].annotate('Cruce por cero\n(ISI=0 en $T_s$)', xy=(T0, 0), xytext=(T0+0.3, 0.3),
                    arrowprops=dict(facecolor='black', arrowstyle='->', lw=1.5), fontsize=11)
    
    axs[0].axvline(T0, color='gray', linestyle=':', alpha=0.5)
    
    axs[0].set_title('Dominio Temporal (Forma de Onda)')
    axs[0].set_xlabel('Tiempo [Ts]')
    axs[0].set_ylabel('Amplitud')
    axs[0].set_xlim(-1.5*T0, 2.5*T0) # Recorte similar a la foto
    axs[0].set_ylim(-0.4, 1.2)
    axs[0].legend(loc='upper right')

    # --- Subplot Derecho: Dominio Espectral ---
    axs[1].plot(f_plot, spec_r0, color='tab:blue', alpha=0.8, label=r'$r=0$ (Filtro Rectangular)')
    axs[1].plot(f_plot, spec_r05, color='tab:orange', linewidth=2.5, linestyle='--', label=r'$r=0.5$')
    axs[1].plot(f_plot, spec_r1, color='tab:green', linewidth=3, label=r'$r=1$ (Caída Suavizada)')
    
    # Ejes principales
    axs[1].axhline(0, color='black', linewidth=1.2)
    axs[1].axvline(0, color='black', linewidth=1.2)
    
    axs[1].set_title('Dominio Espectral (Ancho de Banda)')
    axs[1].set_xlabel('Frecuencia [1/Ts]')
    axs[1].set_ylabel('Amplitud Espectral')
    axs[1].set_xlim(-1.2/T0, 1.2/T0)
    axs[1].set_ylim(-0.1*T0, 1.2*T0)
    axs[1].legend(loc='upper right')

    plt.tight_layout()
    output_path = os.path.join(results_dir, '02_coseno_alzado_nyquist.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Imagen 2 guardada: {output_path}")
    plt.close()

# =============================================================================
# IMAGEN 3: Trade-off de Roll-off y Sensibilidad al Error de Muestreo (Jitter)
# =============================================================================
def generar_imagen_3():
    t_plot = np.linspace(0, 3.5*T0, 1000)
    
    pulse_r0 = rc_pulse_time(t_plot, T0, 0.0)
    pulse_r05 = rc_pulse_time(t_plot, T0, 0.5)
    pulse_r1 = rc_pulse_time(t_plot, T0, 1.0)

    fig, axs = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle('3. Sensibilidad al Error de Muestreo (Jitter) según el Roll-off', fontsize=18, fontweight='bold', y=1.02)

    # --- Subplot 1: Decaimiento de las colas ---
    axs[0].plot(t_plot, pulse_r0, color='tab:blue', alpha=0.8, label=r'$\alpha=0$ (Lento decaimiento, $1/t$)')
    axs[0].plot(t_plot, pulse_r05, color='tab:orange', linewidth=2.5, linestyle='--', label=r'$\alpha=0.5$')
    axs[0].plot(t_plot, pulse_r1, color='tab:green', linewidth=3, label=r'$\alpha=1$ (Rápido decaimiento, $1/t^3$)')
    
    axs[0].axhline(0, color='black', linewidth=1.2)
    
    # Marcar los cruces por cero
    for i in [1, 2, 3]:
        axs[0].plot(i*T0, 0, 'ko', markersize=6)
        
    axs[0].set_title('Decaimiento de Lóbulos Secundarios')
    axs[0].set_xlabel('Tiempo [Ts]')
    axs[0].set_ylabel('Amplitud del Pulso')
    axs[0].set_xlim(0, 3.5*T0)
    axs[0].set_ylim(-0.3, 1.05)
    axs[0].legend(loc='upper right')

    # --- Subplot 2: Zoom en error de muestreo ---
    t_zoom = np.linspace(0.8*T0, 1.3*T0, 500)
    pulse_r0_zoom = rc_pulse_time(t_zoom, T0, 0.0)
    pulse_r05_zoom = rc_pulse_time(t_zoom, T0, 0.5)
    pulse_r1_zoom = rc_pulse_time(t_zoom, T0, 1.0)

    axs[1].plot(t_zoom, pulse_r0_zoom, color='tab:blue', alpha=0.8, linewidth=2)
    axs[1].plot(t_zoom, pulse_r05_zoom, color='tab:orange', linewidth=2.5, linestyle='--')
    axs[1].plot(t_zoom, pulse_r1_zoom, color='tab:green', linewidth=3)
    
    axs[1].axhline(0, color='black', linewidth=1.2)
    
    # Muestreo Ideal
    axs[1].axvline(T0, color='k', linestyle='-', linewidth=1.5, alpha=0.5)
    axs[1].plot(T0, 0, 'ko', markersize=8, zorder=5)
    axs[1].annotate('Muestreo Ideal\n(ISI = 0)', xy=(T0, 0), xytext=(T0 - 0.05, 0.04),
                    arrowprops=dict(facecolor='black', arrowstyle='->'), ha='right', va='bottom')
                    
    # Muestreo con Error (Jitter)
    delta_t = 0.1 * T0
    t_err = T0 + delta_t
    
    axs[1].axvline(t_err, color='red', linestyle='--', linewidth=1.5, alpha=0.7, label=r'Instante Erróneo ($T_s + \Delta t$)')
    
    # Puntos de error
    err_r0 = rc_pulse_time(t_err, T0, 0.0)
    err_r05 = rc_pulse_time(t_err, T0, 0.5)
    err_r1 = rc_pulse_time(t_err, T0, 1.0)
    
    axs[1].plot(t_err, err_r0, 'ro', markersize=6, zorder=5)
    axs[1].plot(t_err, err_r05, 'ro', markersize=6, zorder=5)
    axs[1].plot(t_err, err_r1, 'ro', markersize=6, zorder=5)
    
    # Anotaciones de error
    # Usamos valores absolutos para enfatizar la magnitud de la interferencia
    axs[1].annotate(f'Alto ISI\n(|{err_r0:.3f}|)', xy=(t_err, err_r0), xytext=(t_err + 0.02, err_r0), color='tab:blue', va='center', fontweight='bold')
    axs[1].annotate(f'Medio ISI\n(|{err_r05:.3f}|)', xy=(t_err, err_r05), xytext=(t_err + 0.02, err_r05), color='tab:orange', va='center', fontweight='bold')
    axs[1].annotate(f'Bajo ISI\n(|{err_r1:.3f}|)', xy=(t_err, err_r1), xytext=(t_err + 0.02, err_r1 + 0.01), color='tab:green', va='bottom', fontweight='bold')

    axs[1].set_title(r'Zoom en $T_s$: Efecto de Error de Sincronización ($\Delta t$)')
    axs[1].set_xlabel('Tiempo [Ts]')
    axs[1].set_ylabel('Amplitud de la Cola (Interferencia sobre el símbolo actual)')
    axs[1].set_xlim(0.8*T0, 1.4*T0)
    axs[1].set_ylim(-0.15, 0.1)
    axs[1].legend(loc='lower right')

    plt.tight_layout()
    output_path = os.path.join(results_dir, '03_tradeoff_rolloff_jitter.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Imagen 3 guardada: {output_path}")
    plt.close()

# =============================================================================
# IMAGEN 4: Filtro Root-Raised Cosine (RRC) e Intersymbol Interference (ISI)
# =============================================================================
def rrc_pulse_time(t, Ts, alpha):
    """ Función teórica del pulso Raíz de Coseno Alzado (RRC) en el tiempo """
    t = np.asarray(t)
    out = np.zeros_like(t, dtype=float)
    
    if alpha == 0:
        return np.sinc(t / Ts)
        
    for i, t_val in enumerate(t):
        if np.abs(t_val) < 1e-10:
            out[i] = 1 - alpha + (4 * alpha / np.pi)
        elif np.abs(1 - (4 * alpha * t_val / Ts)**2) < 1e-10:
            out[i] = (alpha / np.sqrt(2)) * ((1 + 2/np.pi) * np.sin(np.pi/(4*alpha)) + (1 - 2/np.pi) * np.cos(np.pi/(4*alpha)))
        else:
            num = np.sin(np.pi * t_val/Ts * (1 - alpha)) + 4 * alpha * (t_val/Ts) * np.cos(np.pi * t_val/Ts * (1 + alpha))
            den = np.pi * (t_val/Ts) * (1 - (4 * alpha * t_val/Ts)**2)
            out[i] = num / den
            
    # Normalización para que el pico en t=0 sea 1
    peak = 1 - alpha + (4 * alpha / np.pi)
    return out / peak

def generar_imagen_4():
    t_plot = np.linspace(-2*T0, 3*T0, 1000)
    alpha_val = 0.5
    
    pulse1 = rrc_pulse_time(t_plot, T0, alpha_val)
    pulse2 = rrc_pulse_time(t_plot - T0, T0, alpha_val)
    
    signal = pulse1 + pulse2

    fig, ax = plt.subplots(figsize=(12, 7))
    fig.suptitle('4. Filtro Root-Raised Cosine (RRC): Generación Controlada de ISI', fontsize=18, fontweight='bold', y=0.96)

    # Gráficas de los pulsos individuales
    ax.plot(t_plot, pulse1, color='tab:blue', linestyle='--', linewidth=2.5, alpha=0.8, label='Símbolo 1 (Pulso RRC)')
    ax.plot(t_plot, pulse2, color='tab:orange', linestyle='--', linewidth=2.5, alpha=0.8, label='Símbolo 2 (Pulso RRC)')
    
    # Gráfica de la suma
    ax.plot(t_plot, signal, color='black', linewidth=3, label='Señal Resultante (Suma)')
    
    # Ejes
    ax.axhline(0, color='black', linewidth=1.2)
    ax.axvline(0, color='gray', linestyle=':', alpha=0.6)
    ax.axvline(T0, color='gray', linestyle=':', alpha=0.6)
    
    # Valores de muestreo
    t_samp1, t_samp2 = 0, T0
    val_samp1 = signal[np.argmin(np.abs(t_plot - t_samp1))]
    val_samp2 = signal[np.argmin(np.abs(t_plot - t_samp2))]
    
    # Marcar los instantes de muestreo en la señal resultante
    ax.plot(t_samp1, val_samp1, 'ro', markersize=10, zorder=5)
    ax.plot(t_samp2, val_samp2, 'ro', markersize=10, zorder=5, label='Muestreo en Receptor (con ISI)')
    
    # ISI anotaciones
    isi_on_1 = rrc_pulse_time([-T0], T0, alpha_val)[0]
    isi_on_2 = rrc_pulse_time([T0], T0, alpha_val)[0]
    
    ax.annotate(f'ISI debido al\nSímbolo 2:\n{isi_on_1:.3f}', xy=(0, val_samp1), xytext=(-1.2*T0, 1.5),
                arrowprops=dict(facecolor='tab:orange', shrink=0.05, width=2, headwidth=8), 
                fontsize=11, color='tab:orange', fontweight='bold', ha='center', va='center',
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="tab:orange", alpha=0.9))
                
    ax.annotate(f'ISI debido al\nSímbolo 1:\n{isi_on_2:.3f}', xy=(T0, val_samp2), xytext=(2.2*T0, 1.5),
                arrowprops=dict(facecolor='tab:blue', shrink=0.05, width=2, headwidth=8), 
                fontsize=11, color='tab:blue', fontweight='bold', ha='center', va='center',
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="tab:blue", alpha=0.9))
                
    # Marcar el nivel "ideal" (1.0) para que se vea el exceso o defecto
    ax.axhline(1.0, color='green', linestyle=':', linewidth=1.5, alpha=0.7, label='Valor Ideal (Sin ISI)')

    ax.set_title(rf'Un pulso RRC ($\alpha={alpha_val}$) no cumple el criterio de Nyquist en sí mismo, causando Intersymbol Interference', fontsize=13)
    ax.set_xlabel('Tiempo [Ts]')
    ax.set_ylabel('Amplitud')
    ax.set_xlim(-2*T0, 3*T0)
    ax.set_ylim(-0.6, 1.8)
    ax.legend(loc='upper right')

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    output_path = os.path.join(results_dir, '04_rrc_generacion_isi.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Imagen 4 guardada: {output_path}")
    plt.close()

# Ejecutar generadores
if __name__ == '__main__':
    generar_imagen_1()
    generar_imagen_2()
    generar_imagen_3()
    generar_imagen_4()
    print(f"Ejecución finalizada. Revisa la carpeta: {results_dir}")
