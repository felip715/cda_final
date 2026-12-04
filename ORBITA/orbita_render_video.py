import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import Circle
import sys
import imageio_ffmpeg

# Configurar matplotlib para que use el ffmpeg descargado
plt.rcParams['animation.ffmpeg_path'] = imageio_ffmpeg.get_ffmpeg_exe()

# ====================================================================
# SIMULACIÓN DE ENLACE ADAPTATIVO - MISIÓN ATENEA (CUBESAT)
# SCRIPT DE RENDERIZADO DE VIDEO (1 MINUTO)
# ====================================================================

# --- Parámetros Físicos de la Simulación ---
R_e = 6371.0              # Radio de la Tierra [km]
R_s = 70000.0 + R_e       # Radio orbital del satélite (Altitud + Radio Tierra) [km]
T_e = 24.0                # Periodo de rotación de la Tierra [h]
T_s = 58.0                # Periodo orbital del satélite (HEO) [h]

# Distancias Teóricas para Ecuación de Radioenlace (Free Space Path Loss)
D_MIN = R_s - R_e         # Satélite en el cenit (Punto más cercano)
D_MAX = np.sqrt(R_s**2 - R_e**2) # Satélite asomando por el horizonte

# Velocidades angulares
W_e = 2 * np.pi / T_e     # [rad/h]
W_s = 2 * np.pi / T_s     # [rad/h]

# --- Parámetros de Datos y Telecomunicaciones ---
TASA_GENERACION = 16.0    # Tasa constante a la que el satélite genera/adquiere datos
TASA_BPSK = 13.3          # Tasa de descarga usando BPSK (13.3 kbps, robusta)
TASA_QPSK = 26.6          # Tasa de descarga usando QPSK (26.6 kbps, óptima)
MAX_MEMORIA = 400.0       # Capacidad máxima de la memoria a bordo

# --- Inicialización del entorno gráfico ---
fig, ax = plt.subplots(figsize=(16, 9))
fig.patch.set_facecolor('#0b0f19')  # Fondo oscuro espacial (Canvas)
ax.set_facecolor('#0b0f19')         # Fondo de los ejes

limit = R_s * 1.1
ax.set_xlim(-limit*1.2, limit*1.8)  # Extendemos el eje X a la derecha para dar espacio a la UI
ax.set_ylim(-limit*1.2, limit*1.2)
ax.set_aspect('equal')
ax.axis('off')                      # Ocultamos ejes coordenados

# --- Elementos visuales ---
# 1. Tierra
tierra = Circle((0, 0), R_e, color='#1e3a8a', zorder=5) # Azul oscuro
ax.add_patch(tierra)
# Atmósfera (Aporta a la estética visual)
atmosfera = Circle((0, 0), R_e * 1.5, color='#3b82f6', alpha=0.2, zorder=4)
ax.add_patch(atmosfera)

# 2. Órbita del satélite
orbita = plt.Circle((0, 0), R_s, color='#334155', fill=False, linestyle='--', zorder=1)
ax.add_patch(orbita)

# 3. Satélite ATENEA
sat_punto, = ax.plot([], [], 'o', color='#cbd5e1', markersize=8, zorder=6)
sat_texto = ax.text(0, 0, ' ATENEA', color='white', fontsize=10, fontweight='bold', zorder=6)

# 4. Estación Terrena (Representando a Argentina)
est_punto, = ax.plot([], [], '^', color='#ef4444', markersize=10, zorder=7)
est_texto = ax.text(0, 0, ' Estación\n Argentina', color='white', fontsize=9, zorder=7)

# 5. Rayo de enlace (Línea de vista o rayo punteado en ciego)
rayo, = ax.plot([], [], '-', linewidth=2.5, zorder=3)

# 6. Panel de interfaz de usuario (UI)
ui_box = ax.text(limit * 1.1, limit * 0.9, '', color='white', fontsize=12, 
                 bbox=dict(facecolor='#1e293b', edgecolor='#475569', alpha=0.9, boxstyle='round,pad=1'),
                 family='monospace', verticalalignment='top')

# --- Variables de estado de la simulación ---
memoria_actual = MAX_MEMORIA / 2.0  # Empezamos con la memoria a la mitad
tiempo_total = 0.0     # Tiempo simulado [h]
dt = 0.1               # Paso temporal por frame de animación [h]

# Para renderizar exactamente 1 minuto a 25 fps, necesitamos 1500 frames.
FPS = 25
TOTAL_FRAMES = 1500

def update(frame):
    global memoria_actual, tiempo_total
    
    tiempo_total += dt
    
    # 1. Cinemática
    ang_e = W_e * tiempo_total
    x_e = R_e * np.cos(ang_e)
    y_e = R_e * np.sin(ang_e)
    
    ang_s = W_s * tiempo_total
    x_s = R_s * np.cos(ang_s)
    y_s = R_s * np.sin(ang_s)
    
    # 2. Cálculo de Elevación y Distancia
    r_est = np.array([x_e, y_e])
    r_sat = np.array([x_s, y_s])
    d_vec = r_sat - r_est 
    
    norm_r_est = np.linalg.norm(r_est)
    norm_d = np.linalg.norm(d_vec)
    cos_theta = np.dot(r_est, d_vec) / (norm_r_est * norm_d)
    elevacion_deg = np.degrees(np.arcsin(cos_theta))
    
    dist_actual = norm_d  # Distancia euclidiana actual [km]
    cambio_neto = 0.0 
    
    # 3. Lógica de Estados de Comunicación
    if elevacion_deg < 0:
        modo_txt = "OFF (Sin Conexión)"
        tasa_txt = "0 kbps"
        estado_txt = "ALMACENANDO DATOS"
        color_rayo = '#475569' 
        estilo_rayo = ':'      
        cambio_neto = TASA_GENERACION
        
    elif 0 <= elevacion_deg < 45:
        modo_txt = "BPSK (Robusta)"
        tasa_txt = "13.3 kbps"
        estado_txt = "DESCARGA: Elevación Baja"
        color_rayo = '#eab308' 
        estilo_rayo = '-'      
        cambio_neto = -TASA_BPSK
        
    else:
        modo_txt = "QPSK (Óptima)"
        tasa_txt = "26.6 kbps"
        estado_txt = "DESCARGA: Elevación Alta"
        color_rayo = '#22c55e' 
        estilo_rayo = '-'      
        cambio_neto = -TASA_QPSK
        
    memoria_actual += cambio_neto * dt
    memoria_actual = max(0.0, min(memoria_actual, MAX_MEMORIA))
    
    # 4. Actualización Visual
    sat_punto.set_data([x_s], [y_s])
    sat_texto.set_position((x_s + limit*0.04, y_s + limit*0.04))
    
    est_punto.set_data([x_e], [y_e])
    est_texto.set_position((x_e * 1.5, y_e * 1.5))
    
    rayo.set_data([x_e, x_s], [y_e, y_s])
    rayo.set_color(color_rayo)
    rayo.set_linestyle(estilo_rayo)
    
    longitud_barra = 25
    relleno = int((memoria_actual / MAX_MEMORIA) * longitud_barra)
    barra = f"[{'█' * relleno}{'-' * (longitud_barra - relleno)}]"

    ui_texto = (
        f" ENLACE SDR ADAPTATIVO - ATENEA\n"
        f" ═══════════════════════════════════════\n\n"
        f" Ancho de Banda : 20 kHz\n"
        f" Modulación     : {modo_txt}\n"
        f" Tasa de Datos  : {tasa_txt}\n"
        f" Estado         : {estado_txt}\n\n"
        f" ─── GEOMETRÍA DEL ENLACE ───\n\n"
        f" Dist. Actual : {dist_actual:,.0f} km\n"
        f" Dist. Máxima : {D_MAX:,.0f} km (Horizonte/BPSK)\n"
        f" Dist. Mínima : {D_MIN:,.0f} km (Cenit/QPSK)\n\n"
        f" ─── MEMORIA (STORE & FORWARD) ───\n\n"
        f" Ocupación: {memoria_actual:05.1f} / {MAX_MEMORIA:05.1f} Unidades\n"
        f" {barra} {memoria_actual/MAX_MEMORIA*100:05.1f}%\n\n"
        f" [RENDERIZANDO VIDEO...]"
    )
    ui_box.set_text(ui_texto)
    
    # Progreso en consola
    if frame % 25 == 0:
        progreso = frame / TOTAL_FRAMES * 100
        sys.stdout.write(f"\rRenderizando video: {progreso:.1f}% completo ({frame}/{TOTAL_FRAMES} frames)")
        sys.stdout.flush()
        
    return sat_punto, sat_texto, est_punto, est_texto, rayo, ui_box

print(f"Iniciando renderizado de la animación a {FPS} FPS...")
print(f"Total de frames: {TOTAL_FRAMES} (Equivale a 1 minuto exacto de video)")

# Crear la animación
ani = animation.FuncAnimation(fig, update, frames=TOTAL_FRAMES, blit=False)

plt.tight_layout()

# Guardar la animación como video
output_filename = "orbita_animacion.mp4"
try:
    writer = animation.FFMpegWriter(fps=FPS, metadata=dict(artist='ATENEA'), bitrate=1800)
    ani.save(output_filename, writer=writer)
    print(f"\n\n[ÉXITO] Video guardado correctamente como '{output_filename}'")
except Exception as e:
    print(f"\n\n[ERROR] No se pudo guardar el video: {e}")
    print("Asegúrate de tener ffmpeg instalado en tu sistema.")
