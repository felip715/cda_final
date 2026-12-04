import numpy as np
import sys
sys.path.insert(0, '/home/alejolivo/Downloads/FACULTAD/CDA/FINAL/CDA_UNRC-main/CUBESAT')
from lab2_modulacion import crear_filtro_rrc, calcular_isi_db

sps, span, alpha = 8, 8, 0.5
print(calcular_isi_db(sps, span, alpha))
sps, span, alpha = 4, 8, 0.5
print(calcular_isi_db(sps, span, alpha))
