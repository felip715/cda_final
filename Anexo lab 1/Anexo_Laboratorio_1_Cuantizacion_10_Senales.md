# Anexo Laboratorio 1: Emulación de 10 Señales de Dosímetro y Análisis Comparativo de Cuantización No Uniforme (Bipolar vs. Unipolar)

## 1. Introducción y Objetivos del Anexo

En el marco del desarrollo del sistema de comunicaciones digitales para el microsatélite **CubeSat ATENEA** (misión Artemis II), la primera etapa de procesamiento en banda base (**Laboratorio 1**) se enfoca en el acondicionamiento, muestreo, cuantización y aleatorización de los datos provenientes de la carga útil científica. A diferencia de las fuentes tradicionales de voz o texto, el sensor primario a bordo es un **dosímetro espacial** encargado de medir la radiación ionizante en el espacio profundo a distancias superiores a los 70.000 km de la Tierra.

El presente documento constituye un **Anexo Técnico al Laboratorio 1**, cuyo propósito es extender la validación puntual del informe principal mediante una emulación tipo **Monte Carlo** basada en 10 realizaciones independientes ($S_1$ a $S_{10}$) de la señal del dosímetro. Se evalúan y promedian estadísticamente las métricas de **Error Cuadrático Medio (MSE)** y **Relación Señal a Ruido de Cuantización (SQNR)** bajo los dos esquemas de compansión logarítmica (Ley-$\mu$) contemplados: el esquema convencional **Bipolar** ($\mu = 36$) y el esquema optimizado **Unipolar** ($\mu = 41$), utilizando una resolución fija de $L = 256$ niveles (8 bits por muestra).

---

## 2. Modelo Matemático de la Fuente y Configuración Experimental

Para representar fielmente el comportamiento físico del sensor en el entorno espacial, cada una de las 10 señales del dosímetro se emula de forma estocástica mediante la superposición de dos procesos aleatorios independientes:

1. **Piso de Ruido Gaussiano:** Representa el ruido térmico e instrumental continuo intrínseco de los circuitos de detección del sensor:
   $$n(t) \sim \mathcal{N}(0, \sigma^2), \quad \text{con } \sigma = 0{,}01$$
2. **Impactos de Radiación Cósmica (Proceso de Poisson):** Modelan las colisiones esporádicas de partículas ionizantes de alta energía con el sensor. Los instantes de llegada $t_i$ siguen una distribución de Poisson con tasa media $\lambda = 5 \text{ impactos/segundo}$. La respuesta temporal del detector ante cada impacto se modela como un pulso de decaimiento exponencial:
   $$p(t) = \sum_{i} A_i \cdot e^{-(t - t_i)/\tau} \cdot u(t - t_i)$$
   donde $\tau = 0{,}01 \text{ s}$ es la constante de tiempo de decaimiento y la amplitud $A_i$ es una variable aleatoria regida por una distribución exponencial.

La señal analógica combinada $x_{raw}(t) = p(t) + n(t)$ se somete a un acondicionamiento unipolar $x(t) = \max(0, x_{raw}(t))$ y se normaliza en la dinámica de tensión $x(t) \in [0, 1]$.

Para la discretización en el entorno de simulación, se mantienen los parámetros operativos fijados en la Tabla 2 del Laboratorio 1:

| Parámetro | Valor Operativo | Justificación Técnica |
| :--- | :--- | :--- |
| **Frecuencia de Muestreo ($f_s$)** | $1000\text{ Hz}$ | Cumple ampliamente la condición de Nyquist ($f_s \ge 2 f_{max}$, con $f_{max} \approx 500\text{ Hz}$). |
| **Duración del Registro ($T$)** | $30\text{ s}$ | Intervalo representativo para evaluar la estadística de la radiación en órbita. |
| **Muestras Totales ($N$)** | $30.000\text{ muestras}$ | $N = f_s \cdot T$, volumen suficiente para convergencia estadística. |
| **Niveles de Cuantización ($L$)** | $256\text{ (8 bits)}$ | Punto de equilibrio entre resolución y tasa de bits ($R_b' = 8\text{ kbps}$). |

---

## 3. Formulación de los Esquemas de Cuantización Evaluados

La cuantización transforma la secuencia de muestras continuas en amplitud $x[n]$ en una secuencia discreta de niveles $x_q[n]$. En este anexo se comparan tres arquitecturas:

### 3.1. Cuantización Uniforme (Referencia)
Divide el rango dinámico $[0, 1]$ en $L = 256$ escalones de tamaño constante $\Delta = \frac{1}{256} \approx 0{,}0039$. El error de cuantización se asume distribuido uniformemente en $[-\Delta/2, \Delta/2]$.

### 3.2. Cuantización No Uniforme Bipolar (Ley-$\mu$, $\mu = 36$)
Aplica la transformación de compresión logarítmica simétrica estándar recomendada para señales senoidales o de voz que oscilan entre valores positivos y negativos:
$$y = \operatorname{sgn}(x) \frac{\ln(1 + \mu |x|)}{\ln(1 + \mu)}, \quad y \in [-1, 1]$$
Posteriormente, el valor comprimido $y$ se cuantiza de forma uniforme en 256 escalones repartidos en el intervalo $[-1, 1]$. En la etapa de recepción, la señal se expande mediante la inversa:
$$x_q = \operatorname{sgn}(y_q) \frac{(1 + \mu)^{|y_q|} - 1}{\mu}$$
**Defecto Estructural:** Como la señal del dosímetro espacial es estrictamente no negativa ($x[n] \ge 0$), la mitad inferior del cuantizador (los 128 niveles asignados al rango $[-1, 0)$) jamás es utilizada por ninguna muestra. Esto reduce la resolución efectiva a únicamente 128 niveles (7 bits utilizables).

### 3.3. Cuantización No Uniforme Unipolar (Ley-$\mu$, $\mu = 41$)
Diseñada específicamente para optimizar sensores monoplano. Adapta la función de compresión al primer cuadrante, asignando todo el dominio dinámico al semieje positivo:
$$y = \frac{\ln(1 + \mu x)}{\ln(1 + \mu)}, \quad y \in [0, 1]$$
El valor $y$ se cuantiza de forma uniforme en 256 escalones dentro del rango $[0, 1]$. La expansión inversa responde a:
$$x_q = \frac{(1 + \mu)^{y_q} - 1}{\mu}$$
**Ventaja Estructural:** Aprovecha el 100% de los 256 niveles de decisión (8 bits completos) en la región positiva. La compresión con $\mu = 41$ genera escalones hiperfinos cerca de $x = 0$ (donde reside el piso de ruido térmico) y expande los escalones en amplitudes elevadas para registrar los picos de radiación sin saturación.

---

## 4. Resultados Empíricos de las 10 Señales Emuladas

A continuación se presentan los resultados numéricos obtenidos al someter 10 realizaciones estocásticas independientes del dosímetro espacial ($S_1$ a $S_{10}$) a las tres cadenas de cuantización. Para cada señal se registra la potencia media de entrada $P_s = \frac{1}{N} \sum_{n=1}^N x^2[n]$, el MSE ($\sigma_e^2 = \frac{1}{N} \sum (x - x_q)^2$) y la SQNR ($10 \log_{10}(P_s / \text{MSE})$).

### Tabla 1: Resultados detallados para las 10 señales emuladas ($L = 256$)

| Señal | Potencia $P_s$ | MSE Uniforme | SQNR Uniforme | MSE NU Bipolar ($\mu=36$) | SQNR Bipolar ($\mu=36$) | MSE NU Unipolar ($\mu=41$) | SQNR Unipolar ($\mu=41$) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **$S_1$** | $0{,}001514$ | $2{,}37 \times 10^{-6}$ | $28{,}05\text{ dB}$ | $2{,}41 \times 10^{-7}$ | $37{,}99\text{ dB}$ | $5{,}69 \times 10^{-8}$ | $44{,}25\text{ dB}$ |
| **$S_2$** | $0{,}002073$ | $2{,}37 \times 10^{-6}$ | $29{,}42\text{ dB}$ | $2{,}92 \times 10^{-7}$ | $38{,}51\text{ dB}$ | $7{,}04 \times 10^{-8}$ | $44{,}69\text{ dB}$ |
| **$S_3$** | $0{,}001664$ | $2{,}37 \times 10^{-6}$ | $28{,}47\text{ dB}$ | $2{,}54 \times 10^{-7}$ | $38{,}16\text{ dB}$ | $6{,}06 \times 10^{-8}$ | $44{,}38\text{ dB}$ |
| **$S_4$** | $0{,}003416$ | $2{,}37 \times 10^{-6}$ | $31{,}59\text{ dB}$ | $4{,}03 \times 10^{-7}$ | $39{,}29\text{ dB}$ | $1{,}02 \times 10^{-7}$ | $45{,}25\text{ dB}$ |
| **$S_5$** | $0{,}001538$ | $2{,}37 \times 10^{-6}$ | $28{,}12\text{ dB}$ | $2{,}48 \times 10^{-7}$ | $37{,}92\text{ dB}$ | $6{,}03 \times 10^{-8}$ | $44{,}06\text{ dB}$ |
| **$S_6$** | $0{,}001725$ | $2{,}37 \times 10^{-6}$ | $28{,}62\text{ dB}$ | $2{,}65 \times 10^{-7}$ | $38{,}14\text{ dB}$ | $6{,}54 \times 10^{-8}$ | $44{,}21\text{ dB}$ |
| **$S_7$** | $0{,}003360$ | $2{,}37 \times 10^{-6}$ | $31{,}52\text{ dB}$ | $4{,}08 \times 10^{-7}$ | $39{,}16\text{ dB}$ | $9{,}86 \times 10^{-8}$ | $45{,}32\text{ dB}$ |
| **$S_8$** | $0{,}001910$ | $2{,}37 \times 10^{-6}$ | $29{,}07\text{ dB}$ | $2{,}74 \times 10^{-7}$ | $38{,}43\text{ dB}$ | $7{,}03 \times 10^{-8}$ | $44{,}34\text{ dB}$ |
| **$S_9$** | $0{,}002793$ | $2{,}37 \times 10^{-6}$ | $30{,}72\text{ dB}$ | $3{,}52 \times 10^{-7}$ | $39{,}00\text{ dB}$ | $8{,}39 \times 10^{-8}$ | $45{,}23\text{ dB}$ |
| **$S_{10}$** | $0{,}001749$ | $2{,}37 \times 10^{-6}$ | $28{,}69\text{ dB}$ | $2{,}55 \times 10^{-7}$ | $38{,}37\text{ dB}$ | $6{,}14 \times 10^{-8}$ | $44{,}55\text{ dB}$ |

Las fluctuaciones observadas en la potencia $P_s$ (desde $0{,}001514$ hasta $0{,}003416$) responden a la naturaleza estocástica del proceso de Poisson, donde realizaciones con mayor cantidad de impactos de radiación presentan una mayor energía total acumulada en los $30\text{ s}$ de registro.

![Distribución de SQNR en las 10 señales emuladas](sqnr_10_signals.png)

---

## 5. Análisis Estadístico Comparativo de Promedios

Al calcular los promedios aritméticos sobre las 10 ejecuciones emuladas, se consolidan las métricas globales del sistema de acondicionamiento de fuente:

### Tabla 2: Resumen comparativo de promedios estadísticos ($N_{exp} = 10$)

| Esquema de Cuantización | Parámetro de Compresión | MSE Promedio ($\overline{\text{MSE}}$) | SQNR Promedio ($\overline{\text{SQNR}}$) | Ganancia en SQNR vs. Uniforme | Factor de Reducción de MSE vs. Bipolar |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Uniforme** | N/A | $2{,}37 \times 10^{-6}$ | $29{,}43\text{ dB}$ | Ref. ($0\text{ dB}$) | Ref. |
| **No Uniforme Bipolar** | $\mu = 36$ | $2{,}99 \times 10^{-7}$ | $38{,}50\text{ dB}$ | $+9{,}07\text{ dB}$ | Ref. ($1\times$) |
| **No Uniforme Unipolar** | $\mu = 41$ | $7{,}30 \times 10^{-8}$ | $44{,}63\text{ dB}$ | $+15{,}20\text{ dB}$ | **$4{,}1\times$ menor error** |

![Comparación de Promedios de SQNR y MSE](promedio_cuantizacion.png)

### Discusión de los Promedios Obtenidos:

1. **Desempeño de la Cuantización No Uniforme Unipolar:**
   - La SQNR promedio alcanza **$44{,}63\text{ dB}$**, superando por **$+6{,}13\text{ dB}$** al esquema Bipolar ($\mu = 36$, $38{,}50\text{ dB}$) y por **$+15{,}20\text{ dB}$** al esquema Uniforme ($29{,}43\text{ dB}$).
   - En términos de potencia de ruido de cuantización, el MSE promedio de la Unipolar es de solo **$7{,}30 \times 10^{-8}$**, lo que representa una **reducción de $4{,}1 \times$ respecto a la Bipolar** ($2{,}99 \times 10^{-7}$) y de **$32{,}5 \times$ respecto a la Uniforme** ($2{,}37 \times 10^{-6}$).

2. **Estabilidad de la Mejora:**
   - Como se evidencia en el gráfico de las 10 señales (`sqnr_10_signals.png`), la superioridad del esquema Unipolar no depende de la realización aleatoria particular; se sostiene de forma **estricta y consistente en el 100% de los casos analizados**.

---

## 6. Conclusiones Técnicas e Impacto en el Enlace de Telemetría ATENEA

1. **Aprovechamiento Óptimo de la Dinámica del Hardware:**
   La señal producida por el dosímetro espacial es de naturaleza unipolar (lecturas de tensión estrictamente no negativas). Al emplear un cuantizador Unipolar, el sistema evita desperdiciar el 50% de los niveles de cuantización en el plano negativo (inconveniente inherente al cuantizador Bipolar). Este rediseño geométrico duplica la cantidad de escalones disponibles en la región útil $[0, 1]$, ganando $1\text{ bit}$ efectivo de resolución (6 dB teóricos adicionales de SQNR).

2. **Adaptación a la Estadística de la Fuente:**
   La compansión logarítmica con Ley-$\mu$ ($\mu = 41$) distribuye los niveles de cuantización proporcionalmente a la función de densidad de probabilidad de la fuente. Dado que el sensor permanece la mayor parte del tiempo midiendo el piso de ruido gaussiano cercano a cero, la alta concentración de escalones en amplitudes bajas minimiza el error cuadrático en el 95% de las muestras, mientras que el estiramiento logarítmico abarca los picos de radiación de alta energía sin incurrir en saturación.

3. **Garantía de Fidelidad Científica sin Penalidad de Bitrate:**
   La adopción de la cuantización No Uniforme Unipolar permite alcanzar una relación señal a ruido de cuantización superior a $44\text{ dB}$ manteniendo la palabra de código en $n = 8\text{ bits}$ ($L = 256$). Esto asegura que el caudal de información formateada se mantenga contenido en $R_b' = 8\text{ kbps}$, preservando la compatibilidad estricta con la restricción de ancho de banda del canal de radiofrecuencia ($BW \le 20\text{ kHz}$) y el límite de potencia de transmisión de $1\text{ W}$ exigido para la misión **CubeSat ATENEA**.
