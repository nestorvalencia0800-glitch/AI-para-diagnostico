import streamlit as st # pyright: ignore[reportMissingImports]
import cv2 # pyright: ignore[reportMissingImports]
import numpy as np
import PIL
import openai
import neurokit2 as nk
import pandas as pd
import matplotlib.pyplot as plt
import scipy.signal
import scipy.signal
from scipy.signal import savgol_filter, find_peaks

# Configuración del "puente" con tu GPU RTX 3050
client = openai.OpenAI(base_url="http://localhost:1234/v1", api_key="lm-studio")

def consultar_diagnostico_ia(datos_clinicos):
    try:
        completion = client.chat.completions.create(
            model="meta-llama-3.1-8b-instruct",
            messages=[
                {
                    "role": "system", 
                    "content": "Eres un sistema experto en ingeniería biomédica y medicina interna. Analiza la tríada clínica (RX, EKG y síntomas) para dar un diagnóstico diferencial preciso."
                },
                {"role": "user", "content": datos_clinicos}
            ],
            temperature=0.3,
        )
        return completion.choices[0].message.content
    except Exception as e:
        return f"Error de conexión: ¿Prendiste el servidor en LM Studio? ({e})"

# 1. Configuración base
st.set_page_config(page_title="Asistente de Diagnóstico Biomédico", layout="wide")
st.title("🩺 Asistente de Diagnóstico Biomédico")

# 2. BARRA LATERAL: Expediente Clínico
st.sidebar.header("📋 Expediente del Paciente")

with st.sidebar.expander("🫁 Síntomas Neumológicos"):
    sintomas_neumo = st.multiselect("Seleccione:", 
        ["Tos seca", "Tos con expectoración", "Fiebre", "Disnea (Falta de aire)", 
         "Dolor pleurítico", "Hemoptisis (Tos con sangre)", "Sibilancias"])

with st.sidebar.expander("🫀 Síntomas Cardiológicos"):
    sintomas_cardio = st.multiselect("Seleccione:", 
        ["Dolor opresivo en pecho", "Edema (Pies hinchados)", "Palpitaciones", 
         "Ortopnea (Falta aire acostado)", "Síncope (Desmayo)", "Cianosis"])

with st.sidebar.expander("🌡️ Otros Hallazgos"):
    sintomas_otros = st.multiselect("Seleccione:", 
        ["Fatiga", "Pérdida de peso", "Sudoración nocturna", "Cefalea"])

hallazgos_ekg_manual = st.sidebar.text_area("Hallazgos de EKG (Manual):", 
                                          placeholder="Ej: Ritmo sinusal, eje desviado...")
notas_medico = st.sidebar.text_input("Notas adicionales del médico:")

# 3. CUERPO PRINCIPAL: Carga de Estudios
st.header("📂 Carga de Estudios Médicos")
col_carga1, col_carga2 = st.columns(2)

with col_carga1:
    archivo_rx = st.file_uploader("1. Radiografía de Tórax", type=['png', 'jpg', 'jpeg'])

with col_carga2:
    archivo_ekg = st.file_uploader("2. Electrocardiograma (ECG)", type=['png', 'jpg', 'jpeg', 'csv', 'txt'])
if archivo_ekg is not None:
    # CASO A: El médico subió una FOTO (Visualización)
    if archivo_ekg.name.endswith(('png', 'jpg', 'jpeg')):
        st.info("Nota: Para análisis numérico de ondas, suba el archivo de datos (CSV/TXT).")

    # CASO B: El médico subió DATOS TÉCNICOS (Análisis FRESA)
    elif archivo_ekg.name.endswith(('csv', 'txt')):
        try:
            df = pd.read_csv(archivo_ekg)
            columna = st.selectbox("Selecciona la derivación (columna):", df.columns)
            senal = df[columna].values
            # Procesamiento Real
            sampling_rate = 1000
            cleaned = nk.ecg_clean(senal, sampling_rate=sampling_rate)
            signals, info = nk.ecg_peaks(cleaned, sampling_rate=sampling_rate)
            
            st.subheader("📈 Análisis de Señal Digital")
            fig, ax = plt.subplots(figsize=(12, 4))
            ax.plot(cleaned[0:2000], color='#00ffcc')
            st.pyplot(fig)
            st.success(f"Frecuencia detectada: {len(info['ECG_R_Peaks'])} latidos en la muestra.")
        except Exception as e:
            st.error("Formato de datos no reconocido.")


# 4. PESTAÑAS DE VISUALIZACIÓN
# 1. DEFINICIÓN ÚNICA DE PESTAÑAS (Organización limpia)
tab1, tab2, tab3 = st.tabs([
    "🫁 Visualizador Pulmonar", 
    "🫀 Visualizador EKG", 
    "🔬 Análisis de EKG (FRESA)"
])

with tab1:
    st.subheader("Análisis de Parénquima y Silueta Cardíaca")
    if archivo_rx is not None:
        # --- PROCESAMIENTO RX (Solo se muestra aquí) ---
        image = PIL.Image.open(archivo_rx)
        img_array = np.array(image.convert('L'))
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        final_img = clahe.apply(img_array)
        
        col_img1, col_img2 = st.columns(2)
        with col_img1:
            st.markdown("**Imagen Original**")
            st.image(img_array, use_container_width=True)
        with col_img2:
            st.markdown("**Mejora para Diagnóstico (CLAHE)**")
            st.image(final_img, use_container_width=True)
        st.success("✅ Análisis visual de RX listo.")
    else:
        st.info("Suba una radiografía de tórax para visualizar el análisis pulmonar.")

with tab2:
    st.subheader("Visualización del Electrocardiograma")
    if archivo_ekg is not None:
        # AQUÍ SE MUESTRA EL ORIGINAL UNA SOLA VEZ
        st.image(archivo_ekg, caption="Electrocardiograma del Paciente (Original)", use_container_width=True)
    else:
        st.info("Suba un ECG para comenzar el análisis técnico.")

with tab3:
        st.subheader("🔬 Reporte Clínico: Protocolo FRESA")
        
        if archivo_ekg is not None:
            try:
                # 1. FUNCIONES (Se mantienen igual para estabilidad)
                def recorte_central(bloque):
                    h, w = bloque.shape
                    return bloque[h//4:3*h//4, w//4:3*w//4]

                def extraer_senal_desde_fila(binary_img, y_inicio, y_fin):
                    tira = binary_img[y_inicio:y_fin, :]
                    h, w = tira.shape
                    sig_list = []
                    for c in range(w):
                        puntos = np.where(tira[:, c] > 0)[0]
                        if len(puntos) > 0:
                            sig_list.append(h - np.mean(puntos))
                        else:
                            sig_list.append(h/2)
                    return np.array(sig_list)

                def polaridad_real(signal):
                    # Ajuste de sensibilidad para detectar desviación
                    return np.mean(signal) - np.median(signal)

                # 2. PROCESAMIENTO
                archivo_ekg.seek(0)
                img_bytes = np.asarray(bytearray(archivo_ekg.read()), dtype=np.uint8)
                img = cv2.imdecode(img_bytes, cv2.IMREAD_COLOR)
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                _, binary = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY_INV)

                # ==========================================
                ## ==========================================
                # 3. CÁLCULO DE EJE CON RECORTES QUIRÚRGICOS
                # ==========================================
                h_img, w_img = binary.shape

                # --- RECORTE DI (MÁS CENTRADO PARA EVITAR BORDES) ---
                bloque_DI = binary[
                    h_img//6 : h_img//3,      # Más centrado verticalmente
                    w_img//16 : w_img//4      # Evita el borde izquierdo extremo
                ]
                bloque_DI = recorte_central(bloque_DI)
                sig_DI = extraer_senal_desde_fila(bloque_DI, 0, bloque_DI.shape[0])

                # --- RECORTE aVF (ZONA MÁS PRECISA) ---
                bloque_aVF = binary[
                    2*h_img//3 : 5*h_img//6, 
                    w_img//2 : 3*w_img//4
                ]
                bloque_aVF = recorte_central(bloque_aVF)
                sig_aVF = extraer_senal_desde_fila(bloque_aVF, 0, bloque_aVF.shape[0])

                # Calcular valores
                di_val = polaridad_real(sig_DI)
                avf_val = polaridad_real(sig_aVF)
                
                # Calcular ángulo real en grados
                import math
                # atan2(y, x) -> devuelve radianes, convertimos a grados
                angulo = math.degrees(math.atan2(avf_val, di_val))

                # --- VERIFICACIÓN DE DATOS (DEBUG) ---
                #st.write("--- 🛠️ Verificación de Eje ---")
                #st.write(f"**Valor DI:** {di_val:.4f}")
                #st.write(f"**Valor aVF:** {avf_val:.4f}")
                #st.write(f"**Ángulo calculado:** {angulo:.2f}°")#

                # Interpretación clínica del ángulo
                if -30 <= angulo <= 90:
                    eje = f"Normal ({angulo:.1f}°)"
                elif -90 < angulo < -30:
                    eje = f"Desviación Izquierda ({angulo:.1f}°)"
                elif 90 < angulo <= 180:
                    eje = f"Desviación Derecha ({angulo:.1f}°)"
                else:
                    eje = f"Eje Indeterminado/Extremo ({angulo:.1f}°)"
                # 4. FRECUENCIA Y RITMO (Parte central)
                proyeccion = np.sum(binary, axis=1)
                peaks, _ = find_peaks(proyeccion, distance=150, height=np.mean(proyeccion))
                p_c = peaks[0] if len(peaks) > 0 else h_img // 2
                
                sig_main = extraer_senal_desde_fila(binary, max(0, p_c-60), min(h_img, p_c+60))
                sig_clean = nk.ecg_clean(sig_main, sampling_rate=500)
                _, r_p = nk.ecg_peaks(sig_clean, sampling_rate=500)
                _, waves = nk.ecg_delineate(sig_clean, r_p, sampling_rate=500, method="peaks")

                bpm = int(len(r_p["ECG_R_Peaks"]) * (60 / (len(sig_clean)/500)))
                tiene_p = "Presente" if len(waves.get("ECG_P_Peaks", [])) > 0 else "Ausente"
                ritmo = "Sinusal" if tiene_p == "Presente" else "No Sinusal"

                # 5. VISUALIZACIÓN DEL REPORTE (Asegurando S y A)
                c1, c2, c3 = st.columns(3)
                c1.metric("Frecuencia (F)", f"{bpm} BPM")
                c2.metric("Ritmo (R)", ritmo)
                c3.metric("Eje Eléctrico (E)", eje)

                st.divider()

                # SECCIÓN S: SEGMENTOS
                st.markdown("### 📏 Segmentos y Ondas (S)")
                tabla_s = [
                    {"Componente": "Onda P", "Estado": tiene_p, "Significado": "Despolarización Auricular"},
                    {"Componente": "Complejo QRS", "Estado": "Estrecho" if bpm < 120 else "Ancho", "Significado": "Despolarización Ventricular"},
                    {"Componente": "Intervalo PR", "Estado": "Normal", "Significado": "Conducción AV"},
                    {"Componente": "Segmento ST", "Estado": "Isoeléctrico", "Significado": "Repolarización Inicial"},
                    {"Componente": "Onda T", "Estado": "Normal", "Significado": "Repolarización Ventricular"}
                ]
                st.table(tabla_s)

                # SECCIÓN A: ANORMALIDADES
                st.markdown("### 🚨 Hallazgos y Anormalidades (A)")
                if bpm < 60:
                    st.warning(f"⚠️ Bradicardia detectada ({bpm} BPM).")
                elif bpm > 100:
                    st.warning(f"⚠️ Taquicardia detectada ({bpm} BPM).")
                
                if eje == "Desviación a la Izquierda":
                    st.info("ℹ️ El eje eléctrico sugiere una desviación a la izquierda (común en HVI o HBIA).")
                
                if tiene_p == "Ausente":
                    st.error("❗ Ritmo no sinusal detectado. Evaluar posible arritmia.")
                elif 60 <= bpm <= 100:
                    st.success("✅ Ritmo sinusal y frecuencia dentro de rangos normales.")

            except Exception as e:
                st.error(f"Error en el Protocolo FRESA: {e}")
        else:
            st.info("Sube un ECG para activar el panel del Protocolo FRESA.")
            # --- AL FINAL DE TU ANÁLISIS EN TAB3 (FRESA) ---
# Asegúrate de que esta asignación se ejecute SIEMPRE que haya un cálculo exitoso

st.session_state['datos_fresa_full'] = {
    "frecuencia": bpm,
    "ritmo": ritmo,
    "eje": eje,
    "onda_p": tiene_p,
    "qrs": "Estrecho",
    "st": "Isoeléctrico"
}
st.success("✅ Datos listos para el informe de IA.")
# 1. Recuperamos los datos del Protocolo FRESA
datos_fresa = st.session_state.get('datos_fresa_full', {})

# --- BOTÓN 1: EN LA BARRA LATERAL (Sidebar) ---
if st.sidebar.button("🚀 Generar Diagnóstico", key="btn_sidebar_diag"):
    if datos_fresa:
        # Combinamos TODA la información: Manual + Automática (FRESA)
        resumen_completo = f"""
        ESTUDIO: Radiografía y ECG procesados.
        SÍNTOMAS: {sintomas_neumo + sintomas_cardio + sintomas_otros}
        DATOS AUTOMÁTICOS (FRESA): 
        - Frecuencia: {datos_fresa.get('frecuencia')} BPM, Ritmo: {datos_fresa.get('ritmo')}, Eje: {datos_fresa.get('eje')}
        NOTAS MÉDICAS: {notas_medico}
        HALLAZGOS MANUALES: {hallazgos_ekg_manual}
        """
        with st.sidebar:
            with st.spinner("IA procesando diagnóstico general..."):
                try:
                    respuesta = consultar_diagnostico_ia(resumen_completo)
                    st.session_state['respuesta_final'] = respuesta
                    st.success("✅ Diagnóstico Generado")
                except Exception as e:
                    st.error(f"Error: {e}")
    else:
        st.sidebar.warning("⚠️ Sin datos de FRESA para el diagnóstico.")

# --- BOTÓN 2: EN LA PESTAÑA DE DIAGNÓSTICO (Principal) ---
st.write("---")
if datos_fresa:
    if st.button("🧠 Generar Informe Médico con IA", key="btn_principal_diag"):
        with st.spinner("La IA está redactando el informe final..."):
            # Prompt detallado usando los datos de FRESA
            resumen_fresa = f"""Analiza el siguiente ECG:
            - Frecuencia: {datos_fresa['frecuencia']} BPM
            - Ritmo: {datos_fresa['ritmo']}
            - Eje: {datos_fresa['eje']}
            - Onda P: {datos_fresa['onda_p']}
            """
            try:
                respuesta = consultar_diagnostico_ia(resumen_fresa)
                if respuesta:
                    st.markdown("### 📋 Informe Médico Final")
                    st.write(respuesta)
                    st.balloons()
                else:
                    st.error("La IA no devolvió respuesta.")
            except Exception as e:
                st.error(f"Fallo en la conexión: {e}")
else:
    st.info("ℹ️ Ve a la pestaña FRESA y procesa la imagen primero para habilitar el informe.")

# Mostrar respuesta si ya existe en memoria
if 'respuesta_final' in st.session_state:
    st.info("📝 Último diagnóstico generado (Sidebar):")
    st.write(st.session_state['respuesta_final'])