import streamlit as st
import pandas as pd
import numpy as np
import time
import sys
import os
from pathlib import Path

# Agregamos el path actual al sistema para poder importar módulos que están en src
sys.path.append(str(Path(__file__).parent))

# Configuración visual y de layout de la página en Streamlit
st.set_page_config(
    page_title="🎬 Recomendador de Películas - TF-IDF",
    page_icon="🎥",
    layout="wide",  # Pantalla completa
    initial_sidebar_state="expanded"  # Sidebar abierto por defecto
)

# Estilos personalizados para tarjetas de películas y título
st.markdown("""
<style>
    .main-title {
        text-align: center;
        color: #FF4B4B;
        font-size: 3em;
        margin-bottom: 0.5em;
    }
    .movie-card {
        background-color: #2d3748;
        border-radius: 10px;
        padding: 15px;
        margin: 10px 0;
        border-left: 5px solid #FF4B4B;
        color: white !important;
    }
    .movie-card h4 {
        color: white !important;
        margin: 0 0 10px 0;
    }
    .movie-card p {
        color: white !important;
        margin: 0;
    }
</style>
""", unsafe_allow_html=True)

# Título principal de la app
st.markdown('<h1 class="main-title">🎬 Sistema de Recomendación de Películas</h1>', unsafe_allow_html=True)
st.markdown('<p style="text-align: center; color: #666;">Basado en TF-IDF y similitud coseno</p>', unsafe_allow_html=True)

# -------------------- SIDEBAR --------------------
with st.sidebar:
    st.title("⚙️ Configuración")

    # Slider para elegir cuántas recomendaciones mostrar
    num_recomendaciones = st.slider(
        "Número de recomendaciones",
        min_value=5,
        max_value=20,
        value=10
    )

    st.markdown("---")
    st.markdown("### 🔍 Método de búsqueda")

    # Radio para elegir el tipo de búsqueda en el dataset
    metodo_busqueda = st.radio(
        "Selecciona cómo buscar películas:",
        ["Por título", "Por año", "Aleatorio"]
    )

    # Botón para limpiar selección previa
    if st.button("🔄 Limpiar selección"):
        if 'pelicula_id' in st.session_state:
            del st.session_state['pelicula_id']  # Quitamos la película guardada
        st.rerun()  # Recarga la app

# Retorna la ruta raíz del proyecto para cargar archivos correctamente
def get_root_path():
    current_file = Path(__file__)
    return current_file.parent.parent

# Cacheamos los datos para que no se carguen una y otra vez
@st.cache_data
def cargar_datos():
    try:
        from cargador import CargadorDatos
        from nlp_core import ProcesadorNLP
        
        # Verifica si ya existe un dataset limpio en caché
        root_path = get_root_path()
        cache_file = root_path / "dataset_limpio.csv"
        
        if cache_file.exists():
            # Cargar datos limpios
            df = pd.read_csv(cache_file)
            if 'plot_clean' in df.columns:
                df['plot_clean'] = df['plot_clean'].fillna("")  # Sin nulos
            return df
        else:
            # Si no hay caché, cargamos y procesamos desde cero
            cargador = CargadorDatos()
            dataset_path = root_path / "wiki_movie_plots_deduped.csv"

            if dataset_path.exists():
                cargador.nombre_archivo = str(dataset_path)

            # Cargar solo una muestra del dataset original
            df = cargador.cargar_y_filtrar(n_muestras=2000)

            # Limpieza NLP sobre la columna Plot
            nlp = ProcesadorNLP()
            df['plot_clean'] = df['Plot'].apply(nlp.limpiar_texto)

            # Guardar limpieza para futuros usos
            df[['Title', 'Release Year', 'Plot', 'plot_clean']].to_csv(cache_file, index=False)
            return df

    except Exception as e:
        st.error(f"Error al cargar datos: {e}")
        # Dataset pequeño por defecto si hay errores
        return pd.DataFrame({
            'Title': ['The Matrix', 'Inception', 'Titanic', 'Avatar'],
            'Release Year': [1999, 2010, 1997, 2009],
            'Plot': ['Plot 1', 'Plot 2', 'Plot 3', 'Plot 4'],
            'plot_clean': ['plot 1', 'plot 2', 'plot 3', 'plot 4']
        })

# Inicializa el motor y carga/entrena modelo TF-IDF con caché
@st.cache_resource
def inicializar_motor(_df):
    try:
        from motor import MotorRecomendacion
        motor = MotorRecomendacion()

        # Rutas del modelo y del archivo cacheado de similitudes
        root_path = get_root_path()
        motor.archivo_recomendaciones = str(root_path / "recomendaciones_lab6.txt")
        motor.archivo_modelo = str(root_path / "modelo_entrenado.pkl")

        # Entrenamos sobre la columna limpia
        motor.entrenar(_df, 'plot_clean')

        # Si no hay archivo de recomendaciones, lo creamos
        if not os.path.exists(motor.archivo_recomendaciones):
            with st.spinner("Generando recomendaciones pre-calculadas..."):
                motor.generar_archivo_cache(top_n=10)

        return motor

    except Exception as e:
        st.error(f"Error al inicializar motor: {e}")
        return None

# -------------------- CARGA DE DATOS Y MOTOR --------------------
with st.spinner("Cargando datos..."):
    df = cargar_datos()
    motor = inicializar_motor(df)

if df.empty:
    st.error("No se pudieron cargar los datos correctamente.")
    st.stop()

# -------------------- ESTADÍSTICAS DEL DATASET --------------------
col1, col2, col3 = st.columns(3)
with col1:
    st.metric("🎥 Películas", len(df))
with col2:
    st.metric("📅 Año más antiguo", int(df['Release Year'].min()))
with col3:
    st.metric("📅 Año más reciente", int(df['Release Year'].max()))

st.markdown("---")

# -------------------- SECCIÓN PRINCIPAL --------------------
col_left, col_right = st.columns([1, 2])

with col_left:
    st.subheader("🔍 Buscar Película")

    resultados = pd.DataFrame()

    # Filtro principal según el método de búsqueda elegido
    if metodo_busqueda == "Por título":
        query = st.text_input("Escribe el título:", placeholder="Matrix, Titanic...")
        if query:
            resultados = df[df['Title'].str.contains(query, case=False, na=False)]

    elif metodo_busqueda == "Por año":
        year = st.number_input("Año de lanzamiento:", min_value=1900, max_value=2024, value=2000)
        resultados = df[df['Release Year'] == year]

    else:  # Búsqueda aleatoria
        if st.button("🎲 Película aleatoria"):
            resultados = df.sample(5)

    # Si hay resultados, mostramos lista para seleccionar alguna
    if not resultados.empty:
        st.markdown(f"**Encontradas {len(resultados)} películas:**")

        opciones_peliculas = []
        indices_peliculas = []

        # Convertimos las filas en opciones para el select
        for idx, row in resultados.head(20).iterrows():
            opciones_peliculas.append(f"{row['Title']} ({int(row['Release Year'])})")
            indices_peliculas.append(idx)

        # Dropdown con las películas encontradas
        if opciones_peliculas:
            pelicula_seleccionada_idx = st.selectbox(
                "Selecciona una película:",
                range(len(opciones_peliculas)),
                format_func=lambda x: opciones_peliculas[x] # Muestra el texto bonito
            )

            id_seleccionado = indices_peliculas[pelicula_seleccionada_idx]
            pelicula = df.iloc[id_seleccionado]

            # Mostrar detalles
            st.markdown("### 🎥 Película Seleccionada")
            st.markdown(f"**Título:** {pelicula['Title']}")
            st.markdown(f"**Año:** {int(pelicula['Release Year'])}")

            # Preview de la trama
            with st.expander("📖 Ver trama"):
                st.write(pelicula['Plot'][:500] + "..." if len(str(pelicula['Plot'])) > 500 else pelicula['Plot'])

            # Botón que activa las recomendaciones
            if st.button("🎯 Obtener Recomendaciones", type="primary"):
                st.session_state['pelicula_id'] = id_seleccionado
                st.session_state['pelicula_titulo'] = pelicula['Title']
                st.rerun()
    else:
        # Si no hay resultados todavía, mostramos mensaje útil
        if metodo_busqueda != "Aleatorio" or not st.button("🎲 Película aleatoria"):
            st.info("👈 Usa los filtros para buscar películas")

# -------------------- SECCIÓN DE RESULTADOS DE RECOMENDACIÓN --------------------
with col_right:
    st.subheader("📊 Recomendaciones")

    # Solo mostramos si ya hay película seleccionada
    if 'pelicula_id' in st.session_state:
        pelicula_id = st.session_state['pelicula_id']
        pelicula_titulo = st.session_state['pelicula_titulo']

        st.markdown(f"### Similares a: **{pelicula_titulo}**")

        # Llamada al motor recomendador
        with st.spinner("Buscando películas similares..."):
            recomendaciones = motor.recomendar(pelicula_id, top_n=num_recomendaciones)

        if recomendaciones:
            # Métricas estadísticas de calidad
            col_met1, col_met2 = st.columns(2)
            with col_met1:
                st.metric("🎯 Mejor similitud", f"{recomendaciones[0][2]:.1%}")
            with col_met2:
                avg_score = np.mean([r[2] for r in recomendaciones])
                st.metric("📈 Promedio", f"{avg_score:.1%}")

            st.markdown("---")

            # Recorremos la lista de recomendaciones y las mostramos en tarjetas
            for i, (titulo, anio, score) in enumerate(recomendaciones, 1):
                with st.container():
                    st.markdown(f"""
                    <div class="movie-card">
                        <h4>#{i} {titulo} ({int(anio)})</h4>
                        <p><strong>Similitud:</strong> {score:.1%}</p>
                    </div>
                    """, unsafe_allow_html=True)

                    # Barra visual de similitud
                    st.progress(float(score))

                    # Información extendida del plot
                    with st.expander(f"Ver detalles"):
                        pelicula_info = df[df['Title'] == titulo]
                        if not pelicula_info.empty:
                            plot_text = str(pelicula_info.iloc[0]['Plot'])
                            st.write(f"**Trama:** {plot_text[:300]}..." if len(plot_text) > 300 else f"**Trama:** {plot_text}")
                        else:
                            st.write("Información no disponible")
        else:
            st.warning("No se pudieron generar recomendaciones.")
    else:
        # Estado inicial antes de seleccionar película
        st.info("💡 Selecciona una película a la izquierda para ver recomendaciones")

        # Muestra aleatoria de películas como referencia
        st.markdown("#### 🎭 Películas en la base:")
        if not df.empty:
            for _, row in df.sample(min(5, len(df))).iterrows():
                st.markdown(f"- **{row['Title']}** ({int(row['Release Year'])})")

# -------------------- PIE DE PÁGINA --------------------
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #666;">
    <p>🎓 Proyecto de Recuperación de Información | TF-IDF & Similitud Coseno</p>
</div>
""", unsafe_allow_html=True)
