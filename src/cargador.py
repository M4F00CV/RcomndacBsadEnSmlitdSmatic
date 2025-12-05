import pandas as pd
import kagglehub
import os

class CargadorDatos:
    def __init__(self):
        # Ahora definimos el nombre exacto del archivo que moviste
        self.nombre_archivo = "wiki_movie_plots_deduped.csv"
        self.ruta_dataset = None
    
    def obtener_ruta(self):
        """
        Lógica inteligente: Primero busca en local, si no está, descarga.
        """
        # 1. ¿Está el archivo justo aquí, en la carpeta del proyecto?
        if os.path.exists(self.nombre_archivo):
            print(f"--- 📂 Archivo encontrado localmente: {self.nombre_archivo} ---")
            return self.nombre_archivo
            
        # 2. Si no está, intentamos descargarlo con Kaggle
        print("--- ⬇️ No se encontró localmente. Intentando descargar con KaggleHub ---")
        path_folder = kagglehub.dataset_download("jrobischon/wikipedia-movie-plots")
        
        for file in os.listdir(path_folder):
            if file.endswith(".csv"):
                return os.path.join(path_folder, file)
        
        raise FileNotFoundError("No se encontró el .csv ni localmente ni en Kaggle.")

    def cargar_y_filtrar(self, n_muestras=None):
        """
        Carga los datos.
        n_muestras: Si es None, carga TODO. Si es un número, hace muestreo.
        """
        self.ruta_dataset = self.obtener_ruta()
            
        print(f"--- 📖 Leyendo CSV... ---")
        df = pd.read_csv(self.ruta_dataset)
        print(f"📊 Registros crudos totales: {len(df)}")

        # --- FILTROS ---
        df = df[['Title', 'Release Year', 'Plot', 'Origin/Ethnicity']]
        # Filtramos por idioma (Origen Americano/Británico) para que el NLP funcione bien
        df = df[df['Origin/Ethnicity'].isin(['American', 'British'])]
        df = df.dropna(subset=['Plot', 'Title'])
        
        # --- MUESTREO ---
        # Solo recortamos si n_muestras TIENE UN VALOR (no es None)
        if n_muestras is not None and len(df) > n_muestras:
            print(f"✂️ Reduciendo dataset a {n_muestras} películas...")
            df = df.sample(n=n_muestras, random_state=42)
        else:
            print(f"🚀 Usando el dataset COMPLETO ({len(df)} películas).")
        
        df = df.reset_index(drop=True)
        return df