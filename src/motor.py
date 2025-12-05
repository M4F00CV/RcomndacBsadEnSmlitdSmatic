from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np
import pandas as pd
import os
import time
import pickle # [NUEVO] Librería para guardar objetos binarios

class MotorRecomendacion:
    def __init__(self):
        self.matriz_tfidf = None
        self.vectorizador = None
        self.datos = None
        self.normas = None 
        
        # Archivos de Cache
        self.archivo_recomendaciones = "recomendaciones_lab6.txt"
        self.archivo_modelo = "modelo_entrenado.pkl" # [NUEVO] Aquí guardaremos el cerebro
        
        # Cache en RAM
        self.cache_recomendaciones = {} 

    def entrenar(self, df_datos, columna_texto_procesado):
        """
        Lógica optimizada:
        1. Intenta cargar el modelo matemático ya entrenado del disco (.pkl).
        2. Si no existe, lo calcula (fit_transform) y lo guarda para la próxima.
        """
        self.datos = df_datos
        
        # --- INTENTO DE CARGA RAPIDA ---
        if os.path.exists(self.archivo_modelo):
            print(f"⚡ Cargando modelo entrenado desde '{self.archivo_modelo}'...")
            try:
                with open(self.archivo_modelo, 'rb') as f:
                    paquete = pickle.load(f)
                    # Restauramos las variables clave
                    self.vectorizador = paquete['vectorizador']
                    self.matriz_tfidf = paquete['matriz']
                    self.normas = paquete['normas']
                
                print(f"✅ Modelo cargado en RAM. Dimensiones: {self.matriz_tfidf.shape}")
                # Si cargamos el modelo, también intentamos cargar las recomendaciones
                self.cargar_cache_si_existe()
                return # Salimos, ya no hay nada que calcular
            except Exception as e:
                print(f"⚠️ Error cargando modelo: {e}. Se re-entrenará desde cero.")

        # --- CÁLCULO DESDE CERO (Si no hay cache) ---
        print("--- 🧠 Entrenando Modelo Vectorial (TF-IDF) ---")
        
        self.vectorizador = TfidfVectorizer(min_df=2, max_df=0.9)
        self.matriz_tfidf = self.vectorizador.fit_transform(df_datos[columna_texto_procesado])
        
        print(f"✅ Matriz generada: {self.matriz_tfidf.shape}")
        
        print("📐 Pre-calculando normas de vectores...")
        self.normas = np.linalg.norm(self.matriz_tfidf.toarray(), axis=1)
        
        # --- GUARDADO DEL MODELO ---
        print(f"💾 Guardando modelo en '{self.archivo_modelo}'...")
        paquete_a_guardar = {
            'vectorizador': self.vectorizador,
            'matriz': self.matriz_tfidf,
            'normas': self.normas
        }
        with open(self.archivo_modelo, 'wb') as f:
            pickle.dump(paquete_a_guardar, f)
        
        # Intentamos cargar recomendaciones (si existieran de una ejecución previa)
        self.cargar_cache_si_existe()

    def cargar_cache_si_existe(self):
        """Lee el archivo de texto de recomendaciones."""
        if not os.path.exists(self.archivo_recomendaciones):
            return

        print(f"⚡ Cargando caché de recomendaciones desde '{self.archivo_recomendaciones}'...")
        try:
            with open(self.archivo_recomendaciones, 'r') as f:
                for linea in f:
                    partes = linea.strip().split()
                    if len(partes) >= 3:
                        q_id = int(partes[0])
                        doc_id = int(partes[1])
                        score = float(partes[2])
                        
                        if q_id not in self.cache_recomendaciones:
                            self.cache_recomendaciones[q_id] = []
                        self.cache_recomendaciones[q_id].append((doc_id, score))
            print(f"✅ Recomendaciones indexadas: {len(self.cache_recomendaciones)}")
        except Exception as e:
            print(f"⚠️ Error cargando caché txt: {e}")

    def generar_archivo_cache(self, top_n=5):
        """Genera el archivo txt de recomendaciones (Calculo pesado)."""
        print(f"\n⚙️ GENERANDO ARCHIVO DE RECOMENDACIONES (Esto puede tardar)...")
        n_peliculas = self.matriz_tfidf.shape[0]
        resultados_totales = []
        
        start = time.time()
        
        for i in range(n_peliculas):
            if i % 100 == 0:
                print(f"Procesando película {i}/{n_peliculas}...", end='\r')
            
            # Lógica manual Lab 6
            vec_a = self.matriz_tfidf[i].toarray()
            dot_product = self.matriz_tfidf.dot(vec_a.T).flatten()
            norm_a = self.normas[i]
            epsilon = 1e-8
            denominador = (norm_a * self.normas) + epsilon
            similitudes = dot_product / denominador
            
            indices = similitudes.argsort()[-(top_n+1):-1][::-1]
            
            for idx_similiar in indices:
                score = similitudes[idx_similiar]
                linea = f"{i} {idx_similiar} {score:.6f}\n"
                resultados_totales.append(linea)
                
                if i not in self.cache_recomendaciones:
                    self.cache_recomendaciones[i] = []
                self.cache_recomendaciones[i].append((idx_similiar, score))

        with open(self.archivo_recomendaciones, 'w') as f:
            f.writelines(resultados_totales)
            
        print(f"\n💾 Archivo '{self.archivo_recomendaciones}' generado en {time.time()-start:.1f}s.")

    def recomendar(self, indice_pelicula, top_n=10):
        # 1. Usar Caché
        if indice_pelicula in self.cache_recomendaciones:
            recs_guardadas = self.cache_recomendaciones[indice_pelicula]
            resultado = []
            for doc_id, score in recs_guardadas[:top_n]:
                if doc_id < len(self.datos):
                    fila = self.datos.iloc[doc_id]
                    titulo = fila['Title']
                    anio = fila['Release Year']
                    resultado.append((titulo, anio, score))
            return resultado

        # 2. Cálculo en vivo
        print("(Calculando en tiempo real...)")
        vec_a = self.matriz_tfidf[indice_pelicula].toarray()
        dot_product = self.matriz_tfidf.dot(vec_a.T).flatten()
        norm_a = self.normas[indice_pelicula]
        denominador = (norm_a * self.normas) + 1e-8
        similitudes = dot_product / denominador
        
        indices = similitudes.argsort()[-(top_n+1):-1][::-1]
        
        resultado = []
        for i in indices:
            fila = self.datos.iloc[i]
            titulo = fila['Title']
            anio = fila['Release Year']
            score = similitudes[i]
            resultado.append((titulo, anio, score))
            
        return resultado