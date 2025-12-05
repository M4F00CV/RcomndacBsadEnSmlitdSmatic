from cargador import CargadorDatos
from nlp_core import ProcesadorNLP
from motor import MotorRecomendacion
import time
import os
import pandas as pd

# Nombre del archivo donde guardaremos los datos ya limpios
ARCHIVO_CACHE = "dataset_limpio.csv"

def obtener_datos_procesados():
    # --- ESCENARIO A: YA TENEMOS LOS DATOS PROCESADOS ---
    if os.path.exists(ARCHIVO_CACHE):
        print(f"\n⚡ Cache detectado: '{ARCHIVO_CACHE}'. Cargando datos procesados...")
        
        # Leemos el CSV. Importante: asegurarnos que los nulos se lean como strings vacíos
        df = pd.read_csv(ARCHIVO_CACHE)
        
        # A veces al guardar/cargar, Pandas convierte strings vacíos en NaN. Lo corregimos:
        df['plot_clean'] = df['plot_clean'].fillna("")
        
        print(f"✅ Datos cargados en {time.process_time():.2f}s. Total: {len(df)} películas.")
        return df

    # --- ESCENARIO B: PRIMERA VEZ (O CACHÉ BORRADO) ---
    print(f"\n🐢 No existe caché. Iniciando procesamiento completo (esto tardará un poco)...")
    
    # 1. Cargar datos crudos
    cargador = CargadorDatos()
    df = cargador.cargar_y_filtrar() # Sin límite, carga todo
    
    # 2. Aplicar NLP (La parte lenta)
    print("--- 🧹 Aplicando limpieza NLP a todas las tramas... ---")
    nlp = ProcesadorNLP()
    start_nlp = time.time()
    
    # Aplicamos la limpieza
    df['plot_clean'] = df['Plot'].apply(nlp.limpiar_texto)
    
    print(f"Limpieza terminada en {time.time() - start_nlp:.2f} segundos.")
    
    # 3. Guardar en caché para la próxima
    print(f"💾 Guardando resultados en '{ARCHIVO_CACHE}' para el futuro...")
    
    # Guardamos solo lo necesario para no ocupar mucho espacio
    columnas_a_guardar = ['Title', 'Release Year', 'Plot', 'plot_clean']
    df[columnas_a_guardar].to_csv(ARCHIVO_CACHE, index=False)
    
    return df

def main():
    start_total = time.time()
    
    # --- FASE 1 & 2: OBTENCIÓN DE DATOS (Con Caché) ---
    # Toda la lógica compleja se movió a la función de arriba
    df = obtener_datos_procesados()
    
    # --- FASE 3: MODELADO VECTORIAL ---
    # Esto siempre hay que hacerlo porque la matriz TF-IDF vive en memoria RAM,
    # aunque cargarla desde el texto limpio es muy rápido.
    motor = MotorRecomendacion()
    motor.entrenar(df, 'plot_clean')
    
    if not os.path.exists("recomendaciones_lab6.txt"):
        print("\n⚠️ No se encontró el archivo de recomendaciones pre-calculadas.")
        print("Generarlo acelerará las búsquedas futuras, pero tomará unos minutos.")
        respuesta = input("¿Quieres generarlo ahora? (s/n): ")
        if respuesta.lower() == 's':
            motor.generar_archivo_cache(top_n=10)
    
    print(f"\n🚀 Sistema listo para usar. (Tiempo total de arranque: {time.time() - start_total:.2f}s)")
    
    # --- FASE 4: INTERFAZ ---
    while True:
        print("\n" + "="*50)
        print(" 🎬 SISTEMA RECOMENDADOR DE PELÍCULAS (TF-IDF) 🎬")
        print("="*50)
        
        consulta = input("Buscar película (o 'salir'): ").lower().strip()
        if consulta == 'salir':
            break
        
        # Búsqueda parcial
        resultados = df[df['Title'].str.lower().str.contains(consulta, na=False)]
        
        if len(resultados) == 0:
            print("❌ No encontré películas con ese nombre.")
            continue
            
        # Mostrar opciones
        print(f"\nEncontré {len(resultados)} coincidencias:")
        # Limitamos a 5 para no saturar la pantalla
        for idx, row in resultados.head(5).iterrows():
            print(f"[{idx}] {row['Title']} ({row['Release Year']})")
            
        try:
            seleccion = input("\nElige el ID [número] de la película base: ")
            id_elegido = int(seleccion)
            
            # Validación extra: ¿El ID está en el índice del DataFrame?
            if id_elegido not in df.index:
                print("⚠️ Ese ID no está en la lista mostrada.")
                continue

            titulo_elegido = df.loc[id_elegido, 'Title']
            print(f"\n🔎 Analizando tramas similares a: '{titulo_elegido}'...")
            
            # --- FASE 5: RECOMENDACIÓN ---
            # Pedimos 10 recomendaciones
            recs = motor.recomendar(id_elegido, top_n=10)
            
            print("-" * 65)
            print(f"Top 10 Recomendaciones:")
            print("-" * 65)
            
            # AQUÍ ESTABA EL ERROR: Ahora desempaquetamos 3 variables
            for i, (titulo, anio, score) in enumerate(recs, 1):
                
                # Combinamos Título y Año
                nombre_completo = f"{titulo} ({anio})"
                
                # Barra visual
                barra = "█" * int(score * 20) 
                
                # Imprimimos con formato alineado
                print(f"{i}. {nombre_completo:<50} | {barra} {score:.1%}")
                
        except ValueError as e:
            # Imprimimos el error real para saber qué pasa si falla de nuevo
            print(f"⚠️ Error de formato: {e}")
        except Exception as e:
            print(f"⚠️ Error inesperado: {e}")

if __name__ == "__main__":
    main()