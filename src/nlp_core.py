import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem.snowball import SnowballStemmer

# Intentamos descargar las stopwords si no las tienes.
# Esto es una práctica defensiva para que el código funcione en cualquier PC.
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

class ProcesadorNLP:
    """
    Clase encargada de toda la limpieza de texto.
    Se basa en la lógica de tus laboratorios anteriores (Lab3p2).
    """
    
    def __init__(self, idioma="english"):
        # PASO 1: Configuración inicial
        # Cargamos las "stopwords" (palabras vacías como 'the', 'is', 'at')
        self.stop_words = set(stopwords.words(idioma))
        
        # Usamos SnowballStemmer como en tu Lab3p2. 
        # Es más agresivo y efectivo que Porter para este caso.
        self.stemmer = SnowballStemmer(idioma)
        
        # PASO 2: Compilación de Expresiones Regulares (Regex)
        # Compilamos aquí (en el __init__) para que se haga UNA sola vez al iniciar el programa.
        # Si lo hicieras dentro de la función, se recompilaría 5000 veces (lento).
        
        # Eliminamos puntuación y caracteres extraños
        self.re_punc = re.compile('[%s]' % re.escape(string.punctuation + "“”‘’–—"))
        # Eliminamos números (nos interesan las tramas, no los años ni cantidades)
        self.re_num = re.compile(r'\d+')
        # Eliminamos etiquetas HTML por si el dataset viene sucio (ej. <br>)
        self.re_html = re.compile(r'<.*?>') 
        
    def limpiar_texto(self, texto: str) -> str:
        """
        Pipeline principal: Recibe texto sucio -> Devuelve texto limpio y 'stemmed'.
        """
        # Validación de seguridad: si no es texto (es NaN o None), devolvemos vacío
        if not isinstance(texto, str):
            return ""
            
        # ETAPA 1: Normalización básica
        # Convertimos todo a minúsculas para que "Matrix" y "matrix" sean lo mismo.
        texto = texto.lower()
        
        # ETAPA 2: Limpieza con Regex
        # Reemplazamos HTML por espacios
        texto = self.re_html.sub(" ", texto)
        # Reemplazamos puntuación por espacios
        texto = self.re_punc.sub(" ", texto)
        # Eliminamos números
        texto = self.re_num.sub("", texto)
        
        # ETAPA 3: Tokenización
        # Dividimos el texto en una lista de palabras usando los espacios como separador
        tokens = texto.split()
        
        # ETAPA 4: Filtrado y Stemming (El núcleo del NLP)
        tokens_limpios = []
        for w in tokens:
            # Filtro A: ¿Es una stopword? (ej. "the") -> La ignoramos
            # Filtro B: ¿Es muy corta? (ej. "a") -> La ignoramos (len > 2)
            if w not in self.stop_words and len(w) > 2:
                # Si pasa los filtros, aplicamos Stemming (raíz de la palabra)
                # Ej: "running" -> "run"
                raiz = self.stemmer.stem(w)
                tokens_limpios.append(raiz)
        
        # ETAPA 5: Reconstrucción
        # Las librerías de ML (Scikit-Learn) esperan un solo string largo, no una lista.
        # Unimos los tokens con espacios.
        return " ".join(tokens_limpios)