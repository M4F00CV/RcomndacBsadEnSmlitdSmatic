@echo off
echo Instalando dependencias...
pip install -r requirements.txt

echo Descargando recursos NLTK...
python -c "import nltk; nltk.download('stopwords')"

echo ¡Instalación completada!
echo Para ejecutar la aplicación: streamlit run app.py
pause