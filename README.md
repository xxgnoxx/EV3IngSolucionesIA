# EV3IngSolucionesIA 
Repositorio que contiene la API de carga de datos, conectándose a la API de Supabase. La API está subida a Render utilizando este repositorio, accesible desde "https://gestioniaapi.onrender.com/"  

# Estructura  
├──data = Datos relacionados a Grafana  
├──README.md = Archivo readme  
├──EV3Agentes.py = Script con agentes  
├──prometheus.yml = Archivo de configuración de Prometheus

# Instrucciones de instalación (ejecución local)  
1. Clonar el repositorio (git clone https://github.com/xxgnoxx/EV3IngSolucionesIA)   
2. Descargar Prometheus y arrastrar el archivo .exe a la carpeta de trabajo (no incluido por límites de tamaño)  
3. Asegurar que la variable de entorno LLM_API_KEY (clave de API para LLM) esté presente
4. Ejecutar el archivo EV3_Agentes.py
