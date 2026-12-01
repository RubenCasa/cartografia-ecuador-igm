# Análisis cartográfico del Ecuador (Base IGM 1:1'000.000)

Proyecciones, mapas temáticos y mapa de flujos con Python (GeoPandas, Folium).

**Ejecutar en Google Colab:** https://colab.research.google.com/drive/16gLgBEssqyQP4XgL2tkzTM5rMRzfu7gK
(el notebook descarga los datos de este repositorio automáticamente; no hay que subir archivos).

- `analisis_cartografico_ecuador.ipynb`: notebook principal (Colab o Jupyter).
- `datos/`: shapefiles del IGM (poblado_p, via_ruta_l, isla_a, limite_administrativo_l, aeropuerto_p), edición 2024.
- `verificacion/generar_figuras.py`: réplica en numpy/matplotlib de los cálculos (sin GeoPandas) que generó las figuras del informe.
- `figuras/`: figuras y resultados numéricos del informe.

Fuente de datos: Geoportal IGM – Cartografía de libre acceso, https://www.geoportaligm.gob.ec

Nota: los flujos son potenciales (modelo gravitacional con datos del IGM), no observados.
