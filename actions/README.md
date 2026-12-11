# Optimización de portafolios de inversión

## Objetivo del proyecto

Analizar datos históricos de un conjunto de acciones para construir y comparar portafolios de inversión según su rentabilidad esperada y su riesgo. El proyecto busca mostrar cómo cambia la distribución de los activos al ajustar la tolerancia al riesgo y cómo se puede seleccionar una cartera de menor varianza.

## Metodología

El notebook `main.ipynb` descarga precios ajustados de diez acciones y del S&P 500 mediante Yahoo Finance. A partir de los precios mensuales calcula los retornos y la matriz de covarianza, que se utilizan para estimar la rentabilidad y el riesgo de cada portafolio.

Con `gurobipy` se optimizan portafolios para maximizar una función que combina rentabilidad y riesgo, y se calcula también un portafolio de mínima varianza. Los resultados se representan en gráficos de riesgo frente a rentabilidad y se exportan a un archivo Excel.

## Herramientas

- Python
- pandas y NumPy para el procesamiento y análisis de datos
- yfinance para obtener precios históricos
- Gurobi (`gurobipy`) para la optimización
- Matplotlib para visualizar los resultados
- openpyxl para trabajar con archivos Excel