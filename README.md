# Sistema de recomendación de películas basado en contenido

Proyecto de Aprendizaje Profundo (UVM). Autor: Luis Ángel Montes Vidals.

## Semana 14: `Recomendador_Peliculas_Semana14.ipynb`
Compara TF-IDF, LSA/SVD y Sentence-BERT sobre 120 películas, con interfaz
interactiva, filtro híbrido, Gradio y FAISS.

## Semana 15: `Recomendador_Avanzado_Semana15.ipynb`
Continuación del proyecto:
- Evaluación offline (`evaluator.py`): Precision, Recall, MAP y NDCG con
  intervalos de confianza.
- Indexación FAISS: HNSW32 e IVF-PQ, con latencia, recall y memoria.
- Fine-tuning de Sentence-BERT con MultipleNegativesRankingLoss.
- Explicaciones con Flan-T5 y dashboard en Gradio.
- Retos: híbrido (control con datos simulados) y auditoría de diversidad.

## Archivos
- `movies_dataset.csv`: catálogo de 120 películas (sinopsis breves
  redactadas para esta práctica, no las oficiales).
- `evaluator.py`: módulo de evaluación usado por el notebook de la Semana 15.

## Cómo ejecutarlo
1. Abre el notebook en Google Colab.
2. Activa la GPU: Entorno de ejecución > Cambiar tipo de entorno de ejecución.
3. Selecciona Entorno de ejecución > Ejecutar todas (requiere internet).

La relevancia de las consultas es una anotación por temas hecha a mano.
El benchmark de escala de FAISS usa vectores sintéticos.
