"""Evaluador offline de recomendadores: P@K, R@K, MAP@K y NDCG@K."""
import time  # Mide el tiempo de cada consulta

import numpy as np  # Cálculos numéricos
import pandas as pd  # Tablas de resultados


class RecommenderEvaluator:
    """Calcula métricas de ranking sobre consultas anotadas."""

    def __init__(self, ground_truth):
        """ground_truth: dict {título_consulta: set(títulos_relevantes)}."""
        # Guarda las anotaciones de relevancia
        self.ground_truth = ground_truth

    def _relevantes(self, query):
        """Relevantes de una consulta (vacío si no está anotada)."""
        # Devuelve el conjunto de películas relevantes de la consulta
        return self.ground_truth.get(query, set())

    def precision_at_k(self, recommended, query, k=5):
        """Proporción de relevantes entre las k primeras recomendadas."""
        # Toma solo las primeras k recomendaciones
        rec_k = list(recommended)[:k]
        # Obtiene el conjunto de relevantes
        rel = self._relevantes(query)
        # Sin recomendaciones o sin relevantes, la métrica vale 0
        if not rec_k or not rel:
            return 0.0
        # Cuenta cuántas recomendadas son relevantes
        aciertos = sum(1 for item in rec_k if item in rel)
        # Divide entre k, como define la guía
        return aciertos / k

    def recall_at_k(self, recommended, query, k=5):
        """Proporción de todos los relevantes que aparecen en el top-k."""
        # Toma solo las primeras k recomendaciones
        rec_k = list(recommended)[:k]
        # Obtiene el conjunto de relevantes
        rel = self._relevantes(query)
        # Sin relevantes no se puede calcular el recall
        if not rel:
            return 0.0
        # Cuenta cuántas recomendadas son relevantes
        aciertos = sum(1 for item in rec_k if item in rel)
        # Divide entre el total de relevantes
        return aciertos / len(rel)

    def average_precision_at_k(self, recommended, query, k=5):
        """Precisión promedio en cada posición donde hay un acierto."""
        # Toma solo las primeras k recomendaciones
        rec_k = list(recommended)[:k]
        # Obtiene el conjunto de relevantes
        rel = self._relevantes(query)
        # Sin relevantes la métrica vale 0
        if not rel:
            return 0.0
        # Contador de aciertos acumulados
        aciertos = 0
        # Suma de las precisiones en los puntos de acierto
        suma = 0.0
        # Recorre el ranking posición por posición (desde 1)
        for pos, item in enumerate(rec_k, start=1):
            # Solo cuentan las posiciones con una película relevante
            if item in rel:
                # Suma un acierto
                aciertos += 1
                # Precisión acumulada hasta esta posición
                suma += aciertos / pos
        # Normaliza por el máximo de aciertos posibles en el top-k
        return suma / min(len(rel), k)

    def dcg_at_k(self, recommended, query, k=5):
        """Ganancia acumulada con descuento logarítmico por posición."""
        # Toma solo las primeras k recomendaciones
        rec_k = list(recommended)[:k]
        # Obtiene el conjunto de relevantes
        rel = self._relevantes(query)
        # Suma 1 / log2(posición + 1) por cada acierto
        return sum(1.0 / np.log2(pos + 1)
                   for pos, item in enumerate(rec_k, start=1)
                   if item in rel)

    def ndcg_at_k(self, recommended, query, k=5):
        """DCG dividido entre el DCG ideal (todos los relevantes arriba)."""
        # Calcula el DCG del ranking recibido
        dcg = self.dcg_at_k(recommended, query, k)
        # Cantidad de relevantes que caben en el top-k
        n_rel = min(len(self._relevantes(query)), k)
        # Sin relevantes no existe un ranking ideal
        if n_rel == 0:
            return 0.0
        # DCG ideal: los n_rel relevantes en las primeras posiciones
        idcg = sum(1.0 / np.log2(pos + 1) for pos in range(1, n_rel + 1))
        # Normaliza para obtener un valor entre 0 y 1
        return dcg / idcg

    def evaluate_per_query(self, rec_fn, k=5):
        """Evalúa un modelo y devuelve una fila de métricas por consulta."""
        # Lista donde se guardan los resultados de cada consulta
        filas = []
        # Recorre todas las consultas anotadas
        for query in self.ground_truth:
            # Mide el tiempo de recomendación
            t0 = time.perf_counter()
            # Pide al modelo su top-k
            recs = rec_fn(query, top_k=k)
            # Convierte el tiempo a milisegundos
            ms = (time.perf_counter() - t0) * 1000
            # Guarda las métricas de esta consulta
            filas.append({
                'consulta': query,
                'P@K': self.precision_at_k(recs, query, k),
                'R@K': self.recall_at_k(recs, query, k),
                'MAP@K': self.average_precision_at_k(recs, query, k),
                'NDCG@K': self.ndcg_at_k(recs, query, k),
                'ms': ms,
            })
        # Devuelve una tabla indexada por consulta
        return pd.DataFrame(filas).set_index('consulta')

    def evaluate_model(self, rec_fn, k=5):
        """Devuelve el promedio de cada métrica sobre todas las consultas."""
        # Calcula las métricas por consulta y las promedia
        return self.evaluate_per_query(rec_fn, k).mean()

    @staticmethod
    def bootstrap_ci(valores, n_boot=2000, seed=0):
        """Intervalo de confianza del 95% para la media (bootstrap)."""
        # Generador reproducible
        rng = np.random.default_rng(seed)
        # Convierte a arreglo de NumPy
        valores = np.asarray(valores, dtype=float)
        # Remuestrea con reemplazo y calcula la media de cada muestra
        medias = [rng.choice(valores, size=len(valores)).mean()
                  for _ in range(n_boot)]
        # Devuelve los percentiles 2.5 y 97.5
        return tuple(np.percentile(medias, [2.5, 97.5]))
