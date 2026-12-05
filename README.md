# Reemplazo de HNSW por TBSG en USearch

Proyecto final de Estructuras de Datos Avanzadas (UCSP).
Autor: Rodrigo Andre Fuentes Romero.

Se reemplaza el índice HNSW de [USearch](https://github.com/unum-cloud/usearch) v2.26.6 por TBSG
(Tree-based Search Graph, Fan et al., 2022, arXiv 2201.03237) y se comparan los dos en SIFT 1M y Fashion-MNIST.

## Archivos propios

| Archivo | Contenido |
|---|---|
| `usearch/include/usearch/index_tbsg.hpp` | Estructura TBSG: árbol, grafo NN-Descent, poda, búsqueda, `save` y `load` |
| `usearch/include/usearch/index_dense.hpp` | Archivo original de USearch con 6 líneas agregadas: con `-DUSE_TBSG` el tipo `index_dense_t` es TBSG y sin esa opción es HNSW |
| `experimentos/experiment.cpp` | Programa de prueba (modos `build`, `benchmark`, `search`, `info`) que usa solo `index_dense_t` |
| `pruebas/exportar_datos.py` | Convierte los archivos HDF5 de ANN-Benchmarks a `base.bin` y `consultas.bin` |
| `CMakeLists.txt` | Compila `experiment_hnsw` y `experiment_tbsg` |
| `resultados/` | CSV con los resultados |

El resto de `usearch/` es el código original de USearch v2.26.6.

## Compilar

Con CMake:

```
cmake -B build -G "MinGW Makefiles"
cmake --build build
```

O con g++ (MSYS2 UCRT64 en Windows):

```
g++ -O3 -march=native -std=c++17 -static -Iusearch/include experimentos/experiment.cpp -o experiment_hnsw
g++ -O3 -march=native -std=c++17 -static -DUSE_TBSG -Iusearch/include experimentos/experiment.cpp -o experiment_tbsg
```

## Datos

Los datasets no están en el repositorio porque superan el límite de GitHub (100 MB por archivo).
Se descargan de ANN-Benchmarks:

- http://ann-benchmarks.com/sift-128-euclidean.hdf5
- http://ann-benchmarks.com/fashion-mnist-784-euclidean.hdf5

Y se convierten (necesita `numpy` y `h5py`). El script toma la base completa y las primeras 50 consultas del conjunto de prueba:

```
cd datos/sift
python ../../pruebas/exportar_datos.py sift-128-euclidean.hdf5 1000000
cd ../fashion_mnist
python ../../pruebas/exportar_datos.py fashion-mnist-784-euclidean.hdf5 60000
```

## Ejecutar

Desde la carpeta raíz del proyecto:

```
experiment_tbsg benchmark sift            (construye, guarda el índice y mide ef 50, 64, 100, 200)
experiment_tbsg build sift                (solo construye y guarda en indices/)
experiment_tbsg search sift 7 50 64       (consulta 7, K = 50, ef = 64, con el índice guardado)
experiment_tbsg info sift
```

Lo mismo con `experiment_hnsw`. Los resultados se guardan en `resultados/<dataset>_<METODO>.csv`.

## Resultados (ef = 64, K = 50, 50 consultas, un hilo)

| Dataset | Método | Recall@50 | Indexado (s) | Consulta (ms) | Memoria (MB) |
|---|---|---|---|---|---|
| SIFT 1M | USearch + HNSW | 0.928 | 624.5 | 0.662 | 1065.0 |
| SIFT 1M | USearch + TBSG | 0.952 | 358.9 | 0.385 | 799.9 |
| Fashion-MNIST | USearch + HNSW | 0.992 | 33.4 | 0.400 | 285.7 |
| Fashion-MNIST | USearch + TBSG | 0.998 | 74.2 | 0.548 | 205.0 |
