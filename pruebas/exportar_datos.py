#convierte un dataset de ann-benchmarks (.hdf5) a base.bin y consultas.bin
#formato: int32 n, int32 d y luego n*d float32
#uso: python exportar_datos.py sift-128-euclidean.hdf5 200000
#     python exportar_datos.py fashion-mnist-784-euclidean.hdf5 60000
import sys
import numpy as np
import h5py

archivo = sys.argv[1]
n = int(sys.argv[2])

with h5py.File(archivo, "r") as f:
    base = np.ascontiguousarray(f["train"][:n], dtype=np.float32)
    consultas = np.ascontiguousarray(f["test"][:50], dtype=np.float32)

for nombre, x in (("base.bin", base), ("consultas.bin", consultas)):
    with open(nombre, "wb") as g:
        np.array(x.shape, dtype=np.int32).tofile(g)
        x.tofile(g)
    print(nombre, x.shape)
