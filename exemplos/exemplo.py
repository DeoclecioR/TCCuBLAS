"""
Exemplo de uso da TCCuBLAS em um projeto Python.

Requisitos no seu projeto: NumPy, os arquivos `tccublas.py` e a biblioteca
compilada (`libTCCuBLAS.dll` no Windows, `libTCCuBLAS.so` no Linux) na mesma
pasta, e as bibliotecas cuBLAS do CUDA 12 acessiveis (no Windows, defina a
variavel CUDA_PATH; o binding registra a pasta bin sozinho).

Aqui, para rodar de dentro do repositorio, a pasta pai entra no caminho de
importacao. No seu projeto, copie os dois arquivos para uma pasta e use:

    sys.path.insert(0, "caminho/para/a/pasta")
    import tccublas
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import tccublas  # noqa: E402

rng = np.random.default_rng(0)
dims = [50, 5, 100, 10]    # A1 50x5, A2 5x100, A3 100x10
matrizes = [rng.random((dims[i], dims[i + 1]), dtype=np.float32) for i in range(3)]

# Ordem de multiplicacao (nao usa a GPU).
custo, _ = tccublas.calcular_ordem(dims)
print("ordem otima      :", tccublas.parentizacao(dims), f"({custo} multiplicacoes escalares)")
custo_ing, _ = tccublas.calcular_ordem(dims, "esquerda_direita")
print("esquerda->direita:", tccublas.parentizacao(dims, "esquerda_direita"),
      f"({custo_ing} multiplicacoes escalares)")

# Cadeia na GPU (ordem otima por padrao).
resultado, tempos = tccublas.multiplicar_cadeia(matrizes)
esperado = matrizes[0] @ matrizes[1] @ matrizes[2]
print("resultado:", resultado.shape, resultado.dtype,
      "| confere com NumPy:", np.allclose(resultado, esperado, rtol=1e-5, atol=1e-4))
print("tempos (ms):", {k: round(v, 4) for k, v in tempos.items() if k.endswith("_ms")})

# Operacoes entre duas matrizes.
a, b = matrizes[0], matrizes[1]
soma, _ = tccublas.somar(a, a)
produto, _ = tccublas.multiplicar(a, b)
print("somar:", soma.shape, "| multiplicar:", produto.shape)
