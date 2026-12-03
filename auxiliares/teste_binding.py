"""
Testes do binding Python da TCCuBLAS (sem dependencia de pytest).

Execucao (com a biblioteca ja compilada na pasta TCCuBLAS, e a partir dela):
    python auxiliares/teste_binding.py

Cada teste compara a TCCuBLAS com o NumPy ou verifica o comportamento esperado
(erros, entradas nao alteradas, conversao de tipo). Sai com codigo != 0 se algum
teste falhar.
"""

import ctypes
import gc
import os
import sys
import tempfile
import threading
import traceback

import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))   # TCCuBLAS/auxiliares
sys.path.insert(0, os.path.dirname(AQUI))           # TCCuBLAS: binding e biblioteca
sys.path.insert(0, AQUI)

import tccublas  # noqa: E402
from gerar_matrizes_txt import gerar_matrizes  # noqa: E402

RNG = np.random.default_rng(123)


def aleatoria(linhas, colunas, faixa=(0.0, 1.0)):
    lo, hi = faixa
    return (lo + (hi - lo) * RNG.random((linhas, colunas))).astype(np.float32)


def confere(obtido, esperado, nome):
    assert obtido.dtype == np.float32, f"{nome}: dtype {obtido.dtype}"
    assert obtido.shape == esperado.shape, f"{nome}: forma {obtido.shape} != {esperado.shape}"
    escala = max(1.0, float(np.abs(esperado).max()))
    assert np.allclose(obtido, esperado, rtol=1e-5, atol=1e-5 * escala), (
        f"{nome}: erro maximo {np.abs(obtido - esperado).max():.3e}")


# ---------------------------------------------------------------------------
def teste_soma_e_subtracao():
    for forma in [(1, 1), (1, 9), (9, 1), (7, 13), (50, 3), (128, 128), (300, 257)]:
        a, b = aleatoria(*forma), aleatoria(*forma, faixa=(-1.0, 1.0))
        r, _ = tccublas.somar(a, b)
        confere(r, a + b, f"soma {forma}")
        r, _ = tccublas.subtrair(a, b)
        confere(r, a - b, f"subtracao {forma}")


def teste_multiplicacao():
    for m, k, n in [(1, 1, 1), (1, 9, 1), (3, 4, 2), (7, 13, 5), (120, 300, 80),
                    (257, 129, 63), (500, 500, 500)]:
        a, b = aleatoria(m, k), aleatoria(k, n)
        r, _ = tccublas.multiplicar(a, b)
        confere(r, a @ b, f"multiplicacao {(m, k, n)}")


def teste_valores_negativos():
    a, b = aleatoria(40, 30, (-5, 5)), aleatoria(30, 20, (-5, 5))
    confere(tccublas.multiplicar(a, b)[0], a @ b, "multiplicacao negativos")
    confere(tccublas.subtrair(a, a)[0], np.zeros_like(a), "a - a")


def teste_entradas_nao_sao_alteradas():
    a, b = aleatoria(20, 30), aleatoria(30, 10)
    a0, b0 = a.copy(), b.copy()
    tccublas.multiplicar(a, b)
    tccublas.somar(a, a)
    assert np.array_equal(a, a0) and np.array_equal(b, b0), "entrada foi alterada"


def teste_conversao_de_tipo_e_layout():
    a64 = RNG.random((15, 25))                     # float64
    b64 = RNG.random((25, 11))
    r, _ = tccublas.multiplicar(a64, b64)
    confere(r, (a64.astype(np.float32) @ b64.astype(np.float32)), "float64 -> float32")

    at = aleatoria(25, 15).T                       # nao contiguo (transposta)
    assert not at.flags["C_CONTIGUOUS"]
    b = aleatoria(25, 7)
    confere(tccublas.multiplicar(at, b)[0], np.ascontiguousarray(at) @ b, "nao contiguo")

    lista = [[1, 2, 3], [4, 5, 6]]                 # lista Python de inteiros
    confere(tccublas.somar(lista, lista)[0], np.array(lista, np.float32) * 2, "lista")


def teste_erros():
    a, b = aleatoria(3, 4), aleatoria(5, 2)
    for funcao in (tccublas.somar, tccublas.subtrair, tccublas.multiplicar):
        try:
            funcao(a, b)
        except tccublas.TCCudaErro as e:
            assert e.codigo == 3, f"codigo {e.codigo} em vez de 3 (dimensoes)"
        else:
            raise AssertionError(f"{funcao.__name__} aceitou dimensoes incompativeis")

    for invalida in (np.zeros(5), np.zeros((2, 3, 4)), np.zeros((0, 3))):
        try:
            tccublas.somar(invalida, invalida)
        except ValueError:
            pass
        else:
            raise AssertionError(f"forma invalida aceita: {np.shape(invalida)}")


def teste_tempos():
    a, b = aleatoria(200, 200), aleatoria(200, 200)
    _, t = tccublas.multiplicar(a, b)
    assert set(t) == {"h2d_ms", "calculo_ms", "d2h_ms", "total_ms"}
    assert all(v >= 0 for v in t.values()), t
    soma = t["h2d_ms"] + t["calculo_ms"] + t["d2h_ms"]
    assert abs(soma - t["total_ms"]) < 1e-6, (soma, t["total_ms"])


def cadeia_numpy(mats):
    esperado = mats[0]
    for m in mats[1:]:
        esperado = esperado @ m
    return esperado


def teste_cadeia():
    for dims in [(5, 5), (4, 6, 3), (8, 3, 9, 2, 7), (30, 40, 20, 50, 10, 25)]:
        mats = [aleatoria(dims[i], dims[i + 1]) for i in range(len(dims) - 1)]
        esperado = cadeia_numpy(mats)
        for ordem in ("otima", "esquerda_direita"):
            r, t = tccublas.multiplicar_cadeia(mats, ordem=ordem)
            confere(r, esperado, f"cadeia {dims} ({ordem})")
            assert t["total_ms"] >= 0

    unica = aleatoria(6, 4)
    r, t = tccublas.multiplicar_cadeia([unica])
    assert np.array_equal(r, unica) and t["total_ms"] == 0.0 and t["custo_mults"] == 0
    assert not np.shares_memory(r, unica), "deve devolver copia"

    try:
        tccublas.multiplicar_cadeia([])
    except ValueError:
        pass
    else:
        raise AssertionError("cadeia vazia aceita")


def teste_cadeia_heterogenea_e_longa():
    # Dimensoes bem diferentes entre si (onde a ordem importa) e cadeia longa.
    dims = [60, 4, 90, 7, 120, 3, 80, 9, 50, 6, 70, 5]
    mats = [aleatoria(dims[i], dims[i + 1], (0.0, 0.5)) for i in range(len(dims) - 1)]
    esperado = cadeia_numpy(mats)
    for ordem in ("otima", "esquerda_direita"):
        r, _ = tccublas.multiplicar_cadeia(mats, ordem=ordem)
        confere(r, esperado, f"cadeia longa ({ordem})")


def teste_cadeia_custo_e_ordem_no_resultado():
    dims = [50, 5, 100, 10]                       # otima: A1*(A2*A3) = 7500
    mats = [aleatoria(dims[i], dims[i + 1]) for i in range(3)]
    _, t_otima = tccublas.multiplicar_cadeia(mats, ordem="otima")
    _, t_esq = tccublas.multiplicar_cadeia(mats, ordem="esquerda_direita")
    assert t_otima["custo_mults"] == 7500, t_otima
    assert t_esq["custo_mults"] == 75000, t_esq


def teste_cadeia_erros():
    a, b = aleatoria(3, 4), aleatoria(5, 2)
    try:
        tccublas.multiplicar_cadeia([a, b])
    except tccublas.TCCudaErro as e:
        assert e.codigo == 3, e.codigo
    else:
        raise AssertionError("cadeia com dimensoes incompativeis aceita")

    c = aleatoria(4, 6)
    try:
        tccublas.multiplicar_cadeia([a, c], ordem="aleatoria")
    except ValueError:
        pass
    else:
        raise AssertionError("ordem invalida aceita")

    try:
        tccublas.multiplicar_cadeia([a, np.zeros(4)])
    except ValueError:
        pass
    else:
        raise AssertionError("matriz 1D aceita na cadeia")


# ---------------------------------------------------------------------------
# Parentizacao otima (programacao dinamica)
# ---------------------------------------------------------------------------
def arvores(i, j):
    """Enumera TODAS as parentizacoes de i..j como arvores aninhadas."""
    if i == j:
        yield i
        return
    for k in range(i, j):
        for esq in arvores(i, k):
            for dir_ in arvores(k + 1, j):
                yield (esq, dir_)


def custo_arvore(arv, dims):
    """(linhas, colunas, custo em multiplicacoes escalares) de uma arvore."""
    if isinstance(arv, int):
        return dims[arv], dims[arv + 1], 0
    l1, c1, k1 = custo_arvore(arv[0], dims)
    l2, c2, k2 = custo_arvore(arv[1], dims)
    return l1, c2, k1 + k2 + l1 * c1 * c2


def arvore_dos_splits(splits, i, j):
    if i == j:
        return i
    k = int(splits[i][j])
    return (arvore_dos_splits(splits, i, k), arvore_dos_splits(splits, k + 1, j))


def arvore_do_texto(texto):
    """Le "((A1*A2)*A3)" e devolve a arvore aninhada com indices a partir de 0."""
    pos = 0

    def ler():
        nonlocal pos
        if texto[pos] == "(":
            pos += 1
            esq = ler()
            assert texto[pos] == "*", f"esperava '*' em {texto!r}, posicao {pos}"
            pos += 1
            dir_ = ler()
            assert texto[pos] == ")", f"esperava ')' em {texto!r}, posicao {pos}"
            pos += 1
            return (esq, dir_)
        assert texto[pos] == "A", f"esperava 'A' em {texto!r}, posicao {pos}"
        pos += 1
        inicio = pos
        while pos < len(texto) and texto[pos].isdigit():
            pos += 1
        return int(texto[inicio:pos]) - 1

    arv = ler()
    assert pos == len(texto), f"texto com sobra: {texto!r}"
    return arv


def teste_ordem_exemplo_classico():
    # Exemplo de livro: A1 10x100, A2 100x5, A3 5x50.
    custo, splits = tccublas.calcular_ordem([10, 100, 5, 50])
    assert custo == 7500, custo
    assert tccublas.parentizacao([10, 100, 5, 50]) == "((A1*A2)*A3)"
    assert int(splits[0][2]) == 1 and int(splits[0][1]) == 0 and int(splits[1][2]) == 1

    # Contraste: aqui a ordem otima NAO e a da esquerda para a direita.
    assert tccublas.calcular_ordem([50, 5, 100, 10])[0] == 7500
    assert tccublas.parentizacao([50, 5, 100, 10]) == "(A1*(A2*A3))"
    assert tccublas.calcular_ordem([50, 5, 100, 10], "esquerda_direita")[0] == 75000
    assert tccublas.parentizacao([50, 5, 100, 10], "esquerda_direita") == "((A1*A2)*A3)"


def teste_ordem_casos_pequenos():
    assert tccublas.calcular_ordem([7, 9])[0] == 0                  # uma matriz
    assert tccublas.parentizacao([7, 9]) == "A1"
    assert tccublas.calcular_ordem([2, 3, 4])[0] == 24              # duas matrizes
    assert tccublas.parentizacao([2, 3, 4]) == "(A1*A2)"
    assert tccublas.calcular_ordem([5, 5, 5, 5, 5])[0] == 3 * 125   # tudo igual


def teste_ordem_contra_forca_bruta():
    # Verificacao INDEPENDENTE da DP: enumera todas as parentizacoes (n <= 7).
    rng = np.random.default_rng(11)
    for _ in range(60):
        n = int(rng.integers(1, 8))
        dims = [int(x) for x in rng.integers(1, 40, size=n + 1)]
        todas = [custo_arvore(a, dims)[2] for a in arvores(0, n - 1)]
        custo, splits = tccublas.calcular_ordem(dims)
        assert custo == min(todas), (dims, custo, min(todas))
        # A arvore descrita por `splits` tem exatamente esse custo.
        assert custo_arvore(arvore_dos_splits(splits, 0, n - 1), dims)[2] == custo, dims
        # E o texto da parentizacao descreve essa mesma arvore.
        texto = tccublas.parentizacao(dims)
        assert custo_arvore(arvore_do_texto(texto), dims)[2] == custo, (dims, texto)


def teste_ordem_igual_a_referencia_python():
    # A DP em C deve dar o mesmo custo e a mesma tabela que a DP em Python.
    from generator import (custo_ordem_ingenua, custo_parentizacao_otima,
                           tabela_divisoes)
    rng = np.random.default_rng(5)
    for _ in range(40):
        n = int(rng.integers(2, 31))
        dims = [int(x) for x in rng.integers(1, 500, size=n + 1)]
        custo, splits = tccublas.calcular_ordem(dims)
        assert custo == custo_parentizacao_otima(dims), dims
        ref = tabela_divisoes(dims)
        assert all(int(splits[i][j]) == ref[i][j]
                   for i in range(n) for j in range(i + 1, n)), dims
        assert tccublas.calcular_ordem(dims, "esquerda_direita")[0] == custo_ordem_ingenua(dims)


def teste_ordem_aceita_matrizes_e_valida_entrada():
    mats = [aleatoria(10, 100), aleatoria(100, 5), aleatoria(5, 50)]
    assert tccublas.calcular_ordem(mats)[0] == 7500
    assert tccublas.parentizacao(mats) == "((A1*A2)*A3)"
    for invalida in ([], [5], [3, 0, 4], [3, -1, 4]):
        try:
            tccublas.calcular_ordem(invalida)
        except ValueError:
            pass
        else:
            raise AssertionError(f"dims invalido aceito: {invalida}")
    try:
        tccublas.calcular_ordem([2, 3], ordem="x")
    except ValueError:
        pass
    else:
        raise AssertionError("ordem invalida aceita")


def teste_memoria_pico():
    # [A1 50x5, A2 5x100, A3 100x10]; otima: A1*(A2*A3)
    dims = [50, 5, 100, 10]
    mats = [aleatoria(dims[i], dims[i + 1]) for i in range(3)]
    tccublas.multiplicar_cadeia(mats)
    entradas = 50 * 5 + 5 * 100 + 100 * 10
    # Pico ao calcular A2*A3 (5x10): as tres entradas ainda estao na GPU. Depois, A2 e
    # A3 sao liberadas, e o resultado (50x10) usa A1 e A2*A3: 250 + 50 + 500 < pico.
    assert tccublas.pico_memoria_device() == 4 * (entradas + 5 * 10)

    # Formas variadas, nas duas ordens, contra a simulacao do tempo de vida.
    rng = np.random.default_rng(23)
    for _ in range(30):
        n = int(rng.integers(2, 9))
        dims = [int(x) for x in rng.integers(1, 60, size=n + 1)]
        mats = [rng.random((dims[i], dims[i + 1]), dtype=np.float32) for i in range(n)]
        for ordem in ("otima", "esquerda_direita"):
            confere(tccublas.multiplicar_cadeia(mats, ordem)[0], cadeia_numpy(mats),
                    f"cadeia {dims} ({ordem})")
            assert tccublas.pico_memoria_device() == bytes_esperados_da_cadeia(dims, ordem), (
                dims, ordem)
            assert tccublas.memoria_reservada_device() >= tccublas.pico_memoria_device()


def teste_cadeia_reaproveita_memoria_da_gpu():
    # 8 matrizes 300x300, esquerda->direita: guardar tudo exigiria 8 entradas + 7
    # produtos; reaproveitando, o pico e de 9 matrizes (8 entradas + o 1o produto).
    tccublas.finalizar()
    lado = 300
    mats = [aleatoria(lado, lado, (0.0, 0.1)) for _ in range(8)]
    r, _ = tccublas.multiplicar_cadeia(mats, ordem="esquerda_direita")
    confere(r, cadeia_numpy(mats), "cadeia com memoria reaproveitada")
    uma = 4 * lado * lado
    assert tccublas.pico_memoria_device() == 9 * uma, tccublas.pico_memoria_device() / uma
    assert tccublas.memoria_reservada_device() < 10 * uma, (
        tccublas.memoria_reservada_device() / uma)
    tccublas.finalizar()


def teste_pico_zerado_apos_erro():
    a, b = aleatoria(20, 30), aleatoria(30, 10)
    tccublas.multiplicar_cadeia([a, b])
    assert tccublas.pico_memoria_device() > 0
    for chamada in (lambda: tccublas.multiplicar(a, a), lambda: tccublas.somar(a, b),
                    lambda: tccublas.multiplicar_cadeia([a, a])):
        tccublas.multiplicar(a, b)
        try:
            chamada()
        except tccublas.TCCudaErro as e:
            assert e.codigo == 3, e.codigo
        else:
            raise AssertionError("dimensoes incompativeis aceitas")
        assert tccublas.pico_memoria_device() == 0, "pico da operacao anterior"
    tccublas.multiplicar_cadeia([a])                # uma matriz: nao usa a GPU
    assert tccublas.pico_memoria_device() == 0


def teste_finalizar_e_reuso():
    a, b = aleatoria(30, 20), aleatoria(20, 10)
    confere(tccublas.multiplicar(a, b)[0], a @ b, "antes de finalizar")
    tccublas.finalizar()
    tccublas.finalizar()                        # chamar duas vezes e inofensivo
    confere(tccublas.multiplicar(a, b)[0], a @ b, "apos finalizar")
    confere(tccublas.multiplicar_cadeia([a, b])[0], a @ b, "cadeia apos finalizar")


# ---------------------------------------------------------------------------
# Memoria da GPU reaproveitada entre chamadas
# ---------------------------------------------------------------------------
def teste_memoria_reservada_e_reaproveitada():
    tccublas.finalizar()
    assert tccublas.memoria_reservada_device() == 0

    media = [aleatoria(200, 200), aleatoria(200, 200)]
    tccublas.multiplicar(*media)
    reservado = tccublas.memoria_reservada_device()
    assert reservado >= tccublas.pico_memoria_device() > 0, reservado

    # Uma operacao menor reaproveita a area (e o pico continua sendo o dela).
    a, b = aleatoria(10, 12), aleatoria(12, 7)
    confere(tccublas.multiplicar(a, b)[0], a @ b, "menor, na area reaproveitada")
    assert tccublas.memoria_reservada_device() == reservado
    assert tccublas.pico_memoria_device() == 4 * (10 * 12 + 12 * 7 + 10 * 7)

    # Uma maior faz a area crescer.
    a, b = aleatoria(500, 400), aleatoria(400, 300)
    confere(tccublas.multiplicar(a, b)[0], a @ b, "maior")
    assert tccublas.memoria_reservada_device() > reservado

    tccublas.finalizar()
    assert tccublas.memoria_reservada_device() == 0


def teste_memoria_reaproveitada_com_tamanhos_alternados():
    # Tamanhos subindo e descendo: sobras de uma chamada nao podem afetar a proxima.
    rng = np.random.default_rng(17)
    for it in range(60):
        n = int(rng.integers(2, 7))
        teto = 300 if it % 3 == 0 else 20
        dims = [int(x) for x in rng.integers(1, teto, size=n + 1)]
        mats = [rng.random((dims[i], dims[i + 1]), dtype=np.float32) for i in range(n)]
        confere(tccublas.multiplicar_cadeia(mats)[0], cadeia_numpy(mats), f"cadeia {dims}")
        c = rng.random(mats[0].shape, dtype=np.float32)
        confere(tccublas.somar(mats[0], c)[0], mats[0] + c, f"soma {mats[0].shape}")
        assert tccublas.memoria_reservada_device() >= tccublas.pico_memoria_device()


def teste_falta_de_memoria_na_gpu():
    # Entradas pequenas, mas um produto intermediario de 40 GB (esquerda->direita).
    coluna = np.ones((100_000, 1), dtype=np.float32)
    linha = np.ones((1, 100_000), dtype=np.float32)
    try:
        tccublas.multiplicar_cadeia([coluna, linha, coluna], ordem="esquerda_direita")
    except tccublas.TCCudaErro as e:
        assert e.codigo == 5, e.codigo
    else:
        raise AssertionError("alocacao de 40 GB na GPU nao falhou")
    assert tccublas.memoria_reservada_device() == 0
    # A biblioteca continua utilizavel, e a ordem otima resolve o mesmo problema.
    a, b = aleatoria(30, 20), aleatoria(20, 10)
    confere(tccublas.multiplicar(a, b)[0], a @ b, "apos falta de memoria")
    r, _ = tccublas.multiplicar_cadeia([coluna, linha, coluna], ordem="otima")
    assert r.shape == (100_000, 1) and np.allclose(r, 100_000.0)
    tccublas.finalizar()


def teste_resultado_continua_valido():
    # O array devolvido usa a memoria da biblioteca: tem de sobreviver a outras
    # chamadas e a finalizar(), inclusive quando so resta uma visao dele.
    a, b = aleatoria(80, 60), aleatoria(60, 40)
    r, _ = tccublas.multiplicar(a, b)
    visao = r[3:20, 5:30]
    esperado = visao.copy()
    del r
    gc.collect()
    outros = [tccublas.multiplicar(aleatoria(80, 60), aleatoria(60, 40))[0] for _ in range(50)]
    tccublas.finalizar()
    gc.collect()
    assert np.array_equal(visao, esperado), "o resultado foi sobrescrito"
    assert all(o.flags["WRITEABLE"] for o in outros)
    outros[0][0, 0] = -1.0                       # pode ser alterado pelo chamador
    assert outros[0][0, 0] == -1.0


# ---------------------------------------------------------------------------
# Envio para a GPU: ate 1 MiB por matriz pelo buffer fixado, acima disso direto
# ---------------------------------------------------------------------------
def teste_envio_em_torno_do_limite():
    # 512 x 512 float32 = exatamente 1 MiB. Mistura os dois caminhos de envio.
    for dims in [(512, 512, 512), (512, 513, 512), (513, 512, 513),
                 (512, 512, 700, 30, 512, 512, 900, 3)]:
        mats = [aleatoria(dims[i], dims[i + 1], (0.0, 0.1)) for i in range(len(dims) - 1)]
        confere(tccublas.multiplicar_cadeia(mats)[0], cadeia_numpy(mats), f"cadeia {dims}")
    for forma in [(1, 1), (512, 511), (512, 512), (512, 513)]:
        a, b = aleatoria(*forma), aleatoria(*forma)
        confere(tccublas.subtrair(a, b)[0], a - b, f"subtracao {forma}")


def teste_envio_maior_que_o_buffer_fixado():
    # 90 matrizes de 1 MiB (alem dos 64 MiB do buffer). Permutacoes distintas: uma
    # matriz trocada, repetida ou enviada pela metade muda o resultado.
    rng = np.random.default_rng(31)
    for _ in range(2):                       # a segunda vez reutiliza o buffer
        permutacoes = [rng.permutation(512) for _ in range(90)]
        identidade = np.eye(512, dtype=np.float32)
        mats = [identidade[p] for p in permutacoes]
        composta = permutacoes[-1]
        for p in reversed(permutacoes[:-1]):
            composta = composta[p]
        r, _ = tccublas.multiplicar_cadeia(mats, ordem="esquerda_direita")
        assert np.array_equal(r, identidade[composta]), "cadeia de 90 matrizes difere"
    tccublas.finalizar()


def teste_entrada_pode_mudar_logo_apos_a_chamada():
    # A biblioteca nao pode depender da memoria do chamador depois de retornar.
    a, b = aleatoria(300, 200), aleatoria(200, 100)
    esperado = a @ b
    r, _ = tccublas.multiplicar(a, b)
    a[:] = 0
    b[:] = 0
    confere(r, esperado, "resultado apos zerar as entradas")


# ---------------------------------------------------------------------------
# Concorrencia (thread-safety)
# ---------------------------------------------------------------------------
def em_threads(n_threads, tarefa):
    """Roda tarefa(indice) em n_threads threads largando todas ao mesmo tempo.
    Se alguma falhar, levanta AssertionError com os erros de todas."""
    largada = threading.Barrier(n_threads)
    erros = []

    def corpo(indice):
        try:
            largada.wait()
            tarefa(indice)
        except BaseException:
            erros.append(f"[thread {indice}]\n{traceback.format_exc()}")

    threads = [threading.Thread(target=corpo, args=(i,)) for i in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not erros, "\n".join(erros)


def teste_threads_operacoes():
    # Varias threads chamam somar/subtrair/multiplicar com formas variadas, o que faz
    # a area de memoria da GPU, compartilhada, crescer durante o uso.
    def tarefa(indice):
        rng = np.random.default_rng(1000 + indice)
        for it in range(40):
            m = int(rng.integers(1, 120))
            k = int(rng.integers(1, 120))
            n = int(rng.integers(1, 120))
            a = rng.random((m, k), dtype=np.float32)
            b = rng.random((k, n), dtype=np.float32)
            c = rng.random((m, k), dtype=np.float32)
            confere(tccublas.multiplicar(a, b)[0], a @ b, f"thread {indice} mult")
            confere(tccublas.somar(a, c)[0], a + c, f"thread {indice} soma")
            confere(tccublas.subtrair(a, c)[0], a - c, f"thread {indice} subtracao")

    em_threads(8, tarefa)


def teste_threads_cadeia():
    def tarefa(indice):
        rng = np.random.default_rng(2000 + indice)
        for it in range(20):
            n = int(rng.integers(2, 8))
            dims = [int(x) for x in rng.integers(1, 90, size=n + 1)]
            mats = [rng.random((dims[i], dims[i + 1]), dtype=np.float32) for i in range(n)]
            ordem = "otima" if it % 2 == 0 else "esquerda_direita"
            r, t = tccublas.multiplicar_cadeia(mats, ordem=ordem)
            confere(r, cadeia_numpy(mats), f"thread {indice} cadeia {dims} ({ordem})")
            assert t["custo_mults"] == tccublas.calcular_ordem(dims, ordem)[0], (indice, dims)

    em_threads(6, tarefa)


def teste_threads_com_finalizar_concorrente():
    # Algumas threads trabalham enquanto outra libera o handle do cuBLAS varias vezes.
    def tarefa(indice):
        rng = np.random.default_rng(3000 + indice)
        if indice == 0:
            for _ in range(30):
                tccublas.finalizar()
            return
        for _ in range(30):
            a = rng.random((40, 30), dtype=np.float32)
            b = rng.random((30, 20), dtype=np.float32)
            confere(tccublas.multiplicar(a, b)[0], a @ b, f"thread {indice}")
            confere(tccublas.multiplicar_cadeia([a, b, b.T @ b])[0], a @ b @ (b.T @ b),
                    f"thread {indice} cadeia")

    em_threads(6, tarefa)


def teste_threads_estresse_formas_novas():
    # Pressao maxima sobre o estado compartilhado (handle do cuBLAS, area da GPU e
    # buffer de envio): muitas threads, e cada chamada usa uma forma de produto nova.
    def tarefa(indice):
        for it in range(120):
            m, k, n = 2 + it, 3 + indice, 5 + (it * 7 + indice) % 11   # sempre inedita
            a = np.full((m, k), 0.5, dtype=np.float32)
            b = np.full((k, n), 0.25, dtype=np.float32)
            r, _ = tccublas.multiplicar(a, b)
            assert r.shape == (m, n) and np.allclose(r, 0.125 * k, rtol=1e-5), (indice, it)
            # e uma cadeia com formas ineditas, no mesmo ritmo
            c = np.full((n, 2 + indice), 2.0, dtype=np.float32)
            r2, _ = tccublas.multiplicar_cadeia([a, b, c])
            assert np.allclose(r2, 0.125 * k * 2.0 * n, rtol=1e-4), (indice, it)

    em_threads(16, tarefa)


def bytes_esperados_da_cadeia(dims, ordem):
    """
    Pico de GPU de uma cadeia: as entradas sobem juntas; os produtos sao calculados
    em pos-ordem, e cada operando sai da GPU logo depois do produto que o usa.
    """
    n = len(dims) - 1
    _, splits = tccublas.calcular_ordem(dims, ordem)
    vivos = sum(dims[i] * dims[i + 1] for i in range(n))
    pico = vivos

    def calcular(i, j):                 # devolve o tamanho do produto i..j
        nonlocal vivos, pico
        if i == j:
            return dims[i] * dims[i + 1]
        k = int(splits[i][j])
        esq = calcular(i, k)
        dir_ = calcular(k + 1, j)
        vivos += dims[i] * dims[j + 1]
        pico = max(pico, vivos)
        vivos -= esq + dir_
        return dims[i] * dims[j + 1]

    calcular(0, n - 1)
    return 4 * pico


def teste_threads_pico_de_memoria_por_thread():
    # Cada thread ve o pico da ultima operacao que ELA executou, mesmo com as outras
    # trabalhando em paralelo com tamanhos bem diferentes.
    def tarefa(indice):
        rng = np.random.default_rng(4000 + indice)
        tam = 10 + 25 * indice          # tamanhos distintos por thread
        for _ in range(25):
            dims = [tam, tam // 2 + 1, tam + 3, tam // 3 + 2]
            mats = [rng.random((dims[i], dims[i + 1]), dtype=np.float32) for i in range(3)]
            tccublas.multiplicar_cadeia(mats)
            assert tccublas.pico_memoria_device() == bytes_esperados_da_cadeia(dims, "otima"), (
                f"thread {indice}: pico de outra thread")

    em_threads(6, tarefa)


def teste_leitura_de_arquivo_pela_biblioteca():
    with tempfile.TemporaryDirectory() as d:
        pa, pb = os.path.join(d, "a.txt"), os.path.join(d, "b.txt")
        a, b = gerar_matrizes(17, 9, 9, 23, 5, pa, pb)
        assert np.array_equal(tccublas.ler_matriz(pa), a), "leitura de A difere"
        assert np.array_equal(tccublas.ler_matriz(pb), b), "leitura de B difere"
        # Matriz que veio do arquivo tambem entra nas operacoes.
        confere(tccublas.multiplicar(tccublas.ler_matriz(pa), tccublas.ler_matriz(pb))[0],
                a @ b, "multiplicacao de matrizes lidas de arquivo")

        try:
            tccublas.ler_matriz(os.path.join(d, "nao_existe.txt"))
        except tccublas.TCCudaErro as e:
            assert e.codigo == 2, e.codigo
        else:
            raise AssertionError("arquivo inexistente aceito")

        ruim = os.path.join(d, "ruim.txt")
        with open(ruim, "w") as f:
            f.write("2 2\n1 2 3\n")                # faltam valores
        try:
            tccublas.ler_matriz(ruim)
        except tccublas.TCCudaErro as e:
            assert e.codigo == 2, e.codigo
        else:
            raise AssertionError("arquivo truncado aceito")


def teste_leitura_com_caminho_acentuado():
    with tempfile.TemporaryDirectory() as d:
        pasta = os.path.join(d, "ação e símbolos")
        os.mkdir(pasta)
        caminho = os.path.join(pasta, "matriz_é.txt")
        with open(caminho, "w") as f:
            f.write("2 2\n1 2 3 4\n")
        assert np.array_equal(tccublas.ler_matriz(caminho), [[1, 2], [3, 4]])


def teste_arquivo_com_valores_sobrando():
    with tempfile.TemporaryDirectory() as d:
        caminho = os.path.join(d, "m.txt")
        for sobra in ("5 6\n", "x\n"):
            with open(caminho, "w") as f:
                f.write("2 2\n1 2 3 4\n" + sobra)
            try:
                tccublas.ler_matriz(caminho)
            except tccublas.TCCudaErro as e:
                assert e.codigo == 2, e.codigo
            else:
                raise AssertionError(f"arquivo com sobra aceito: {sobra!r}")
        with open(caminho, "w") as f:
            f.write("2 2\n1 2\n3 4\n  \n\n")       # espacos no fim sao validos
        assert np.array_equal(tccublas.ler_matriz(caminho), [[1, 2], [3, 4]])


def teste_matriz_complexa_e_recusada():
    c = np.array([[1 + 5j]], dtype=np.complex64)
    real = np.ones((1, 1), np.float32)
    for chamada in (lambda: tccublas.somar(c, real), lambda: tccublas.multiplicar(real, c),
                    lambda: tccublas.multiplicar_cadeia([real, c])):
        try:
            chamada()
        except TypeError:
            pass
        else:
            raise AssertionError("matriz complexa aceita")


def teste_dimensao_acima_do_limite():
    grandes = ([2**32 + 3, 2, 2], [2, 2**31], np.array([2, 2**33]))
    for dims in grandes:
        for funcao in (tccublas.calcular_ordem, tccublas.parentizacao):
            try:
                funcao(dims)
            except ValueError:
                pass
            else:
                raise AssertionError(f"{funcao.__name__} aceitou {dims}")
    assert tccublas.calcular_ordem([2**31 - 1, 2])[0] == 0      # o maior valor valido


def teste_ordem_com_custos_enormes():
    # Custos perto e alem de 64 bits, contra a DP em Python (inteiros sem limite).
    from generator import (custo_ordem_ingenua, custo_parentizacao_otima,
                           tabela_divisoes)
    limite = 2**63 - 1                     # os custos representaveis ficam abaixo disso
    maior = 2**31 - 1                      # maior dimensao aceita

    assert tccublas.calcular_ordem([maior, maior, 2])[0] == 2 * maior * maior < limite
    for dims, ordem in (([maior, maior, 3], "otima"), ([maior] * 9, "otima"),
                        ([3_000_000] * 3, "otima"), ([2_000_000] * 5, "esquerda_direita")):
        try:
            tccublas.calcular_ordem(dims, ordem)
        except OverflowError:
            pass
        else:
            raise AssertionError(f"custo grande demais aceito: {dims} ({ordem})")
    # O custo minimo cabe, mas outras ordens da mesma cadeia nao.
    dims = [1767992, 2510303, 2892410, 1]
    assert tccublas.calcular_ordem(dims)[0] == custo_parentizacao_otima(dims) < limite

    def arvore(splits, i, j):              # so os splits usados pela ordem escolhida
        if i == j:
            return i
        k = int(splits[i][j])
        return (arvore(splits, i, k), arvore(splits, k + 1, j))

    rng = np.random.default_rng(97)
    aceitas = recusadas = 0
    for _ in range(600):
        n = int(rng.integers(2, 9))
        faixas = (4, 2000, 4_000_000, maior)
        dims = [int(rng.integers(1, faixas[int(rng.integers(0, 4))] + 1)) for _ in range(n + 1)]
        for ordem, referencia in (("otima", custo_parentizacao_otima),
                                  ("esquerda_direita", custo_ordem_ingenua)):
            certo = referencia(dims)
            try:
                custo, splits = tccublas.calcular_ordem(dims, ordem)
            except OverflowError:
                assert certo >= limite, (dims, ordem, certo)
                recusadas += 1
                continue
            aceitas += 1
            assert custo == certo < limite, (dims, ordem, custo, certo)
            if ordem == "otima":
                assert arvore(splits, 0, n - 1) == arvore(tabela_divisoes(dims), 0, n - 1), dims
    assert aceitas > 100 and recusadas > 100, (aceitas, recusadas)


# ---------------------------------------------------------------------------
# Entradas invalidas na API em C (chamadas direto pelo ctypes, sem as validacoes
# do binding): erro, nunca queda do processo.
# ---------------------------------------------------------------------------
def _texto_c(splits, n, tamanho=None):
    plano = (ctypes.c_int * (n * n))(*splits)
    buf = ctypes.create_string_buffer(tamanho or 16 * n + 16)
    rc = tccublas._lib.TCCuda_parentizacao_texto(plano, n, buf, len(buf))
    return rc, buf.value.decode("ascii")


def teste_parentizacao_com_splits_invalidos():
    assert _texto_c([0, 0, 1, 0, 0, 1, 0, 0, 0], 3) == (0, "((A1*A2)*A3)")
    for n in (3, 4, 10):
        # Zerado: antes, recursao infinita em (1, 0) e estouro da pilha.
        assert _texto_c([0] * (n * n), n) == (1, ""), n
        # k >= j, k < i e valores absurdos (lixo).
        assert _texto_c([n - 1] * (n * n), n) == (1, ""), n
        assert _texto_c([-5] * (n * n), n) == (1, ""), n
        assert _texto_c([2**31 - 1] * (n * n), n) == (1, ""), n
    assert _texto_c([0, 0, 1, 0, 0, 1, 0, 0, 0], 3, tamanho=5) == (1, "")   # buffer curto

    # Argumentos invalidos zeram `splits`, e o texto entao e recusado.
    dims = (ctypes.c_int * 4)(5, 0, 7, 8)
    splits = (ctypes.c_int * 9)(*([12345] * 9))
    assert tccublas._lib.TCCuda_calcular_ordem(dims, 3, 0, splits) == -1
    assert list(splits) == [0] * 9
    buf = ctypes.create_string_buffer(64)
    assert tccublas._lib.TCCuda_parentizacao_texto(splits, 3, buf, len(buf)) == 1


def teste_cadeia_longa_sem_estouro_de_pilha():
    # Na ordem esquerda->direita a arvore tem profundidade n; o percurso e iterativo.
    n = 4000
    mats = [np.full((1, 1), 1.0 + (i % 3 == 0) * 1e-4, np.float32) for i in range(n)]
    r, t = tccublas.multiplicar_cadeia(mats, ordem="esquerda_direita")
    assert r.shape == (1, 1) and t["custo_mults"] == n - 1
    assert np.isclose(r[0, 0], np.prod(np.array(mats, np.float64)), rtol=1e-3), r
    texto = tccublas.parentizacao([1] * (n + 1), "esquerda_direita")
    assert texto.startswith("(" * (n - 1) + "A1*A2)*A3)") and texto.endswith(f"*A{n})")


def _matriz_c(linhas, colunas):
    dados = (ctypes.c_float * 4)(1, 2, 3, 4)
    return tccublas._Matriz(linhas, colunas, ctypes.cast(dados, ctypes.POINTER(ctypes.c_float))), dados


def teste_dimensoes_invalidas_na_api_c():
    boa, _d1 = _matriz_c(2, 2)
    for linhas, colunas in ((0, 2), (2, 0), (0, 0), (-1, -1), (-2, 3), (2, -2)):
        ruim, _d2 = _matriz_c(linhas, colunas)
        for nome in ("TCCuda_somar", "TCCuda_subtrair", "TCCuda_multiplicar"):
            for a, b in ((ruim, ruim), (ruim, boa), (boa, ruim)):
                resultado = tccublas._PT_MATRIZ()
                rc = getattr(tccublas._lib, nome)(ctypes.byref(a), ctypes.byref(b),
                                                  ctypes.byref(resultado), None)
                assert rc == 1, (nome, linhas, colunas, rc)
                assert not resultado


def teste_resultado_nulo_em_qualquer_erro():
    boa, _d = _matriz_c(2, 2)
    lixo = tccublas._Matriz()                     # ponteiro "sujo" vindo do chamador
    for nome in ("TCCuda_somar", "TCCuda_subtrair", "TCCuda_multiplicar"):
        for a, b in ((None, ctypes.byref(boa)), (ctypes.byref(boa), None)):
            resultado = ctypes.pointer(lixo)
            assert getattr(tccublas._lib, nome)(a, b, ctypes.byref(resultado), None) == 1
            assert not resultado, nome
    for matrizes, n in ((None, 2), ((tccublas._PT_MATRIZ * 2)(), 2),
                        ((tccublas._PT_MATRIZ * 1)(ctypes.pointer(boa)), 0)):
        resultado = ctypes.pointer(lixo)
        rc = tccublas._lib.TCCuda_multiplicar_cadeia(matrizes, n, 0, ctypes.byref(resultado),
                                                     None, None)
        assert rc == 1 and not resultado, (n, rc)


def teste_leitura_recusa_cabecalho_e_valores_invalidos():
    with tempfile.TemporaryDirectory() as d:
        caminho = os.path.join(d, "m.txt")
        invalidos = ["99999999999 2\n1 2\n", "2 99999999999999999999999\n1 2\n",
                     "2147483648 1\n1\n", "0 2\n", "-1 2\n", "2.5 2\n1 2 3 4\n",
                     "2x 2\n1 2 3 4\n", "2 2\n1 inf 3 4\n", "2 2\n1 2 nan 4\n",
                     "2 2\n1 2 3 1e50\n", "2 2\n-1e39 2 3 4\n"]
        for conteudo in invalidos:
            with open(caminho, "w") as f:
                f.write(conteudo)
            try:
                tccublas.ler_matriz(caminho)
            except tccublas.TCCudaErro as e:
                assert e.codigo == 2, (conteudo, e.codigo)
            else:
                raise AssertionError(f"arquivo invalido aceito: {conteudo!r}")
        with open(caminho, "w") as f:
            f.write("+1 3\n3.4e38 -1e-45 0\n")      # limites validos do float32
        assert tccublas.ler_matriz(caminho).shape == (1, 3)


def teste_versao_dos_fontes_embutida():
    from versao_fontes import FONTES_DA_BIBLIOTECA, resumo
    assert tccublas.versao_fontes() == resumo(FONTES_DA_BIBLIOTECA), (
        "biblioteca compilada de outros fontes (recompile)")


def teste_chamadas_repetidas():
    # Muitas chamadas seguidas: sem travar e sem resultados diferentes.
    a, b = aleatoria(64, 64), aleatoria(64, 64)
    esperado = a @ b
    for i in range(100):
        r, _ = tccublas.multiplicar(a, b)
        confere(r, esperado, f"repeticao {i}")


# ---------------------------------------------------------------------------
def main():
    testes = [(n, f) for n, f in sorted(globals().items())
              if n.startswith("teste_") and callable(f)]
    falhas = 0
    for nome, funcao in testes:
        try:
            funcao()
            print(f"[ok]    {nome}")
        except Exception:
            falhas += 1
            print(f"[FALHA] {nome}")
            traceback.print_exc()
    print(f"\n{len(testes) - falhas}/{len(testes)} testes passaram")
    return 1 if falhas else 0


if __name__ == "__main__":
    sys.exit(main())
