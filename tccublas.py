"""
Binding Python (ctypes) para a biblioteca TCCuBLAS.

Recebe matrizes NumPy (convertidas para float32 C-contiguo), passa-as para a
biblioteca C/CUDA e devolve o resultado como array NumPy float32, junto com os
tempos medidos dentro da biblioteca (cudaEvent, em ms).

Funcoes:
    somar(a, b)        -> (a + b, tempos)
    subtrair(a, b)     -> (a - b, tempos)
    multiplicar(a, b)  -> (a @ b, tempos)
    multiplicar_cadeia(matrizes, ordem="otima") -> (A1 @ A2 @ ... @ An, tempos)
    calcular_ordem(dims, ordem="otima") -> (custo, splits)
    parentizacao(matrizes_ou_dims, ordem="otima") -> texto, ex.: "((A1*A2)*A3)"
    ler_matriz(caminho) -> array lido de um TXT pela propria biblioteca
    pico_memoria_device() -> bytes usados na GPU pela ultima operacao
    versao_fontes()    -> resumo dos fontes com que a biblioteca foi compilada
    memoria_reservada_device() -> bytes da GPU mantidos reservados entre chamadas
    finalizar()        -> libera a memoria da GPU reservada, o buffer fixado de envio
                          e o handle do cuBLAS

`tempos` e um dicionario com h2d_ms, calculo_ms, d2h_ms e total_ms (em
multiplicar_cadeia, tambem `custo_mults`, o custo da ordem em multiplicacoes
escalares).

`ordem` pode ser "otima" (parentizacao otima por programacao dinamica) ou
"esquerda_direita" (((A1*A2)*A3)*...).

multiplicar_cadeia envia as matrizes a GPU uma vez, mantem os produtos parciais
la e traz so o resultado final; cada matriz libera o seu espaco na GPU assim que
o produto que a usa e calculado.

Erros da biblioteca viram `TCCudaErro` (atributo `codigo`).

Thread-safety: as funcoes podem ser chamadas de varias threads. O ctypes libera
o GIL durante a chamada em C, e a biblioteca serializa internamente o uso da GPU
(uma operacao por vez). pico_memoria_device() e da thread que chama.
"""

import ctypes
import os
import sys
import weakref

import numpy as np

_DIR = os.path.dirname(os.path.abspath(__file__))

if sys.platform == "win32":
    # Python 3.8+ nao usa o PATH para achar DLLs dependentes (cublas64_*.dll):
    # registra a pasta bin do CUDA explicitamente.
    _cuda = os.environ.get("CUDA_PATH")
    if _cuda and os.path.isdir(os.path.join(_cuda, "bin")):
        os.add_dll_directory(os.path.join(_cuda, "bin"))
    _CAMINHO = os.path.join(_DIR, "libTCCuBLAS.dll")
else:
    _CAMINHO = os.path.join(_DIR, "libTCCuBLAS.so")

_lib = ctypes.CDLL(_CAMINHO)


# ---------------------------------------------------------------------------
# Estruturas identicas as de TCCuBLAS.h
# ---------------------------------------------------------------------------
class _Matriz(ctypes.Structure):
    _fields_ = [
        ("linhas", ctypes.c_int),
        ("colunas", ctypes.c_int),
        ("dados", ctypes.POINTER(ctypes.c_float)),
    ]


class _Tempos(ctypes.Structure):
    _fields_ = [
        ("h2d_ms", ctypes.c_double),
        ("calculo_ms", ctypes.c_double),
        ("d2h_ms", ctypes.c_double),
        ("total_ms", ctypes.c_double),
    ]


_PT_MATRIZ = ctypes.POINTER(_Matriz)

for _nome in ("TCCuda_somar", "TCCuda_subtrair", "TCCuda_multiplicar"):
    _f = getattr(_lib, _nome)
    _f.argtypes = [_PT_MATRIZ, _PT_MATRIZ,
                   ctypes.POINTER(_PT_MATRIZ), ctypes.POINTER(_Tempos)]
    _f.restype = ctypes.c_int

_lib.TCCuda_ler_matriz.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_int)]
_lib.TCCuda_ler_matriz.restype = _PT_MATRIZ

_lib.TCCuda_liberar_matriz.argtypes = [_PT_MATRIZ]
_lib.TCCuda_liberar_matriz.restype = None

_lib.TCCuda_mensagem_erro.argtypes = [ctypes.c_int]
_lib.TCCuda_mensagem_erro.restype = ctypes.c_char_p

# Valores de TCCudaOrdem (TCCuBLAS.h).
_ORDENS = {"otima": 0, "esquerda_direita": 1}

_PT_INT = ctypes.POINTER(ctypes.c_int)

_lib.TCCuda_calcular_ordem.argtypes = [_PT_INT, ctypes.c_int, ctypes.c_int, _PT_INT]
_lib.TCCuda_calcular_ordem.restype = ctypes.c_longlong

_lib.TCCuda_parentizacao_texto.argtypes = [_PT_INT, ctypes.c_int,
                                           ctypes.c_char_p, ctypes.c_size_t]
_lib.TCCuda_parentizacao_texto.restype = ctypes.c_int

_lib.TCCuda_multiplicar_cadeia.argtypes = [
    ctypes.POINTER(_PT_MATRIZ), ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(_PT_MATRIZ), ctypes.POINTER(_Tempos),
    ctypes.POINTER(ctypes.c_longlong),
]
_lib.TCCuda_multiplicar_cadeia.restype = ctypes.c_int

_lib.TCCuda_pico_memoria_device.argtypes = []
_lib.TCCuda_pico_memoria_device.restype = ctypes.c_longlong

_lib.TCCuda_memoria_reservada_device.argtypes = []
_lib.TCCuda_memoria_reservada_device.restype = ctypes.c_longlong

_lib.TCCuda_finalizar.argtypes = []
_lib.TCCuda_finalizar.restype = None

# Ausente em bibliotecas compiladas antes desta funcao existir.
_TEM_VERSAO = hasattr(_lib, "TCCuda_versao_fontes")
if _TEM_VERSAO:
    _lib.TCCuda_versao_fontes.argtypes = []
    _lib.TCCuda_versao_fontes.restype = ctypes.c_char_p


class TCCudaErro(RuntimeError):
    """Erro devolvido pela biblioteca TCCuBLAS (codigo em `codigo`)."""

    def __init__(self, codigo):
        self.codigo = int(codigo)
        texto = _lib.TCCuda_mensagem_erro(self.codigo).decode("utf-8", "replace")
        super().__init__(f"TCCuBLAS: {texto} (codigo {self.codigo})")


# ---------------------------------------------------------------------------
# Conversoes
# ---------------------------------------------------------------------------
_MAIOR_INT = 2**31 - 1     # maior dimensao que cabe no `int` da biblioteca


def _preparar(matriz):
    """Converte para um array 2D float32 C-contiguo (sem alterar o original)."""
    a = np.asarray(matriz)
    if np.iscomplexobj(a):
        # A conversao para float32 descartaria a parte imaginaria sem erro.
        raise TypeError(f"a TCCuBLAS so opera numeros reais (tipo recebido: {a.dtype})")
    a = np.ascontiguousarray(a, dtype=np.float32)
    if a.ndim != 2 or a.shape[0] < 1 or a.shape[1] < 1:
        raise ValueError(f"a matriz deve ser 2D e nao vazia (forma recebida: {a.shape})")
    if max(a.shape) > _MAIOR_INT:
        raise ValueError(f"dimensao acima de {_MAIOR_INT} (forma recebida: {a.shape})")
    return a


def _estrutura(array):
    """Estrutura TCCudaMatriz apontando para os dados do array (sem copiar)."""
    return _Matriz(array.shape[0], array.shape[1],
                   array.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))


def _adotar(ptr):
    """
    Array NumPy sobre a memoria da matriz alocada pela biblioteca, sem copiar. A
    matriz e liberada quando o array (e todas as visoes dele) deixar de existir.
    """
    m = ptr.contents
    linhas, colunas = m.linhas, m.colunas
    tipo = ctypes.c_float * (linhas * colunas)
    memoria = tipo.from_address(ctypes.addressof(m.dados.contents))
    liberar = weakref.finalize(memoria, _lib.TCCuda_liberar_matriz, ptr)
    liberar.atexit = False   # no encerramento, o sistema recupera a memoria
    return np.frombuffer(memoria, dtype=np.float32).reshape(linhas, colunas)


def _dicionario(t):
    return {"h2d_ms": t.h2d_ms, "calculo_ms": t.calculo_ms,
            "d2h_ms": t.d2h_ms, "total_ms": t.total_ms}


def _operar(funcao, a, b):
    a = _preparar(a)
    b = _preparar(b)
    ma, mb = _estrutura(a), _estrutura(b)   # a e b permanecem vivos ate o fim
    resultado = _PT_MATRIZ()
    tempos = _Tempos()
    rc = funcao(ctypes.byref(ma), ctypes.byref(mb),
                ctypes.byref(resultado), ctypes.byref(tempos))
    if rc != 0:
        raise TCCudaErro(rc)
    return _adotar(resultado), _dicionario(tempos)


# ---------------------------------------------------------------------------
# API publica
# ---------------------------------------------------------------------------
def somar(a, b):
    """a + b na GPU. a e b precisam ter a mesma forma."""
    return _operar(_lib.TCCuda_somar, a, b)


def subtrair(a, b):
    """a - b na GPU. a e b precisam ter a mesma forma."""
    return _operar(_lib.TCCuda_subtrair, a, b)


def multiplicar(a, b):
    """a @ b na GPU. Colunas de a = linhas de b."""
    return _operar(_lib.TCCuda_multiplicar, a, b)


def _codigo_ordem(ordem):
    try:
        return _ORDENS[ordem]
    except KeyError:
        raise ValueError(
            f'ordem invalida: {ordem!r} (use "otima" ou "esquerda_direita")') from None


def _como_dims(entrada):
    """Aceita o vetor de n+1 dimensoes ou uma lista de n matrizes (so as formas)."""
    itens = list(entrada)
    if not itens:
        raise ValueError("a cadeia precisa ter ao menos uma matriz")
    if all(isinstance(x, (int, np.integer)) for x in itens):
        dims = [int(x) for x in itens]
        if len(dims) < 2 or any(d < 1 for d in dims):
            raise ValueError("dims precisa de ao menos 2 inteiros positivos")
    else:
        formas = [np.shape(m) for m in itens]
        if any(len(f) != 2 or f[0] < 1 or f[1] < 1 for f in formas):
            raise ValueError("todas as matrizes devem ser 2D e nao vazias")
        for a, b in zip(formas, formas[1:]):
            if a[1] != b[0]:
                raise ValueError(f"dimensoes incompativeis na cadeia: {a} e {b}")
        dims = [formas[0][0]] + [f[1] for f in formas]
    if max(dims) > _MAIOR_INT:
        # Sem esta verificacao o ctypes truncaria o valor em silencio.
        raise ValueError(f"dimensao acima de {_MAIOR_INT}: {max(dims)}")
    return dims


def calcular_ordem(dims, ordem="otima"):
    """
    Ordem de multiplicacao de uma cadeia, calculada pela biblioteca C.

    `dims` e o vetor de n+1 dimensoes (a matriz i tem dims[i] x dims[i+1]) ou a
    lista das n matrizes. Retorna (custo, splits): custo em multiplicacoes
    escalares e splits[i][j] = k, que indica a divisao (i..k)(k+1..j) do produto
    das matrizes i..j (indices a partir de 0).

    Levanta OverflowError se o custo da ordem pedida nao couber em 64 bits (precisa
    ser menor que 2**63 - 1).
    """
    dims = _como_dims(dims)
    n = len(dims) - 1
    c_dims = (ctypes.c_int * len(dims))(*dims)
    splits = (ctypes.c_int * (n * n))()
    custo = _lib.TCCuda_calcular_ordem(c_dims, n, _codigo_ordem(ordem), splits)
    if custo < 0:
        # Os argumentos ja foram validados acima: so resta o custo grande demais.
        raise OverflowError(f"o custo da ordem {ordem!r} nao cabe em um inteiro de 64 bits")
    return int(custo), np.array(splits, dtype=np.int32).reshape(n, n)


def parentizacao(entrada, ordem="otima"):
    """Parentizacao em texto, ex.: "((A1*A2)*A3)". `entrada`: dims ou matrizes."""
    dims = _como_dims(entrada)
    n = len(dims) - 1
    _, splits = calcular_ordem(dims, ordem)
    plano = np.ascontiguousarray(splits, dtype=np.int32)
    buf = ctypes.create_string_buffer(16 * n + 16)
    rc = _lib.TCCuda_parentizacao_texto(plano.ctypes.data_as(_PT_INT), n, buf, len(buf))
    if rc != 0:
        raise TCCudaErro(rc)
    return buf.value.decode("ascii")


def multiplicar_cadeia(matrizes, ordem="otima"):
    """
    Produto A1 @ A2 @ ... @ An na GPU, na ordem escolhida ("otima" ou
    "esquerda_direita"). As matrizes sao enviadas uma vez, os produtos parciais
    ficam na GPU e so o resultado volta ao host.

    Retorna (resultado, tempos); `tempos` traz h2d_ms, calculo_ms, d2h_ms,
    total_ms e custo_mults (custo da ordem em multiplicacoes escalares).
    """
    mats = [_preparar(m) for m in matrizes]
    if not mats:
        raise ValueError("a cadeia precisa ter ao menos uma matriz")
    codigo = _codigo_ordem(ordem)

    n = len(mats)
    estruturas = [_estrutura(m) for m in mats]   # mats permanece vivo ate o fim
    ponteiros = (_PT_MATRIZ * n)(*[ctypes.pointer(e) for e in estruturas])
    resultado = _PT_MATRIZ()
    tempos = _Tempos()
    custo = ctypes.c_longlong(0)
    rc = _lib.TCCuda_multiplicar_cadeia(
        ponteiros, n, codigo, ctypes.byref(resultado), ctypes.byref(tempos),
        ctypes.byref(custo))
    if rc != 0:
        raise TCCudaErro(rc)
    info = _dicionario(tempos)
    info["custo_mults"] = int(custo.value)
    return _adotar(resultado), info


def pico_memoria_device():
    """
    Bytes usados na GPU pela ultima operacao desta thread (pico): a maior soma das
    matrizes presentes na GPU ao mesmo tempo. 0 se ela falhou antes de usar a GPU.
    """
    return int(_lib.TCCuda_pico_memoria_device())


def versao_fontes():
    """
    Resumo dos fontes com que a biblioteca foi compilada ("desconhecida" se o
    Makefile nao o gerou; None se a biblioteca e anterior a esta funcao).
    """
    if not _TEM_VERSAO:
        return None
    return _lib.TCCuda_versao_fontes().decode("ascii", "replace")


def memoria_reservada_device():
    """Bytes da GPU que a biblioteca mantem reservados entre chamadas."""
    return int(_lib.TCCuda_memoria_reservada_device())


def finalizar():
    """
    Libera a memoria da GPU reservada, o buffer fixado de envio (memoria do host)
    e o handle do cuBLAS.
    """
    _lib.TCCuda_finalizar()


def _caminho_para_c(caminho):
    """Bytes do caminho na codificacao que o fopen da biblioteca interpreta."""
    texto = os.fspath(caminho)
    if sys.platform == "win32" and isinstance(texto, str):
        # No Windows o fopen usa a pagina de codigo ANSI, e nao UTF-8 (usado por
        # os.fsencode). Caractere fora dela gera UnicodeEncodeError.
        return texto.encode("mbcs")
    return os.fsencode(texto)


def ler_matriz(caminho):
    """Le um TXT (formato de gerar_matrizes_txt.py) usando a biblioteca C."""
    erro = ctypes.c_int(0)
    ptr = _lib.TCCuda_ler_matriz(_caminho_para_c(caminho), ctypes.byref(erro))
    if not ptr:
        raise TCCudaErro(erro.value)
    return _adotar(ptr)
