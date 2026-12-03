"""
Harness de comparacao de desempenho.

Compara, sobre as MESMAS cadeias de matrizes, cinco abordagens:
  1. Encadeamento simples (ordem ingenua, esquerda->direita) em NumPy (CPU)
  2. numpy.multi_dot (CPU, ordem otima)
  3. CuPy (GPU, ordem otima via DP + cp.matmul; CuPy nao tem multi_dot)
  4. A biblioteca desenvolvida (TCCuBLAS, via tccublas.py): ordem otima por
     programacao dinamica, cadeia residente na GPU
  5. A mesma biblioteca com a ordem esquerda->direita, para isolar o efeito da
     parentizacao otima na GPU

Protocolo de medicao (igual para todas as abordagens):
  - antes de cada abordagem, a memoria de GPU mantida pelo CuPy e pela TCCuBLAS
    e liberada;
  - aquecimento descartado (ao menos N_WARMUP iteracoes e TEMPO_MIN_AQUECIMENTO_S
    segundos), depois N_REPETICOES medicoes; reporta mediana e desvio;
  - o resultado de uma repeticao e liberado antes de cronometrar a seguinte;
  - a ordem das abordagens varia por caso e semente num delineamento de Williams:
    cada uma ocupa cada posicao e sucede cada uma das outras com a mesma
    frequencia (coluna `posicao`);
  - tempo total: relogio do Python em volta da chamada (inclui calcular a ordem);
  - tempos por etapa nas abordagens de GPU: eventos da GPU (cudaEvent dentro da
    biblioteca C; cupy.cuda.Event no CuPy);
  - erro numerico contra uma referencia calculada em float64: a ultima repeticao
    por inteiro e uma amostra de cada uma das outras.

Metricas coletadas por abordagem e caso:
  - tempo total ponta a ponta (mediana e desvio)
  - tempos por etapa: transferencia host->device, calculo, device->host (vazios
    nas abordagens de CPU, assim como `gflops`)
  - razao transferencia/calculo
  - numero de multiplicacoes escalares (ordem otima e ordem ingenua) e o
    ganho algoritmico (ingenua / otima), independentes de hardware
  - FLOPs e GFLOPS: sobre o tempo de calculo (`gflops`) e sobre o tempo total
    (`gflops_total`, a forma comparavel entre CPU e GPU)
  - erro numerico maximo (absoluto e relativo) contra a referencia
  - uso de memoria da GPU (bytes)

Tambem sao gravados todas as repeticoes (sem resumir), a data e a hora de cada
medicao, a versao do codigo e a temperatura, os clocks e os motivos de limitacao
da GPU antes e depois das repeticoes.

Roda os casos para 30 sementes de dimensoes (valores das matrizes sempre com a
semente 42) e escreve, por semente, benchmarks_semente_<NN>.csv (resumo) e
repeticoes_semente_<NN>.csv, alem de ambiente.txt, em TCCuBLAS/resultados/,
qualquer que seja a pasta de onde o script for executado. Depois, gere tabelas e
graficos com analisar_resultados.py.

    python run_benchmarks.py                      # as 30 sementes
    python run_benchmarks.py 1 2 3                # so algumas
    python run_benchmarks.py --saida PASTA        # grava em outra pasta

Antes de medir, para (codigo 2) se faltar o CuPy ou a TCCuBLAS, ou se a biblioteca
estiver desatualizada (`--permitir-incompleto` mede assim mesmo). Um erro em uma
medicao nao interrompe as demais: fica registrado no ambiente.txt e o programa
termina com codigo 1, como quando ha resultado incorreto.
"""

import argparse
import csv
import datetime
import gc
import os
import statistics
import sys
import time
import traceback
from functools import reduce

import numpy as np

PASTA_TCC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PASTA_TCC not in sys.path:
    sys.path.insert(0, PASTA_TCC)
PASTA_RESULTADOS = os.path.join(PASTA_TCC, "resultados")

from generator import (
    gerar_dimensoes,
    gerar_cadeia,
    custo_parentizacao_otima,
    custo_ordem_ingenua,
    flops_da_ordem,
    tabela_divisoes,
)
from ambiente import (
    MonitorGPU,
    biblioteca_desatualizada,
    coletar,
    registrar_ambiente,
    versao_codigo,
)


try:
    import cupy as cp
    _TEM_CUPY = True
except Exception:
    _TEM_CUPY = False


try:
    from tccublas import multiplicar_cadeia as tcc_multiplicar_cadeia
    from tccublas import calcular_ordem as tcc_calcular_ordem
    from tccublas import pico_memoria_device as tcc_pico_memoria
    from tccublas import finalizar as tcc_finalizar
    from tccublas import versao_fontes as tcc_versao_fontes
    _TEM_LIB = True
except Exception as e:
    print(f"[aviso] biblioteca TCCuBLAS nao carregada: {e}")
    _TEM_LIB = False


# Duas fontes de aleatoriedade, independentes:
#  - SEMENTES_DIMS: sorteiam as DIMENSOES da cadeia (uma instancia por semente).
#    Sao elas que definem o custo das ordens e, portanto, o ganho da parentizacao.
#    Cada semente gera um CSV proprio (benchmarks_semente_<NN>.csv).
#  - SEMENTE_VALORES: preenche as matrizes. Fixa, pois os valores nao alteram o
#    tempo do sgemm.
SEMENTES_DIMS = list(range(1, 31))   # 30 sementes: 1..30
SEMENTE_VALORES = 42
N_WARMUP = 3        # minimo de iteracoes de aquecimento descartadas
TEMPO_MIN_AQUECIMENTO_S = 0.2   # tempo minimo de aquecimento (estabiliza os clocks)
N_REPETICOES = 10   # medicoes efetivas por caso e semente
TOLERANCIA = 5e-5   # maior erro aceito, relativo ao maior valor da referencia
                    # (os erros observados em float32 chegam a ~6e-6)

# Cada caso: (numero de matrizes, dimensao minima, dimensao maxima).
# Tres eixos de variacao:
#  - comprimento da cadeia (n = 3, 5, 8, 12), com dimensoes 32-1024;
#  - tamanho das matrizes (n = 8), mantendo maxima/minima = 32, de 16-512 a
#    256-8192;
#  - heterogeneidade das dimensoes (n = 8), repetida com maxima 512 e 4096: quase
#    homogenea (maxima/minima = 1,07; controle, onde a ordem quase nao importa),
#    moderada (4) e alta (32). Os casos 16-512, 32-1024 e 128-4096 servem a mais
#    de um eixo.
CASOS = [
    (3, 32, 1024),
    (5, 32, 1024),
    (8, 32, 1024),
    (12, 32, 1024),
    (8, 480, 512),
    (8, 128, 512),
    (8, 16, 512),
    (8, 64, 2048),
    (8, 3840, 4096),
    (8, 1024, 4096),
    (8, 128, 4096),
    (8, 256, 8192),
]

ETAPAS = ("h2d_s", "calculo_s", "d2h_s")

# Abordagens que multiplicam a cadeia da esquerda para a direita (custo da
# ordem ingenua, usado no calculo de FLOPs/GFLOPS).
ORDEM_INGENUA = {"encadeamento_simples", "biblioteca_esquerda_direita"}

# GPU alvo: GTX 1050 Ti com 4 GiB. O limite de 3,5 GiB deixa folga para o display
# e outros programas; a margem cobre o contexto CUDA e o cuBLAS. Dados em float32.
BYTES_FLOAT32 = 4
VRAM_LIMITE_BYTES = int(3.5 * 1024**3)
VRAM_MARGEM_BYTES = 256 * 1024**2


def _elementos_dos_produtos(dims, splits, i, j):
    """Elementos de todos os produtos (intermediarios e resultado) de i..j."""
    if i == j:
        return 0
    k = splits[i][j]
    return (dims[i] * dims[j + 1]
            + _elementos_dos_produtos(dims, splits, i, k)
            + _elementos_dos_produtos(dims, splits, k + 1, j))


def estimar_vram_bytes(dims):
    """
    Limite superior da VRAM necessaria (float32) na ordem que mais pede memoria, a
    otima ou a esquerda->direita: entradas, intermediarias e resultado somados, mais
    a margem. A TCCuBLAS reaproveita o espaco das matrizes ja consumidas e usa no
    maximo isso (o pico real esta na coluna vram_bytes).
    """
    n = len(dims) - 1
    entradas = sum(dims[i] * dims[i + 1] for i in range(n))
    otima = _elementos_dos_produtos(dims, tabela_divisoes(dims), 0, n - 1)
    esquerda = sum(dims[0] * dims[k] for k in range(2, n + 1))
    return BYTES_FLOAT32 * (entradas + max(otima, esquerda)) + VRAM_MARGEM_BYTES


# ---------------------------------------------------------------------------
# Abordagens a comparar. Cada uma recebe a lista de matrizes e devolve
# (produto como array NumPy, dicionario de tempos por etapa em segundos).
# O dicionario e vazio quando a abordagem nao separa etapas (CPU pura).
# ---------------------------------------------------------------------------
def encadeamento_simples(matrices):
    """Ordem ingenua: multiplica da esquerda para a direita."""
    return reduce(np.matmul, matrices), {}


def numpy_multidot(matrices):
    return np.linalg.multi_dot(matrices), {}


_EVENTOS_CUPY = []


def _multiplicar_cupy(matrizes_gpu, splits, i, j):
    """Produto das matrizes i..j, na GPU, na ordem da tabela de divisoes."""
    # Funcao do modulo, e nao interna a cupy_multidot: uma funcao interna que chama
    # a si mesma forma um ciclo de referencias, que mantem as matrizes de entrada na
    # GPU ate o coletor de lixo rodar e acumula memoria entre as repeticoes.
    if i == j:
        return matrizes_gpu[i]
    k = splits[i][j]
    return cp.matmul(_multiplicar_cupy(matrizes_gpu, splits, i, k),
                     _multiplicar_cupy(matrizes_gpu, splits, k + 1, j))


def cupy_multidot(matrices):
    """
    CuPy com a ordem otima: o CuPy nao possui multi_dot, entao a ordem vem da DP em
    Python e cada produto e um cp.matmul. Como na TCCuBLAS, as etapas sao medidas
    com eventos da GPU, sem sincronizar entre elas.
    """
    dims = [matrices[0].shape[0]] + [m.shape[1] for m in matrices]
    splits = tabela_divisoes(dims)
    if not _EVENTOS_CUPY:
        _EVENTOS_CUPY.extend(cp.cuda.Event() for _ in range(6))
    ev = _EVENTOS_CUPY

    ev[0].record()                                   # (1/3) host -> device
    gpu_mats = [cp.asarray(m) for m in matrices]
    ev[1].record()

    ev[2].record()                                   # (2/3) calculo
    resultado_gpu = _multiplicar_cupy(gpu_mats, splits, 0, len(gpu_mats) - 1)
    ev[3].record()

    ev[4].record()                                   # (3/3) device -> host
    resultado = cp.asnumpy(resultado_gpu)
    ev[5].record()
    ev[5].synchronize()

    return resultado, {
        "h2d_s": cp.cuda.get_elapsed_time(ev[0], ev[1]) / 1e3,
        "calculo_s": cp.cuda.get_elapsed_time(ev[2], ev[3]) / 1e3,
        "d2h_s": cp.cuda.get_elapsed_time(ev[4], ev[5]) / 1e3,
    }


def _tempos_da_biblioteca(t):
    # TCCuBLAS: tempos por etapa medidos DENTRO da biblioteca C (ms -> s).
    return {
        "h2d_s": t["h2d_ms"] / 1e3,
        "calculo_s": t["calculo_ms"] / 1e3,
        "d2h_s": t["d2h_ms"] / 1e3,
    }


def biblioteca_desenvolvida(matrices):
    # TCCuBLAS com a ordem otima (programacao dinamica) e cadeia residente na GPU.
    resultado, t = tcc_multiplicar_cadeia(matrices, ordem="otima")
    return resultado, _tempos_da_biblioteca(t)


def biblioteca_esquerda_direita(matrices):
    # A mesma biblioteca, sem otimizar a ordem (esquerda -> direita).
    resultado, t = tcc_multiplicar_cadeia(matrices, ordem="esquerda_direita")
    return resultado, _tempos_da_biblioteca(t)


def cronometrar(func, matrices, n_warmup, n_repeticoes, tempo_min_aquecimento=0.0,
                sonda=None, apos_repeticao=None):
    """
    Executa aquecimento e depois mede n_repeticoes vezes.
    Retorna (tempos totais em s, resultado da ultima execucao, lista de
    dicionarios de etapas, um por repeticao). `sonda`, se dada, e chamada logo
    antes e logo depois das repeticoes medidas; `apos_repeticao` recebe o
    resultado de cada repeticao, fora do tempo medido.
    """
    # Aquecimento: resultados descartados.
    inicio_aquecimento = time.perf_counter()
    feitas = 0
    while (feitas < n_warmup
           or time.perf_counter() - inicio_aquecimento < tempo_min_aquecimento):
        func(matrices)
        feitas += 1

    tempos = []
    etapas = []
    resultado = None
    if sonda is not None:
        sonda()
    for _ in range(n_repeticoes):
        resultado = None        # libera o resultado anterior fora do tempo medido
        inicio = time.perf_counter()
        resultado, e = func(matrices)
        fim = time.perf_counter()
        tempos.append(fim - inicio)
        etapas.append(e)
        if apos_repeticao is not None:
            apos_repeticao(resultado)
    if sonda is not None:
        sonda()
    return tempos, resultado, etapas


def amostrar(matriz, por_eixo=64):
    """Copia de uma grade de elementos (cerca de por_eixo em cada dimensao)."""
    return matriz[::max(1, matriz.shape[0] // por_eixo),
                  ::max(1, matriz.shape[1] // por_eixo)].copy()


def conferir_resultados(resultado, amostras, referencia):
    """
    Compara com a referencia em float64 o resultado da ultima repeticao (inteiro) e
    a amostra de cada repeticao. Retorna (erro absoluto maximo, erro relativo ao
    maior valor da referencia, correto).
    """
    pares = [(resultado, referencia)]
    pares += [(a, amostrar(referencia)) for a in amostras]
    if any(r.dtype != np.float32 or r.shape != ref.shape for r, ref in pares):
        return float("inf"), float("inf"), False
    # np.max (e nao max) propaga NaN, que tambem reprova.
    erro_abs = float(np.max([np.max(np.abs(r - ref)) for r, ref in pares]))
    escala = float(np.max(np.abs(referencia))) or 1.0
    erro_rel = erro_abs / escala
    return erro_abs, erro_rel, bool(erro_rel <= TOLERANCIA)


def mediana_etapa(etapas, chave):
    """Mediana de uma etapa entre as repeticoes, ou None se nao existir."""
    valores = [e[chave] for e in etapas if chave in e]
    return statistics.median(valores) if valores else None


def memoria_gpu_bytes(nome):
    
    #Uso de memoria da GPU da abordagem, em bytes ("None" se nao se aplica).
    if nome == "cupy_multidot" and _TEM_CUPY:
        return cp.get_default_memory_pool().total_bytes()
    if nome in ("biblioteca_desenvolvida", "biblioteca_esquerda_direita") and _TEM_LIB:
        return tcc_pico_memoria()
    return None


def vazio_se_none(valor):
    return "" if valor is None else valor


def liberar_memoria_gpu():
    """Cada abordagem comeca sem memoria de GPU retida por ela ou pelas outras."""
    gc.collect()
    if _TEM_CUPY:
        cp.get_default_memory_pool().free_all_blocks()
        cp.get_default_pinned_memory_pool().free_all_blocks()
    if _TEM_LIB:
        tcc_finalizar()


def ordens_williams(k):
    """
    Delineamento de Williams para k abordagens: ordens em que cada uma ocupa cada
    posicao, e sucede cada uma das outras, o mesmo numero de vezes (k ordens se k
    for par, 2k se for impar).
    """
    base, baixo, alto = [0], 1, k - 1
    while len(base) < k:
        base.append(baixo)
        baixo += 1
        if len(base) < k:
            base.append(alto)
            alto -= 1
    ordens = [[(x + r) % k for x in base] for r in range(k)]
    if k % 2:
        ordens += [o[::-1] for o in ordens]
    return ordens


CAMPOS_CSV = [
    "semente", "caso_n", "dim_min", "dim_max", "dims", "abordagem", "posicao",
    "total_mediana_s", "total_desvio_s",
    "h2d_s", "calculo_s", "d2h_s", "razao_transf_calculo",
    "custo_otimo_mults", "custo_ingenuo_mults", "ganho_algoritmico",
    "flops", "gflops", "gflops_total",
    "erro_abs_max", "erro_rel_max", "correto",
    "vram_bytes",
    "inicio_execucao", "data_hora", "versao_codigo",
    "gpu_temp_ini_c", "gpu_temp_fim_c",
    "gpu_clock_sm_ini_mhz", "gpu_clock_sm_fim_mhz",
    "gpu_clock_mem_ini_mhz", "gpu_clock_mem_fim_mhz",
    "gpu_limitacao",
]

CAMPOS_REPETICOES = [
    "semente", "caso_n", "dim_min", "dim_max", "abordagem", "posicao", "repeticao",
    "total_s", "h2d_s", "calculo_s", "d2h_s", "inicio_execucao", "versao_codigo",
]


def nome_csv(semente):
    # A semente das dimensoes aparece no nome do arquivo.
    return f"benchmarks_semente_{semente:02d}.csv"


def nome_csv_repeticoes(semente):
    return f"repeticoes_semente_{semente:02d}.csv"


def agora():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def colunas_da_gpu(leituras):
    """Colunas do CSV a partir das leituras antes e depois das repeticoes."""
    antes, depois = leituras
    colunas = {}
    for coluna, chave in (("gpu_temp_{}_c", "temp_c"),
                          ("gpu_clock_sm_{}_mhz", "clock_sm_mhz"),
                          ("gpu_clock_mem_{}_mhz", "clock_mem_mhz")):
        colunas[coluna.format("ini")] = vazio_se_none(antes[chave])
        colunas[coluna.format("fim")] = vazio_se_none(depois[chave])
    motivos = [l["limitacao"] for l in leituras if l["limitacao"] is not None]
    colunas["gpu_limitacao"] = f"0x{motivos[0] | motivos[-1]:x}" if motivos else ""
    return colunas


def gravar_csv(caminho, linhas, campos=CAMPOS_CSV):
    # Formato pt-BR (abre direto no Excel). Para ler com pandas:
    # pd.read_csv(caminho, sep=";", decimal=",").
    def formatar(valor):
        if isinstance(valor, float):
            return repr(valor).replace(".", ",")
        return valor

    with open(caminho, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=campos, delimiter=";")
        writer.writeheader()
        for linha in linhas:
            writer.writerow({k: formatar(v) for k, v in linha.items()})


def verificar_preparo():
    """Problemas que deixariam a coleta incompleta ou com a biblioteca errada."""
    problemas = []
    if not _TEM_LIB:
        problemas.append("a biblioteca TCCuBLAS nao carregou (compile com make ou "
                         "compilar_windows.bat)")
    else:
        motivo = biblioteca_desatualizada(tcc_versao_fontes())
        if motivo:
            problemas.append(f"a biblioteca compilada nao corresponde ao codigo atual "
                             f"({motivo}; recompile)")
    if not _TEM_CUPY:
        problemas.append("o CuPy nao esta disponivel (pip install -r requirements.txt)")
    return problemas


def main():
    argumentos = argparse.ArgumentParser(description="Benchmark de cadeias de matrizes.")
    argumentos.add_argument("sementes", nargs="*", type=int,
                            help="sementes das dimensoes (padrao: 1 a 30)")
    argumentos.add_argument("--saida", default=PASTA_RESULTADOS,
                            help="pasta dos resultados (padrao: TCCuBLAS/resultados)")
    argumentos.add_argument("--permitir-incompleto", action="store_true",
                            help="mede mesmo sem o CuPy ou a TCCuBLAS, ou com a biblioteca "
                                 "desatualizada")
    opcoes = argumentos.parse_args()
    sementes = opcoes.sementes or SEMENTES_DIMS
    pasta = os.path.abspath(opcoes.saida)

    problemas = verificar_preparo()
    for problema in problemas:
        print(f"[{'aviso' if opcoes.permitir_incompleto else 'erro'}] {problema}.")
    if problemas and not opcoes.permitir_incompleto:
        print("Nada foi medido. Para medir assim mesmo, use --permitir-incompleto.")
        return 2

    execucao = {"inicio_execucao": agora(), "versao_codigo": versao_codigo(),
                "monitor": MonitorGPU()}

    os.makedirs(pasta, exist_ok=True)

    # Monta a lista de abordagens disponiveis neste ambiente.
    abordagens = [
        ("encadeamento_simples", encadeamento_simples),
        ("numpy_multidot", numpy_multidot),
    ]
    if _TEM_CUPY:
        abordagens.append(("cupy_multidot", cupy_multidot))
    if _TEM_LIB:
        abordagens.append(("biblioteca_desenvolvida", biblioteca_desenvolvida))
        abordagens.append(("biblioteca_esquerda_direita", biblioteca_esquerda_direita))

    itens_ambiente = coletar()
    concluidas, falhas, incorretas = [], [], []

    def gravar_ambiente(fim):
        # Gravado no inicio e apos cada semente: uma execucao interrompida tambem
        # deixa o ambiente e as falhas registrados.
        registrar_ambiente(
            os.path.join(pasta, "ambiente.txt"),
            itens=itens_ambiente,
            extras=[("inicio_execucao", execucao["inicio_execucao"]),
                    ("fim_execucao", fim),
                    ("sementes_nesta_execucao", " ".join(map(str, sementes))),
                    ("sementes_concluidas", " ".join(map(str, concluidas))),
                    ("repeticoes_por_caso", N_REPETICOES),
                    ("aquecimento",
                     f"min. {N_WARMUP} iteracoes e {TEMPO_MIN_AQUECIMENTO_S} s"),
                    ("semente_valores", SEMENTE_VALORES),
                    ("tolerancia_erro_relativo", TOLERANCIA),
                    ("resultados_incorretos", len(incorretas)),
                    ("falhas", len(falhas))]
            + [(f"falha_{i}", texto) for i, texto in enumerate(falhas, start=1)])

    gravar_ambiente("nao concluida")
    for semente in sementes:
        print(f"\n######## Semente das dimensoes: {semente} ########")
        linhas_csv, repeticoes = executar_semente(semente, abordagens, execucao, falhas)
        gravar_csv(os.path.join(pasta, nome_csv_repeticoes(semente)), repeticoes,
                   CAMPOS_REPETICOES)
        caminho = os.path.join(pasta, nome_csv(semente))
        gravar_csv(caminho, linhas_csv)
        print(f"Resultados da semente {semente} gravados em {caminho}")
        incorretas += [linha for linha in linhas_csv if not linha["correto"]]
        concluidas.append(semente)
        gravar_ambiente("nao concluida")
    gravar_ambiente(agora())

    print(f"\nFim: {len(concluidas)} semente(s); falhas: {len(falhas)}; "
          f"resultados incorretos: {len(incorretas)}.")
    for texto in falhas:
        print(f"  {texto}")
    return 1 if falhas or incorretas else 0


def registrar_falha(falhas, semente, caso, etapa, motivo):
    n, dmin, dmax = caso
    texto = f"semente {semente}, n={n} {dmin}-{dmax}, {etapa}: {motivo}"
    falhas.append(" ".join(texto.split()))     # uma linha por falha
    print(f"[erro] {falhas[-1]}")


def preparar_caso(dims):
    """Matrizes, custos das duas ordens e referencia em float64 de um caso."""
    matrices = gerar_cadeia(dims, SEMENTE_VALORES)

    # Custos independentes de hardware (calculados, nao cronometrados).
    custo_otimo = custo_parentizacao_otima(dims)
    custo_ingenuo = custo_ordem_ingenua(dims)

    print(f"\n=== Caso n={len(dims) - 1} dims={dims} ===")
    print(f"Custo otimo (DP em Python)   : {custo_otimo}")
    print(f"Custo ingenuo (esq->dir)     : {custo_ingenuo}")
    if custo_otimo:
        print(f"Ganho algoritmico (ing/otim) : {custo_ingenuo / custo_otimo:.2f}x")
    if _TEM_LIB:
        # A DP em C deve coincidir com a DP em Python (verificacao cruzada).
        custo_otimo_c, _ = tcc_calcular_ordem(dims)
        print(f"Custo otimo (DP na lib C)    : {custo_otimo_c}")
        # `if` e nao `assert`: a verificacao vale tambem com `python -O`. O erro vira
        # uma falha registrada do caso (ver executar_semente).
        if custo_otimo_c != custo_otimo:
            raise RuntimeError(f"DP em C ({custo_otimo_c}) diverge da DP em Python "
                               f"({custo_otimo})")

    # Referencia de corretude: a mesma cadeia em float64.
    if not all(m.dtype == np.float32 for m in matrices):
        raise RuntimeError("a cadeia gerada deve ser float32")
    referencia = np.linalg.multi_dot([m.astype(np.float64) for m in matrices])
    return matrices, custo_otimo, custo_ingenuo, referencia


def executar_semente(semente, abordagens, execucao, falhas):
    """
    Mede todos os casos de uma semente. Um erro em uma abordagem (por exemplo, falta
    de memoria na GPU) e acrescentado a `falhas` e a medicao segue nas demais.
    """
    linhas_csv = []
    linhas_repeticoes = []
    ordens = ordens_williams(len(abordagens))
    for indice_caso, caso in enumerate(CASOS):
        n, dmin, dmax = caso
        try:
            dims = gerar_dimensoes(n, dmin, dmax, semente)
            vram_estimada = estimar_vram_bytes(dims)
            if vram_estimada > VRAM_LIMITE_BYTES:
                registrar_falha(falhas, semente, caso, "caso pulado",
                                f"VRAM estimada {vram_estimada / 1024**3:.2f} GiB acima do "
                                f"limite de {VRAM_LIMITE_BYTES / 1024**3:.2f} GiB")
                continue
            matrices, custo_otimo, custo_ingenuo, referencia = preparar_caso(dims)
        except Exception as erro:
            traceback.print_exc()
            registrar_falha(falhas, semente, caso, "preparacao",
                            f"{type(erro).__name__}: {erro}")
            continue

        ordem = ordens[(semente - 1 + indice_caso) % len(ordens)]
        for posicao, indice in enumerate(ordem, start=1):
            nome, func = abordagens[indice]
            identificacao = {"semente": semente, "caso_n": n, "dim_min": dmin,
                             "dim_max": dmax}
            try:
                linha, repeticoes = medir_abordagem(
                    nome, func, matrices, referencia, execucao, identificacao, posicao,
                    dims, custo_otimo, custo_ingenuo)
            except Exception as erro:
                traceback.print_exc()
                registrar_falha(falhas, semente, caso, nome,
                                f"{type(erro).__name__}: {erro}")
                continue
            linhas_csv.append(linha)
            linhas_repeticoes.extend(repeticoes)

    return linhas_csv, linhas_repeticoes


def medir_abordagem(nome, func, matrices, referencia, execucao, identificacao, posicao,
                    dims, custo_otimo, custo_ingenuo):
    """Mede uma abordagem em um caso: (linha do resumo, linhas das repeticoes)."""
    liberar_memoria_gpu()

    leituras = []
    amostras = []
    data_hora = agora()
    tempos, resultado, etapas = cronometrar(
        func, matrices, N_WARMUP, N_REPETICOES, TEMPO_MIN_AQUECIMENTO_S,
        sonda=lambda: leituras.append(execucao["monitor"].ler()),
        apos_repeticao=lambda r: amostras.append(amostrar(r)),
    )
    vram = memoria_gpu_bytes(nome)
    linhas_repeticoes = [{
        **identificacao, "abordagem": nome, "posicao": posicao, "repeticao": repeticao,
        "total_s": total,
        **{chave: e.get(chave, "") for chave in ETAPAS},
        "inicio_execucao": execucao["inicio_execucao"],
        "versao_codigo": execucao["versao_codigo"],
    } for repeticao, (total, e) in enumerate(zip(tempos, etapas), start=1)]

    # Erro numerico contra a referencia: todas as repeticoes (por amostra) e a
    # ultima por inteiro.
    erro_abs, erro_rel, correto = conferir_resultados(resultado, amostras, referencia)

    # Tempos: total e por etapa (as abordagens de CPU nao separam etapas).
    total_mediana = statistics.median(tempos)
    total_desvio = statistics.pstdev(tempos) if len(tempos) > 1 else 0.0
    h2d = mediana_etapa(etapas, "h2d_s")
    calculo = mediana_etapa(etapas, "calculo_s")
    d2h = mediana_etapa(etapas, "d2h_s")

    razao = None
    if h2d is not None and d2h is not None and calculo:
        razao = (h2d + d2h) / calculo

    custo_usado = custo_ingenuo if nome in ORDEM_INGENUA else custo_otimo
    flops = flops_da_ordem(custo_usado)
    gflops = flops / calculo / 1e9 if calculo else None
    gflops_total = flops / total_mediana / 1e9 if total_mediana > 0 else None

    texto_calculo = "-" if calculo is None else f"{calculo:.6f}s"
    print(f"  {nome:26s} total={total_mediana:.6f}s "
          f"(desvio {total_desvio:.6f}s) "
          f"calculo={texto_calculo} "
          f"GFLOPS_total={gflops_total or 0:.2f} "
          f"erro_rel={erro_rel:.2e} correto={correto}")

    linha = {
        **identificacao,
        "dims": "x".join(map(str, dims)),
        "abordagem": nome,
        "posicao": posicao,
        "total_mediana_s": total_mediana,
        "total_desvio_s": total_desvio,
        "h2d_s": vazio_se_none(h2d),
        "calculo_s": vazio_se_none(calculo),
        "d2h_s": vazio_se_none(d2h),
        "razao_transf_calculo": vazio_se_none(razao),
        "custo_otimo_mults": custo_otimo,
        "custo_ingenuo_mults": custo_ingenuo,
        "ganho_algoritmico": custo_ingenuo / custo_otimo if custo_otimo else "",
        "flops": flops,
        "gflops": vazio_se_none(gflops),
        "gflops_total": vazio_se_none(gflops_total),
        "erro_abs_max": erro_abs,
        "erro_rel_max": erro_rel,
        "correto": correto,
        "vram_bytes": vazio_se_none(vram),
        "inicio_execucao": execucao["inicio_execucao"],
        "data_hora": data_hora,
        "versao_codigo": execucao["versao_codigo"],
        **colunas_da_gpu(leituras),
    }
    return linha, linhas_repeticoes


if __name__ == "__main__":
    sys.exit(main())
