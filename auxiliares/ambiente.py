"""
Coleta o ambiente de execucao (CPU, RAM, BLAS do NumPy, GPU, CUDA e versoes),
a versao do codigo e o estado da GPU durante as medicoes, para acompanhar os
resultados. Cada item que nao puder ser obtido e gravado como "indisponivel". Nao
grava nome de usuario nem nome da maquina.
"""

import ctypes
import glob
import hashlib
import os
import platform
import re
import subprocess
import sys

import numpy as np

from versao_fontes import FONTES_DA_BIBLIOTECA, resumo

INDISPONIVEL = "indisponivel"
PASTA_TCC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Arquivos que determinam o que e medido (FONTES_DA_BIBLIOTECA: o codigo da
# biblioteca e o Makefile, que define como se compila).
FONTES = FONTES_DA_BIBLIOTECA + ("tccublas.py", "auxiliares/run_benchmarks.py",
                                 "auxiliares/generator.py")
BIBLIOTECA = "libTCCuBLAS.dll" if sys.platform == "win32" else "libTCCuBLAS.so"


def _tentar(funcao):
    try:
        valor = funcao()
    except Exception:
        return INDISPONIVEL
    return valor if valor not in (None, "") else INDISPONIVEL


def _saida(comando):
    return subprocess.run(comando, capture_output=True, text=True, timeout=20,
                          check=True).stdout.strip()


def modelo_cpu():
    if sys.platform == "win32":
        import winreg
        chave = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, chave) as k:
            return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
    with open("/proc/cpuinfo", encoding="utf-8") as f:
        for linha in f:
            if linha.startswith("model name"):
                return linha.split(":", 1)[1].strip()
    return None


def ram_gib():
    if sys.platform == "win32":
        class Estado(ctypes.Structure):
            _fields_ = [("tamanho", ctypes.c_ulong), ("carga", ctypes.c_ulong)] + [
                (nome, ctypes.c_ulonglong) for nome in
                ("total", "livre", "pag_total", "pag_livre", "virt_total",
                 "virt_livre", "virt_extra")]

        e = Estado()
        e.tamanho = ctypes.sizeof(e)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(e)):
            return None
        total = e.total
    else:
        total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    return f"{total / 1024**3:.1f}"


def blas_do_numpy():
    info = np.show_config(mode="dicts")["Build Dependencies"]["blas"]
    return f"{info.get('name')} {info.get('version')}"


def _funcao_openblas(nome):
    """Procura `nome` (com os sufixos usuais) na OpenBLAS que acompanha o NumPy."""
    pasta = os.path.dirname(os.path.dirname(np.__file__))
    candidatos = glob.glob(os.path.join(pasta, "numpy.libs", "*openblas*"))
    candidatos += glob.glob(os.path.join(os.path.dirname(np.__file__), ".libs", "*openblas*"))
    for caminho in candidatos:
        biblioteca = ctypes.CDLL(caminho)
        for simbolo in (f"{nome}64_", f"scipy_{nome}64_", nome):
            funcao = getattr(biblioteca, simbolo, None)
            if funcao is not None:
                return funcao
    return None


def threads_blas():
    funcao = _funcao_openblas("openblas_get_num_threads")
    funcao.restype = ctypes.c_int
    return funcao()


def configuracao_blas():
    funcao = _funcao_openblas("openblas_get_config")
    funcao.restype = ctypes.c_char_p
    return funcao().decode("ascii", "replace").strip()


def gpu():
    return _saida(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                   "--format=csv,noheader"])


def _versao_cuda(numero):
    # CUDA codifica a versao como 12060 -> 12.6
    return f"{numero // 1000}.{numero % 1000 // 10}"


def cuda_runtime():
    import cupy as cp
    return _versao_cuda(cp.cuda.runtime.runtimeGetVersion())


def cuda_do_driver():
    import cupy as cp
    return _versao_cuda(cp.cuda.runtime.driverGetVersion())


def nvcc():
    return re.search(r"release [\d.]+, V[\d.]+", _saida(["nvcc", "--version"])).group(0)


def versao_codigo():
    """Resumo (SHA-256, 12 digitos) dos fontes; igual no Windows e no Linux."""
    return resumo(FONTES, PASTA_TCC)


def hash_biblioteca():
    with open(os.path.join(PASTA_TCC, BIBLIOTECA), "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:12]


def biblioteca_desatualizada(versao_compilada):
    """
    Motivo (texto) se a biblioteca carregada nao corresponde aos fontes atuais, ou
    None se corresponde. `versao_compilada` e o que ela devolve em
    TCCuda_versao_fontes() (tccublas.versao_fontes()).

    A comparacao e pelo conteudo dos fontes, e nao pela data dos arquivos: uma
    biblioteca antiga copiada por cima (com data mais nova) tambem e detectada.
    Se a biblioteca foi compilada sem o resumo (Python ausente no build), cai na
    comparacao de datas, mais fraca.
    """
    atual = resumo(FONTES_DA_BIBLIOTECA, PASTA_TCC)
    if versao_compilada is None:
        return "biblioteca anterior a TCCuda_versao_fontes"
    if versao_compilada != "desconhecida":
        if versao_compilada != atual:
            return f"compilada dos fontes {versao_compilada}, fontes atuais {atual}"
        return None
    try:
        compilada = os.path.getmtime(os.path.join(PASTA_TCC, BIBLIOTECA))
    except OSError:
        return None
    if any(os.path.getmtime(os.path.join(PASTA_TCC, nome)) > compilada
           for nome in FONTES_DA_BIBLIOTECA):
        return "versao dos fontes desconhecida e biblioteca mais antiga que o codigo"
    return None


def plano_de_energia():
    if sys.platform != "win32":
        return None
    saida = subprocess.run(["powercfg", "/getactivescheme"], capture_output=True,
                           timeout=20, check=True).stdout
    return saida.decode("oem", "replace").split(":", 1)[-1].strip()


class MonitorGPU:
    """
    Le temperatura, clocks e motivos de limitacao da GPU 0 pela NVML (a biblioteca
    usada pelo nvidia-smi), sem iniciar outro processo. Se a NVML nao estiver
    disponivel, as leituras vem vazias.
    """

    def __init__(self):
        self._nvml = None
        try:
            nome = "nvml.dll" if sys.platform == "win32" else "libnvidia-ml.so.1"
            nvml = ctypes.CDLL(nome)
            self._gpu = ctypes.c_void_p()
            if nvml.nvmlInit_v2() != 0:
                return
            if nvml.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(self._gpu)) != 0:
                return
            self._nvml = nvml
        except (OSError, AttributeError):
            pass

    def _ler(self, funcao, *argumentos, tipo=ctypes.c_uint):
        if self._nvml is None:
            return None
        valor = tipo()
        f = getattr(self._nvml, funcao, None)
        if f is None or f(self._gpu, *argumentos, ctypes.byref(valor)) != 0:
            return None
        return valor.value

    def ler(self):
        return {
            "temp_c": self._ler("nvmlDeviceGetTemperature", 0),
            "clock_sm_mhz": self._ler("nvmlDeviceGetClockInfo", 1),
            "clock_mem_mhz": self._ler("nvmlDeviceGetClockInfo", 2),
            "limitacao": self._ler("nvmlDeviceGetCurrentClocksThrottleReasons",
                                   tipo=ctypes.c_ulonglong),
        }


def coletar():
    """Lista de pares (nome, valor)."""
    itens = [
        ("plataforma", platform.platform),
        ("cpu", modelo_cpu),
        ("cpu_threads_logicas", os.cpu_count),
        ("ram_gib", ram_gib),
        ("python", platform.python_version),
        ("numpy", lambda: np.__version__),
        ("numpy_blas", blas_do_numpy),
        ("numpy_blas_config", configuracao_blas),
        ("numpy_blas_threads", threads_blas),
        ("cupy", lambda: __import__("cupy").__version__),
        ("gpu_nome_driver_vram", gpu),
        ("cuda_runtime_cupy", cuda_runtime),
        ("cuda_max_suportado_driver", cuda_do_driver),
        ("nvcc", nvcc),
        ("plano_de_energia", plano_de_energia),
        ("versao_codigo", versao_codigo),
        ("hash_biblioteca", hash_biblioteca),
    ]
    return [(nome, _tentar(funcao)) for nome, funcao in itens]


def registrar_ambiente(caminho, extras=(), itens=None):
    """Grava `itens` (padrao: uma nova coleta do ambiente) seguidos de `extras`."""
    with open(caminho, "w", encoding="utf-8", newline="\n") as f:
        for nome, valor in list(coletar() if itens is None else itens) + list(extras):
            f.write(f"{nome}={valor}\n")


if __name__ == "__main__":
    for nome, valor in coletar():
        print(f"{nome}={valor}")
