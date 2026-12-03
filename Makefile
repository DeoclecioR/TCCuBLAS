# ---------------------------------------------------------------------------
# Makefile da biblioteca TCCuBLAS. Funciona no Windows (nvcc + MSVC, via
# mingw32-make) e em Linux / WSL2 / Docker (nvcc + gcc, via make).
# Alvo de referencia: NVIDIA GeForce GTX 1050 Ti (4 GB, Pascal, sm_61), float32.
#
# Uso:
#   make                      # compila para sm_61 (GTX 1050 Ti)
#   make CUDA_ARCH=sm_75      # compila para outra GPU
#   make PYTHON=py            # outro comando para o Python (gera versao_fontes.h)
#   make clean                # remove artefatos
#
# No Windows rode pelo compilar_windows.bat (localiza o MSVC e chama este
# Makefile) ou a partir de um "x64 Native Tools Command Prompt".
#
# Gera:
#   libTCCuBLAS.{dll|so}   biblioteca compartilhada
#   tccublas{.exe}         executavel de linha de comando
#   versao_fontes.h        resumo dos fontes, embutido na biblioteca
#                          (TCCuda_versao_fontes); sem Python, fica "desconhecida"
# ---------------------------------------------------------------------------

NVCC := nvcc

# sm_61 = GTX 1050 Ti (compute capability 6.1). Sobrescreva se usar outra GPU.
CUDA_ARCH ?= sm_61

# -O3                       otimizacao agressiva
# -arch=$(CUDA_ARCH)        codigo para a GPU alvo
ifeq ($(OS),Windows_NT)
# MSVC: sem -fPIC; o nvcc pode recusar versoes novas do Visual Studio.
# -DTCCUDA_BUILD: exporta os simbolos da DLL (ver TCCuBLAS.h).
# -Xcompiler /MD: CRT dinamico (ucrtbase.dll). Com o CRT estatico (padrao do nvcc),
#   a DLL teria um runtime de C proprio, e um FILE* aberto pelo programa que a usa
#   (TCCuda_imprimir_resultado) seria invalido dentro dela.
# -Xlinker /NODEFAULTLIB:LIBCMT: o cudart_static pede o CRT estatico (LIBCMT); sem
#   isto os dois CRTs entrariam na DLL (aviso LNK4098).
NVCCFLAGS := -O3 -arch=$(CUDA_ARCH) -allow-unsupported-compiler -Xcompiler /MD -Xlinker /NODEFAULTLIB:LIBCMT
LIB_FLAGS := -DTCCUDA_BUILD
LIB_EXT := dll
EXE_EXT := .exe
RM := cmd /C del /Q /F
PYTHON ?= python
LIB_LIMPEZA := libTCCuBLAS.dll libTCCuBLAS.lib libTCCuBLAS.exp tccublas.exe tccublas.lib tccublas.exp versao_fontes.h
else
# -Xcompiler -fPIC: codigo independente de posicao (exigido pelo .so)
NVCCFLAGS := -O3 -arch=$(CUDA_ARCH) -Xcompiler -fPIC
LIB_FLAGS :=
LIB_EXT := so
EXE_EXT :=
RM := rm -f
PYTHON ?= python3
LIB_LIMPEZA := libTCCuBLAS.so tccublas versao_fontes.h
endif
LDFLAGS := -lcublas

TCC_LIB := libTCCuBLAS.$(LIB_EXT)
TCC_BIN := tccublas$(EXE_EXT)
VERSAO_H := versao_fontes.h

.DEFAULT_GOAL := all
.PHONY: all clean

all: $(TCC_LIB) $(TCC_BIN)

# Resumo dos fontes. O arquivo antigo e apagado antes: se o Python faltar, a
# biblioteca fica com versao "desconhecida" em vez de um resumo desatualizado.
$(VERSAO_H): TCCuBLAS.cu TCCuBLAS.h Makefile auxiliares/versao_fontes.py
	-$(RM) $(VERSAO_H)
	-$(PYTHON) auxiliares/versao_fontes.py $(VERSAO_H)

# O proprio Makefile e dependencia: mudar as opcoes de compilacao recompila.
$(TCC_LIB): TCCuBLAS.cu TCCuBLAS.h Makefile $(VERSAO_H)
	$(NVCC) $(NVCCFLAGS) $(LIB_FLAGS) --shared -o $@ TCCuBLAS.cu $(LDFLAGS)

$(TCC_BIN): tccublas_cli.cu TCCuBLAS.cu TCCuBLAS.h Makefile $(VERSAO_H)
	$(NVCC) $(NVCCFLAGS) $(LIB_FLAGS) -o $@ tccublas_cli.cu TCCuBLAS.cu $(LDFLAGS)

clean:
	-$(RM) $(LIB_LIMPEZA)
