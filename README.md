# TCCuBLAS

Biblioteca em C/CUDA que realiza operações entre matrizes densas, com
float32 na GPU** usando o cuBLAS. Ela lê as matrizes de arquivos TXT, ou recebe via Python Bindings,
e imprime as dimensões do resultado, a matriz e o tempo decorrido.

Além de soma, subtração e multiplicação de duas matrizes, ela multiplica **cadeias de
matrizes** `A1·A2·…·An` escolhendo a **ordem ótima de parentização por programação
dinâmica**: a ordem é calculada no host, as matrizes são enviadas à GPU uma única vez,
os produtos parciais ficam na GPU e só o resultado final volta.

## Estrutura

| Arquivo | Função |
**Núcleo da biblioteca**
| `TCCuBLAS.h` | API pública (tipos, constantes e funções) |
| `TCCuBLAS.cu` | Implementação |
| `tccublas.py` | Binding Python (`ctypes`) da biblioteca |
| `tccublas_cli.cu` | Programa de linha de comando para executar a biblioteca
| `Makefile` | Compila a biblioteca e o executável (Windows e Linux) |
| `compilar_windows.bat` | No Windows, localiza o MSVC e chama o `Makefile` |


*Se o seu intuito é reutilizar a biblioteca em outro projeto pule para: https://github.com/DeoclecioR/TCCuBLAS#usar-a-tccublas-em-outro-projeto*



**PARA FINS DE REPRODUÇÃO DOS RESULTADOS**
| `auxiliares/generator.py`, `auxiliares/run_benchmarks.py` | Cadeias de matrizes de referência e benchmark que compara a TCCuBLAS com NumPy e CuPy |
| `Dockerfile`, `docker-compose.yml`, `.dockerignore` | Execução do benchmark em container |
| `requirements.txt` | Dependências Python fixadas (NumPy 1.26.4 e CuPy 13.3.0) |
|`versao_fontes`| Programa que gera e compara o hash SHA-256 da biblioteca e dependências|

**AUXILIARES**
| `auxiliares/gerar_matrizes_txt.py` | Gera duas matrizes float32 em TXT, foi utilizado para testar a leitura e funcionamento da biblioteca |
| `auxiliares/teste_binding.py` | Testes do binding (DP, parentização e operações) contra o NumPy, utilizei para testar o binding com python verificando correspondência e corretude |
| `exemplos/exemplo_c.c`, `exemplos/exemplo.py` | Exemplos de uso da biblioteca em outro projeto (C e Python) |
|`analisar_resultados`| Função que analisa os dados dos CSVs gerados e resume nas tabelas e gráficos|

## Softwares necessários PARA REPRODUÇÃO DOS RESULTADOS

Uma **GPU NVIDIA** com driver instalado (`nvidia-smi`). 

- GPU de referência: **NVIDIA GeForce GTX 1050 Ti, 4 GB** (Pascal, `sm_61`).

**SOFTWARES NECESSÀRIOS**

Versões usadas e validadas:
Softwares e suas versões para **reprodução dos resultados**
| Driver NVIDIA | 582.78 | 
| CUDA Toolkit (`nvcc`, cuBLAS) | 12.6 | 
| Compilador C/C++ | MSVC v143, toolset 14.36 (VS 2022 17.6) | 
| Make | GNU Make 4.4.1 (`mingw32-make`) | 
| Python + NumPy (para gerar as matrizes) | 3.12 + NumPy 1.26.4 | 
| CuPy | 13.3.0


**OBSERVAÇÕES**

- **Não funciona com CUDA 13 em diante, para fins de reprodução dos resultados utilizados na monografia.**
- Ele removeu o suporte à arquitetura Pascal (`sm_61`), e o `nvcc` não compila para a GTX 1050 Ti.

- **No Windows, o `nvcc` só compila com o MSVC** (o MinGW não compila instruções CUDA).
Um MSVC recente demais (toolset 14.5x, Visual Studio 2026) pode derrubar o `nvcc` (`cudafe++ died with status 0xC0000409`). 
Instale o componente **MSVC v143 – VS 2022 C++ x64/x86 build tools (v14.36-17.6)** no Visual Studio
Installer, em *Componentes individuais*, junto com a carga *Desenvolvimento para desktop com C++*.
  
 O `compilar_windows.bat` usa automaticamente o toolset `14.4*` ou `14.3*` que encontrar.
- No Windows, o `mingw32-make` só executa o `Makefile`; quem compila é o `nvcc` com o MSVC.


## Como compilar

Instale o **NVIDIA TOOLKIT** e o **MSVC** (para implementar a biblioteca, a fim de uso em software próprio, as versões irão variar, de acordo com o Hardware utilizado,
 vale verificar o driver da sua placa de vídeo e os pacotes compatíveis. Se a intenção é reproduzir os testes, baixe as versões citadas no tópico anterior).

**Windows** (PowerShell, na pasta do projeto):

```bash
  .\compilar_windows.bat
```

Que gera `libTCCuBLAS.dll` (ou `.so`) e o executável `tccublas.exe`. 
  Para limpar: `make clean` ou `.\compilar_windows.bat clean`.


## Usar o executável (por CLI, apenas para testar a execução da biblioteca desenvolvida antes de implementar o binding em python. Caso queira obter os benchmarks, passe para a próxima sessão)

1. Gere duas matrizes (os quatro inteiros são linhas e colunas de A e de B):
```bash
    python auxiliares/gerar_matrizes_txt.py 1000 500 500 2000 --saida-a matriz_a.txt --saida-b matriz_b.txt`
```
2. Execute a operação:
```bash
   ./tccublas multiplicacao matriz_a.txt matriz_b.txt       
   ./tccublas soma a.txt b.txt --sem-matriz                 # omite a impressão da matriz
```

Operações: `soma`, `subtracao` e `multiplicacao`. Soma e subtração exigem A e B
com as **mesmas dimensões**; a multiplicação exige **colunas de A = linhas de B**.
Sem `--sem-matriz`, a matriz inteira é impressa (evite em matrizes grandes).


Exemplo de saída:
```
Dimensoes da matriz resultante: 3 x 2
Matriz resultante:
1.325453 0.957836
1.564340 1.329594
1.305282 0.734231
Tempo decorrido (GPU):
  transferencia host->device : 0.0195 ms
  calculo                    : 0.0072 ms
  transferencia device->host : 0.0303 ms
  total                      : 0.0569 ms
```

Código de saída do programa: `0` em sucesso; `1` argumento inválido; `2` falha ao
ler o arquivo; `3` dimensões incompatíveis; `4`, `5` e `6` erro de memória do host,
CUDA e cuBLAS.




## Formato dos arquivos TXT que são lidos pela biblioteca

```
<linhas> <colunas>
a00 a01 ... a0(c-1)
a10 a11 ... a1(c-1)
...
```
Valores float32 em ordem row-major, separados por espaço. O gerador grava 9
dígitos significativos, o suficiente para recuperar o float32 exatamente. Leitura
em C:
```c
FILE *f = fopen("matriz_a.txt", "r");
int linhas, colunas;
fscanf(f, "%d %d", &linhas, &colunas);
float *m = (float *) malloc(sizeof(float) * linhas * colunas);
for (long i = 0; i < (long) linhas * colunas; i++)
    fscanf(f, "%f", &m[i]);
fclose(f);
```














## Binding Python

`tccublas.py` chama a biblioteca compilada (`libTCCuBLAS.dll` / `.so`, na mesma
pasta) via `ctypes`. Ele recebe matrizes NumPy (convertidas para float32
C-contíguo), executa a operação na GPU e devolve o resultado como array NumPy
float32 junto aos tempos medidos dentro da biblioteca.



```python
import numpy as np
from TCCuBLAS import tccublas      # ou: import tccublas, dentro desta pasta

a = np.random.rand(100, 50).astype(np.float32)
b = np.random.rand(50, 20).astype(np.float32)

c, tempos = tccublas.multiplicar(a, b)     # também: somar(a, b), subtrair(a, b)
print(c.shape, tempos["calculo_ms"])       # (100, 20) e o tempo de cálculo em ms

r, tempos = tccublas.multiplicar_cadeia([a, b])   # A1 @ A2 @ ... @ An (ordem ótima)
print(tempos["custo_mults"])                      # custo da ordem usada
m = tccublas.ler_matriz("matriz_a.txt")           # lê um TXT pela própria biblioteca

dims = [50, 5, 100, 10]                           # A1 50x5, A2 5x100, A3 100x10
custo, splits = tccublas.calcular_ordem(dims)     # 7500 e a tabela de divisões
print(tccublas.parentizacao(dims))                # (A1*(A2*A3))
```

| Função | O que faz |
|---|---|
| `somar(a, b)`, `subtrair(a, b)`, `multiplicar(a, b)` | Operação entre duas matrizes; devolve `(resultado, tempos)` |
| `multiplicar_cadeia(matrizes, ordem="otima")` | Produto da cadeia; `ordem` = `"otima"` ou `"esquerda_direita"`; `tempos` inclui `custo_mults` |
| `calcular_ordem(dims, ordem="otima")` | `(custo, splits)`; `dims` = vetor de `n+1` dimensões ou a lista de matrizes (não usa a GPU) |
| `parentizacao(dims, ordem="otima")` | Texto da parentização, como `"((A1*A2)*A3)"` |
| `ler_matriz(caminho)` | Lê um TXT pela própria biblioteca |
| `pico_memoria_device()` | Bytes alocados na GPU pela última operação |
| `finalizar()` | Libera o handle do cuBLAS (opcional) |

- `tempos` é um dicionário com `h2d_ms`, `calculo_ms`, `d2h_ms` e `total_ms`.
- Erros da biblioteca (dimensões incompatíveis, arquivo inválido etc.) viram
  `tccublas.TCCudaErro`, com o código em `.codigo`; argumentos inválidos no Python
  (forma errada, `ordem` desconhecida) levantam `ValueError`.
- A cadeia fica **residente na GPU**: as matrizes sobem uma vez, os produtos
  parciais ficam na placa e só o resultado volta.
- No Windows, o binding registra sozinho a pasta `bin` do CUDA (`CUDA_PATH`) para
  achar a `cublas64_*.dll`.

**Testes do binding** (com a biblioteca já compilada): comparam a TCCuBLAS com o
NumPy em soma, subtração, multiplicação, cadeias, conversão de tipo, erros e leitura
de arquivo, e verificam a programação dinâmica contra a enumeração de **todas** as
parentizações (força bruta, até 7 matrizes), contra a DP em Python
(`auxiliares/generator.py`) e contra o exemplo clássico de livro. Há também testes de
**concorrência** (várias threads chamando a biblioteca ao mesmo tempo, inclusive com
`finalizar()` em paralelo e um teste de estresse com formas de produto sempre novas):
```powershell
python auxiliares/teste_binding.py
```


## Como rodar o benchmark e dependências Python

O benchmark (`auxiliares/run_benchmarks.py`) compara, sobre as mesmas cadeias de
matrizes, NumPy, CuPy e a TCCuBLAS (com a ordem ótima e, para isolar o efeito da
parentização, também da esquerda para a direita) e grava um CSV por semente de dimensões
(`resultados/benchmarks_semente_01.csv` … `_30.csv`; valores das matrizes sempre com a semente 42) e
`resultados/ambiente.txt` (GPU, driver e versões usadas). Use um ambiente virtual
com as versões fixadas (Python 3.12 no Windows; o CuPy não tem pacote para o 3.15):

**Execute o powershell/CMD na pasta raiz**
```bash
  py -3.12 -m venv .venv   #Cria o .venv
  .\.venv\Scripts\python.exe -m pip install -r requirements.txt #Instala as dependências
  .\.venv\Scripts\python.exe auxiliares\run_benchmarks.py #Executa os benchmarks entre as bibliotecas
```
**Os dois primeiros comandos são separados. O script pode ser executado de qualquer pasta, e a TCCuBLAS precisa estar compilada.**

## Executar com Docker

Não precisa de Python nem de CUDA instalados no computador, só do driver NVIDIA e
do Docker (Docker Desktop com WSL2 no Windows; no Linux, Docker Engine com o NVIDIA
Container Toolkit). Dentro desta pasta:

```bash
docker compose up --build
```

A imagem (CUDA 12.3.1, Ubuntu 22.04, Python 3.10) compila a biblioteca e roda o
benchmark. Os resultados aparecem em `resultados/` nesta pasta. Para outra GPU,
altere `CUDA_ARCH` em `docker-compose.yml` (o padrão é `sm_61`, a GTX 1050 Ti).




## Usar a TCCuBLAS em outro projeto

A biblioteca é compilada uma vez (seção "Compilar") e usada a partir de qualquer
projeto em C, C++ ou Python. Todos os exemplos abaixo estão em `exemplos/` e foram
testados em um projeto isolado, só com os arquivos listados.

**Em qualquer linguagem, o computador que roda o programa precisa de:** GPU NVIDIA
com driver, e as bibliotecas cuBLAS do CUDA 12 acessíveis (`cublas64_12.dll` e
`cublasLt64_12.dll` no Windows, pelo `PATH`; `libcublas.so.12` no Linux, pelo
`LD_LIBRARY_PATH` ou pelo instalador do CUDA). Não precisa do `nvcc`, a menos que
você compile o `TCCuBLAS.cu` junto com o seu código.

### A partir de C ou C++

Copie para o seu projeto: `TCCuBLAS.h`, a biblioteca compilada (no Windows,
`libTCCuBLAS.dll` **e** `libTCCuBLAS.lib`; no Linux, `libTCCuBLAS.so`).

```c
#include <stdio.h>
#include "TCCuBLAS.h"

int main(void) {
    /* Suas matrizes: float32, row-major. */
    float a_dados[2 * 3] = {1, 2, 3, 4, 5, 6};       /* 2x3 */
    float b_dados[3 * 2] = {1, 0, 0, 1, 1, 1};       /* 3x2 */
    TCCudaMatriz a = {2, 3, a_dados};
    TCCudaMatriz b = {3, 2, b_dados};

    TCCudaMatriz* c = NULL;
    TCCudaTempos t;
    int rc = TCCuda_multiplicar(&a, &b, &c, &t);
    if (rc != TCCUDA_DUZENTOS_OK) {
        fprintf(stderr, "%s\n", TCCuda_mensagem_erro(rc));
        return 1;
    }
    printf("%d x %d, c[0] = %f\n", c->linhas, c->colunas, c->dados[0]);
    TCCuda_liberar_matriz(c);       /* resultado: libere com a funcao da biblioteca */
    return 0;
}
```
Para uma **cadeia**, use `TCCuda_multiplicar_cadeia` (veja `exemplos/exemplo_c.c`, que
também mostra `TCCuda_calcular_ordem` e `TCCuda_parentizacao_texto`).

**Compilar e ligar** (a biblioteca já compilada, na pasta do seu projeto):
```powershell
# Windows (prompt do MSVC, x64):
cl /nologo /I. seu_programa.c libTCCuBLAS.lib
# o .exe precisa de libTCCuBLAS.dll ao lado e das DLLs do cuBLAS no PATH
```
```bash
# Linux:
gcc seu_programa.c -I. -L. -lTCCuBLAS -o seu_programa
LD_LIBRARY_PATH=.:$LD_LIBRARY_PATH ./seu_programa
```
Para embutir o código em vez de usar a biblioteca, compile `TCCuBLAS.cu` junto com o
seu programa usando `nvcc` e a macro `-DTCCUDA_BUILD` (no Windows, ela faz os símbolos
serem definidos localmente em vez de importados da DLL), ligando `-lcublas`.




**API (resumo):**

| Função | O que faz |
|---|---|
| `TCCuda_somar`, `TCCuda_subtrair`, `TCCuda_multiplicar` | `(a, b, &resultado, &tempos)`: operação entre duas matrizes |
| `TCCuda_multiplicar_cadeia(matrizes, n, ordem, &resultado, &tempos, &custo)` | Cadeia na GPU; `ordem` = `TCCUDA_ORDEM_OTIMA` ou `TCCUDA_ORDEM_ESQUERDA_DIREITA`; `tempos` e `custo` podem ser `NULL` |
| `TCCuda_calcular_ordem(dims, n, ordem, splits)` | Custo da ordem (`-1` se inválido) e a tabela `splits` (pode ser `NULL`); não usa a GPU |
| `TCCuda_parentizacao_texto(splits, n, saida, tamanho)` | Escreve `"((A1*A2)*A3)"` (reserve `16*n + 16` caracteres) |
| `TCCuda_ler_matriz(caminho, &erro)` | Lê um TXT; devolve `NULL` em erro |
| `TCCuda_executar`, `TCCuda_executar_cadeia` | Fluxo completo a partir de arquivos, imprimindo o resultado |
| `TCCuda_imprimir_resultado(r, t, imprimir_matriz, saida)` | Imprime dimensões, matriz e tempos |
| `TCCuda_liberar_matriz(m)` | Libera uma matriz **devolvida pela biblioteca** |
| `TCCuda_pico_memoria_device()` | Pico de memória da GPU na última operação (bytes) |
| `TCCuda_finalizar()` | Libera o handle do cuBLAS (opcional) |
| `TCCuda_mensagem_erro(codigo)` | Texto de um código de retorno |

**Regras importantes:**
- **Dados:** `float` (32 bits), em ordem *row-major*; `TCCudaMatriz` é `{linhas, colunas, dados}`.
- **Memória:** as matrizes que você cria são suas, e a biblioteca só as lê. O
  resultado (`TCCudaMatriz*`) é alocado pela biblioteca e deve ser liberado com
  `TCCuda_liberar_matriz`, e não com `free`: no Windows a DLL e o seu programa podem usar
  runtimes de C diferentes.
- **Erros:** toda função devolve `TCCUDA_DUZENTOS_OK` (0) ou um código (`TCCUDA_ERRO_*`).
  Entradas inválidas nunca derrubam o programa.
- **Threads:** a biblioteca é **thread-safe**: todas as funções podem ser chamadas de
  várias threads ao mesmo tempo, sem lock do seu lado. Por dentro, as operações na GPU
  são **serializadas por um mutex** (uma por vez), então chamar de várias threads não
  acelera nada, mas mantém os resultados e os tempos medidos corretos. Cálculo da
  ordem, texto da parentização e leitura de arquivos rodam em paralelo.
  `TCCuda_pico_memoria_device()` devolve o pico da última operação **da thread que
  chama**. As matrizes de entrada não podem ser alteradas por outra thread enquanto a
  chamada que as usa estiver em andamento, e cada matriz devolvida pertence à thread que
  a recebeu.
- **Memória da GPU:** as matrizes, os produtos parciais e o resultado precisam caber
  juntos na VRAM; senão, `TCCUDA_ERRO_CUDA`.
- **Tempos:** a primeira chamada de cada forma de produto inclui um aquecimento
  (carga de kernels do cuBLAS) que *não* entra nos tempos reportados.


### A partir de Python

Copie para uma pasta do seu projeto: `tccublas.py` e a biblioteca compilada
(`libTCCuBLAS.dll` ou `libTCCuBLAS.so`), e instale o NumPy. O binding procura a
biblioteca na própria pasta.

```
seu_projeto/
├── seu_script.py
└── libs/
    ├── tccublas.py
    └── libTCCuBLAS.dll      (Linux: libTCCuBLAS.so)
```
```python
import sys
sys.path.insert(0, "libs")      # pasta com tccublas.py e a biblioteca
import numpy as np
import tccublas

a = np.random.rand(1000, 50).astype(np.float32)
b = np.random.rand(50, 2000).astype(np.float32)
c = np.random.rand(2000, 10).astype(np.float32)

r, tempos = tccublas.multiplicar_cadeia([a, b, c])     # ordem ótima na GPU
print(r.shape, tempos["custo_mults"], tccublas.parentizacao([a, b, c]))
```
- As matrizes são convertidas para float32 contíguo, e o seu array original **não é alterado**.
- No Windows, defina `CUDA_PATH` (o instalador do CUDA já faz isso): o binding registra
  `%CUDA_PATH%\bin` para achar o cuBLAS.
- Veja `exemplos/exemplo.py` para um exemplo completo e `auxiliares/teste_binding.py` para todos os usos.
- Pode ser usada de várias threads (`threading`, `concurrent.futures`): o `ctypes` libera
  o GIL durante a chamada em C, e a biblioteca serializa internamente o uso da GPU. Cada
  thread precisa dos seus próprios arrays, ou arrays que ninguém modifique durante a
  chamada. `pico_memoria_device()` é da thread que chama.


## Problemas comuns

| Erros observados | Soluções |

| **nvcc: command not found / não é reconhecido** | CUDA fora do `PATH` (reabra o terminal) ou toolkit não instalado |
| **nvcc fatal: Unsupported gpu architecture 'compute_61** | CUDA 13 instalado; use CUDA 12.x |

| **nvcc error : 'cudafe++' died with status 0xC0000409** (Windows) | MSVC novo demais (toolset 14.5x); instale o v143 14.36-17.6 |
| **Cannot find compiler 'cl.exe'** (Windows) | Compile pelo `compilar_windows.bat`, não direto pelo `mingw32-make` |
| **Erro de DLL ao abrir `tccublas.exe`** | A pasta `bin` do CUDA não está no `PATH` (`cublas64_12.dll`) |
| **Erro na operacao ... dimensoes incompativeis** | Soma/subtração devem ter dimensões iguais; multiplicação: o número de colunas de A devem ser igual ao de linhas de B |
