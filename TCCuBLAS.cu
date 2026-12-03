
// TCCuBLAS.cu

// Implementacao da biblioteca TCCuBLAS (ver TCCuBLAS.h).

// O cuBLAS carrega kernels sob demanda no primeiro uso; por isso, ao criar o
// handle, a biblioteca faz um "aquecimento" (uma vez, fora dos tempos medidos).

// Compilar: ver Makefile (libTCCuBLAS.so e executavel tccublas).


#include "TCCuBLAS.h"

#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <errno.h>
#include <limits.h>
#include <stdlib.h>
#include <string.h>

#include <cmath>
#include <mutex>
#include <vector>

// Resumo dos fontes com que a biblioteca foi compilada, gerado pelo Makefile
// (auxiliares/versao_fontes.py). Sem ele, a versao fica "desconhecida".
#ifdef __has_include
  #if __has_include("versao_fontes.h")
    #include "versao_fontes.h"
  #endif
#endif
#ifndef TCCUDA_VERSAO_FONTES
  #define TCCUDA_VERSAO_FONTES "desconhecida"
#endif

const char* TCCuda_versao_fontes(void) {
    return TCCUDA_VERSAO_FONTES;
}

const char* TCCuda_mensagem_erro(int codigo) {
    switch (codigo) {
        case TCCUDA_DUZENTOS_OK:    return "sem erro";
        case TCCUDA_ERRO_ARGUMENTO: return "argumento invalido";
        case TCCUDA_ERRO_ARQUIVO:   return "falha ao ler o arquivo (inexistente ou formato invalido)";
        case TCCUDA_ERRO_DIMENSOES: return "dimensoes incompativeis com a operacao";
        case TCCUDA_ERRO_MEMORIA:   return "memoria insuficiente no host";
        case TCCUDA_ERRO_CUDA:      return "erro CUDA (memoria da GPU ou transferencia)";
        case TCCUDA_ERRO_CUBLAS:    return "erro cuBLAS";
        default:             return "erro desconhecido";
    }
}



// ---------------------------------------------------------------------------
// Matrizes no host(CPU)
// ---------------------------------------------------------------------------
static TCCudaMatriz* alocar_matriz(int linhas, int colunas) {
    TCCudaMatriz* m = (TCCudaMatriz*) malloc(sizeof(TCCudaMatriz));
    if (m == NULL) return NULL;
    m->linhas = linhas;
    m->colunas = colunas;
    m->dados = (float*) malloc(sizeof(float) * (size_t) linhas * colunas);
    if (m->dados == NULL) {
        free(m);
        return NULL;
    }
    return m;
}

void TCCuda_liberar_matriz(TCCudaMatriz* m) {
    if (m == NULL) return;
    free(m->dados);
    free(m);
}

// Le uma dimensao do cabecalho: inteiro decimal de 1 a INT_MAX. (Ler com "%d" seria
// comportamento indefinido quando o numero nao coubesse em int.)
static int ler_dimensao(FILE* f, int* valor) {
    char texto[32];
    if (fscanf(f, "%31s", texto) != 1) return 0;
    char* fim = NULL;
    errno = 0;
    long long v = strtoll(texto, &fim, 10);
    if (errno != 0 || fim == texto || *fim != '\0' || v < 1 || v > INT_MAX) return 0;
    *valor = (int) v;
    return 1;
}

TCCudaMatriz* TCCuda_ler_matriz(const char* caminho, int* erro) {
    if (erro != NULL) *erro = TCCUDA_DUZENTOS_OK;
    if (caminho == NULL) {
        if (erro != NULL) *erro = TCCUDA_ERRO_ARGUMENTO;
        return NULL;
    }
    FILE* f = fopen(caminho, "r");
    if (f == NULL) {
        if (erro != NULL) *erro = TCCUDA_ERRO_ARQUIVO;
        return NULL;
    }

    int linhas = 0, colunas = 0;
    if (!ler_dimensao(f, &linhas) || !ler_dimensao(f, &colunas)) {
        fclose(f);
        if (erro != NULL) *erro = TCCUDA_ERRO_ARQUIVO;
        return NULL;
    }

    TCCudaMatriz* m = alocar_matriz(linhas, colunas);
    if (m == NULL) {
        fclose(f);
        if (erro != NULL) *erro = TCCUDA_ERRO_MEMORIA;
        return NULL;
    }

    size_t total = (size_t) linhas * colunas;
    for (size_t i = 0; i < total; i++) {
        // Valor fora do float32 (ex.: 1e50 vira infinito), "inf" e "nan" sao recusados.
        if (fscanf(f, "%f", &m->dados[i]) != 1 || !std::isfinite(m->dados[i])) {
            fclose(f);
            TCCuda_liberar_matriz(m);
            if (erro != NULL) *erro = TCCUDA_ERRO_ARQUIVO;
            return NULL;
        }
    }
    // Depois dos valores so pode haver espacos: sobra indica cabecalho errado.
    char sobra;
    if (fscanf(f, " %c", &sobra) == 1) {
        fclose(f);
        TCCuda_liberar_matriz(m);
        if (erro != NULL) *erro = TCCUDA_ERRO_ARQUIVO;
        return NULL;
    }
    fclose(f);
    return m;
}

// ---------------------------------------------------------------------------
// Estado interno compartilhado entre as chamadas
//
// Thread-safety: a biblioteca pode ser chamada de varias threads ao mesmo tempo.
//   - g_mutex serializa toda a parte que usa a GPU e o estado compartilhado
//     (handle do cuBLAS, area de memoria da GPU e buffer fixado de envio). Com isso,
//     duas chamadas nunca se sobrepoem na GPU e os tempos medidos ficam corretos.
//   - O pico de memoria e por thread (thread_local): cada thread le o pico da
//     ultima operacao que ELA mesma executou.
//   - Calculo da ordem (DP), texto da parentizacao, leitura de arquivos e
//     impressao nao usam estado compartilhado e rodam em paralelo.
// ---------------------------------------------------------------------------
static std::mutex g_mutex;
static cublasHandle_t g_handle = NULL;
static thread_local long long g_pico_bytes_device = 0;

// Area de trabalho na GPU, reaproveitada entre chamadas: cudaMalloc/cudaFree sao
// caros e sincronizam o dispositivo. Cada operacao divide a area entre os seus
// buffers (as operacoes sao serializadas pelo mutex, entao uma basta). Ela cresce
// quando uma operacao precisa de mais do que o reservado, nunca encolhe sozinha e
// e liberada por TCCuda_finalizar.
static char* g_area = NULL;
static size_t g_area_bytes = 0;
static const size_t ALINHAMENTO = 512;

static size_t alinhar(size_t bytes) {
    return (bytes + ALINHAMENTO - 1) / ALINHAMENTO * ALINHAMENTO;
}

// Garante que a area tenha ao menos `bytes`. Chamar com g_mutex travado.
static int reservar_area(size_t bytes) {
    if (bytes <= g_area_bytes) return TCCUDA_DUZENTOS_OK;
    // Libera antes de alocar a maior, para nao precisar das duas ao mesmo tempo.
    if (g_area != NULL) cudaFree(g_area);
    g_area = NULL;
    g_area_bytes = 0;
    if (cudaMalloc((void**) &g_area, bytes) != cudaSuccess) {
        g_area = NULL;
        return TCCUDA_ERRO_CUDA;
    }
    g_area_bytes = bytes;
    return TCCUDA_DUZENTOS_OK;
}

// Envio host -> device. Matrizes pequenas sao copiadas para um buffer de memoria
// fixada (page-locked), mantido entre chamadas, e enviadas por DMA de forma
// assincrona: a CPU prepara a proxima enquanto a anterior e transferida. Medido na
// GTX 1050 Ti (Windows e WSL2), isso ajuda ate 1 MiB por matriz; acima disso a copia
// direta (cudaMemcpy de memoria paginavel) e igual ou mais rapida.
static const size_t LIMITE_ENVIO_FIXADO = (size_t) 1 << 20;     // por matriz
static const size_t MAXIMO_BUFFER_FIXADO = (size_t) 64 << 20;   // buffer inteiro
static char* g_envio = NULL;
static size_t g_envio_bytes = 0;

// Quanto uma matriz ocupa no buffer fixado (0 se for enviada diretamente).
static size_t bytes_no_buffer(size_t bytes) {
    return bytes <= LIMITE_ENVIO_FIXADO ? bytes : 0;
}

// Garante o buffer fixado (ate o maximo). Se nao for possivel, as matrizes seguem
// pela copia direta. Chamar com g_mutex travado e sem copias pendentes.
static void reservar_envio(size_t bytes) {
    if (bytes > MAXIMO_BUFFER_FIXADO) bytes = MAXIMO_BUFFER_FIXADO;
    if (bytes <= g_envio_bytes) return;
    if (g_envio != NULL) cudaFreeHost(g_envio);
    g_envio = NULL;
    g_envio_bytes = 0;
    if (cudaHostAlloc((void**) &g_envio, bytes, cudaHostAllocDefault) != cudaSuccess) {
        g_envio = NULL;
        return;
    }
    g_envio_bytes = bytes;
}

// Envia uma matriz. `usado` conta os bytes do buffer ja ocupados nesta operacao.
static cudaError_t enviar(float* destino, const float* origem, size_t bytes, size_t* usado) {
    if (bytes_no_buffer(bytes) != 0 && *usado + bytes <= g_envio_bytes) {
        char* trecho = g_envio + *usado;
        memcpy(trecho, origem, bytes);
        *usado += bytes;
        cudaError_t e = cudaMemcpyAsync(destino, trecho, bytes, cudaMemcpyHostToDevice, 0);
        cudaStreamQuery(0);   // despacha ja (no Windows os comandos se acumulam em lote)
        return e;
    }
    return cudaMemcpy(destino, origem, bytes, cudaMemcpyHostToDevice);
}

// Executa uma vez cada familia de kernels usada (tamanhos pequeno e medio, produtos
// com uma dimensao igual a 1 e soma), para que a carga sob demanda nao caia na
// primeira operacao do usuario. Se faltar memoria, o aquecimento e dispensado.
static int aquecer_handle(cublasHandle_t h) {
    const int L = 1024;
    const size_t quadrado = (size_t) L * L;
    float* d = NULL;
    if (cudaMalloc((void**) &d, 3 * sizeof(float) * quadrado) != cudaSuccess)
        return TCCUDA_DUZENTOS_OK;
    int rc = TCCUDA_DUZENTOS_OK;
    if (cudaMemset(d, 0, 3 * sizeof(float) * quadrado) != cudaSuccess) rc = TCCUDA_ERRO_CUDA;

    float *a = d, *b = d + quadrado, *c = d + 2 * quadrado;
    const float um = 1.0f, zero = 0.0f;
    const int formas[][3] = { {32, 32, 32}, {256, 256, 256}, {1, L, L}, {L, 1, L}, {L, L, 1} };
    for (int i = 0; i < 5 && rc == TCCUDA_DUZENTOS_OK; i++) {
        int m = formas[i][0], k = formas[i][1], n = formas[i][2];
        if (cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, n, m, k, &um, b, n, a, k,
                        &zero, c, n) != CUBLAS_STATUS_SUCCESS) rc = TCCUDA_ERRO_CUBLAS;
    }
    if (rc == TCCUDA_DUZENTOS_OK &&
        cublasSgeam(h, CUBLAS_OP_N, CUBLAS_OP_N, 256, 256, &um, a, 256, &um, b, 256,
                    c, 256) != CUBLAS_STATUS_SUCCESS) rc = TCCUDA_ERRO_CUBLAS;
    if (rc == TCCUDA_DUZENTOS_OK && cudaDeviceSynchronize() != cudaSuccess) rc = TCCUDA_ERRO_CUDA;
    cudaFree(d);
    return rc;
}

// O handle e criado e aquecido uma unica vez e reutilizado (cublasCreate e caro).
static int obter_handle(cublasHandle_t* h) {
    if (g_handle == NULL) {
        cublasHandle_t novo = NULL;
        if (cublasCreate(&novo) != CUBLAS_STATUS_SUCCESS) return TCCUDA_ERRO_CUBLAS;
        cublasSetMathMode(novo, CUBLAS_DEFAULT_MATH);  // float32 puro
        int rc = aquecer_handle(novo);
        if (rc != TCCUDA_DUZENTOS_OK) {
            cublasDestroy(novo);
            return rc;
        }
        g_handle = novo;
    }
    *h = g_handle;
    return TCCUDA_DUZENTOS_OK;
}

long long TCCuda_pico_memoria_device(void) {
    return g_pico_bytes_device;
}

long long TCCuda_memoria_reservada_device(void) {
    std::lock_guard<std::mutex> trava(g_mutex);
    return (long long) g_area_bytes;
}

void TCCuda_finalizar(void) {
    std::lock_guard<std::mutex> trava(g_mutex);   // espera as operacoes em andamento
    if (g_area != NULL) {
        cudaFree(g_area);
        g_area = NULL;
        g_area_bytes = 0;
    }
    if (g_handle != NULL) {
        cublasDestroy(g_handle);
        g_handle = NULL;
    }
    if (g_envio != NULL) {
        cudaFreeHost(g_envio);
        g_envio = NULL;
        g_envio_bytes = 0;
    }
}

// ---------------------------------------------------------------------------
// Execucao na GPU
// ---------------------------------------------------------------------------
// Operacao interna compartilhada pelas tres funcoes publicas.
static int executar_gpu(TCCudaOperacao op, const TCCudaMatriz* a, const TCCudaMatriz* b,
                        TCCudaMatriz** resultado, TCCudaTempos* tempos) {
    // Antes de qualquer validacao: em erro, o chamador recebe NULL e o pico e 0.
    g_pico_bytes_device = 0;
    if (resultado != NULL) *resultado = NULL;
    if (a == NULL || b == NULL || resultado == NULL ||
        a->dados == NULL || b->dados == NULL) return TCCUDA_ERRO_ARGUMENTO;
    if (op != TCCUDA_SOMAR && op != TCCUDA_SUBTRAIR && op != TCCUDA_MULTIPLICAR)
        return TCCUDA_ERRO_ARGUMENTO;
    if (a->linhas < 1 || a->colunas < 1 || b->linhas < 1 || b->colunas < 1)
        return TCCUDA_ERRO_ARGUMENTO;

    int m, n;  // dimensoes do resultado (m linhas x n colunas)
    if (op == TCCUDA_MULTIPLICAR) {
        if (a->colunas != b->linhas) return TCCUDA_ERRO_DIMENSOES;
        m = a->linhas;
        n = b->colunas;
    } else {
        if (a->linhas != b->linhas || a->colunas != b->colunas) return TCCUDA_ERRO_DIMENSOES;
        m = a->linhas;
        n = a->colunas;
    }

    size_t bytes_a = sizeof(float) * (size_t) a->linhas * a->colunas;
    size_t bytes_b = sizeof(float) * (size_t) b->linhas * b->colunas;
    size_t bytes_c = sizeof(float) * (size_t) m * n;

    TCCudaMatriz* c = alocar_matriz(m, n);
    if (c == NULL) return TCCUDA_ERRO_MEMORIA;

    // A partir daqui usa a GPU e o estado compartilhado: uma thread por vez.
    std::lock_guard<std::mutex> trava(g_mutex);

    float *d_a = NULL, *d_b = NULL, *d_c = NULL;
    cublasHandle_t handle = NULL;
    cudaEvent_t ev[6];
    for (int i = 0; i < 6; i++) ev[i] = NULL;
    float ms_h2d = 0.f, ms_calc = 0.f, ms_d2h = 0.f;
    int rc = TCCUDA_DUZENTOS_OK;

    // Cria o contexto CUDA, obtem o handle (reaproveitado) e divide a area da GPU.
    g_pico_bytes_device = (long long) (bytes_a + bytes_b + bytes_c);
    if (cudaFree(0) != cudaSuccess) rc = TCCUDA_ERRO_CUDA;
    if (rc == TCCUDA_DUZENTOS_OK) rc = obter_handle(&handle);
    if (rc == TCCUDA_DUZENTOS_OK)
        rc = reservar_area(alinhar(bytes_a) + alinhar(bytes_b) + alinhar(bytes_c));
    if (rc == TCCUDA_DUZENTOS_OK) {
        d_a = (float*) g_area;
        d_b = (float*) (g_area + alinhar(bytes_a));
        d_c = (float*) (g_area + alinhar(bytes_a) + alinhar(bytes_b));
        reservar_envio(bytes_no_buffer(bytes_a) + bytes_no_buffer(bytes_b));
    }
    for (int i = 0; i < 6 && rc == TCCUDA_DUZENTOS_OK; i++)
        if (cudaEventCreate(&ev[i]) != cudaSuccess) rc = TCCUDA_ERRO_CUDA;

    const float um = 1.0f, zero = 0.0f, menos_um = -1.0f;

    // (1/3) host -> device
    if (rc == TCCUDA_DUZENTOS_OK) {
        size_t usado = 0;
        cudaEventRecord(ev[0], 0);
        cudaStreamQuery(0);   // marca o inicio antes da copia para o buffer fixado
        if (enviar(d_a, a->dados, bytes_a, &usado) != cudaSuccess ||
            enviar(d_b, b->dados, bytes_b, &usado) != cudaSuccess)
            rc = TCCUDA_ERRO_CUDA;
        cudaEventRecord(ev[1], 0);
    }

    // (2/3) calculo
    if (rc == TCCUDA_DUZENTOS_OK) {
        cublasStatus_t s;
        cudaEventRecord(ev[2], 0);
        if (op == TCCUDA_MULTIPLICAR) {
            // C(m x n) = A(m x k) * B(k x n)  <=>  C^T = B^T * A^T
            s = cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, m, a->colunas,
                            &um, d_b, n, d_a, a->colunas, &zero, d_c, n);
        } else {
            const float* beta = (op == TCCUDA_SOMAR) ? &um : &menos_um;
            s = cublasSgeam(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, m,
                            &um, d_a, n, beta, d_b, n, d_c, n);
        }
        cudaEventRecord(ev[3], 0);
        if (s != CUBLAS_STATUS_SUCCESS) rc = TCCUDA_ERRO_CUBLAS;
    }

    // (3/3) device -> host
    if (rc == TCCUDA_DUZENTOS_OK) {
        cudaEventRecord(ev[4], 0);
        if (cudaMemcpy(c->dados, d_c, bytes_c, cudaMemcpyDeviceToHost) != cudaSuccess)
            rc = TCCUDA_ERRO_CUDA;
        cudaEventRecord(ev[5], 0);
    }

    if (rc == TCCUDA_DUZENTOS_OK) {
        if (cudaEventSynchronize(ev[5]) != cudaSuccess) {
            rc = TCCUDA_ERRO_CUDA;
        } else {
            cudaEventElapsedTime(&ms_h2d, ev[0], ev[1]);
            cudaEventElapsedTime(&ms_calc, ev[2], ev[3]);
            cudaEventElapsedTime(&ms_d2h, ev[4], ev[5]);
        }
    }

    // Em caso de erro, espera copias pendentes antes de o buffer ser reutilizado.
    if (rc != TCCUDA_DUZENTOS_OK) cudaDeviceSynchronize();

    // Limpeza (a area da GPU fica reservada para a proxima chamada).
    for (int i = 0; i < 6; i++)
        if (ev[i] != NULL) cudaEventDestroy(ev[i]);

    if (rc != TCCUDA_DUZENTOS_OK) {
        TCCuda_liberar_matriz(c);
        return rc;
    }

    if (tempos != NULL) {
        tempos->h2d_ms = ms_h2d;
        tempos->calculo_ms = ms_calc;
        tempos->d2h_ms = ms_d2h;
        tempos->total_ms = (double) ms_h2d + ms_calc + ms_d2h;
    }
    *resultado = c;
    return TCCUDA_DUZENTOS_OK;
}

int TCCuda_somar(const TCCudaMatriz* a, const TCCudaMatriz* b,
              TCCudaMatriz** resultado, TCCudaTempos* tempos) {
    return executar_gpu(TCCUDA_SOMAR, a, b, resultado, tempos);
}

int TCCuda_subtrair(const TCCudaMatriz* a, const TCCudaMatriz* b,
                 TCCudaMatriz** resultado, TCCudaTempos* tempos) {
    return executar_gpu(TCCUDA_SUBTRAIR, a, b, resultado, tempos);
}

int TCCuda_multiplicar(const TCCudaMatriz* a, const TCCudaMatriz* b,
                    TCCudaMatriz** resultado, TCCudaTempos* tempos) {
    return executar_gpu(TCCUDA_MULTIPLICAR, a, b, resultado, tempos);
}

// ---------------------------------------------------------------------------
// Ordem de multiplicacao de uma cadeia (parentizacao)
//
// Programacao dinamica classica. Com as matrizes indexadas de 0 a n-1 (a matriz
// i tem dims[i] x dims[i+1]):
//   custo[i][j]  = menor numero de multiplicacoes escalares para obter Ai..Aj
//   custo[i][i]  = 0
//   custo[i][j]  = min para k em [i, j-1] de
//                  custo[i][k] + custo[k+1][j] + dims[i]*dims[k+1]*dims[j+1]
//   splits[i][j] = k que atinge o minimo (primeiro k em caso de empate)
// Tempo O(n^3), memoria O(n^2).
//
// Os custos sao inteiros de 64 bits. Somas e produtos que nao cabem neles ficam
// presos em CUSTO_EXCESSIVO, em vez de dar a volta (estouro): uma ordem cara demais
// nunca parece barata, e o resultado e exato sempre que o menor custo couber.
// ---------------------------------------------------------------------------
static const long long CUSTO_EXCESSIVO = LLONG_MAX;

// a + b para custos (nao negativos).
static long long somar_custos(long long a, long long b) {
    return a > CUSTO_EXCESSIVO - b ? CUSTO_EXCESSIVO : a + b;
}

// p * q * r para dimensoes (positivas). p * q sempre cabe: (2^31 - 1)^2 < 2^63.
static long long custo_do_produto(int p, int q, int r) {
    long long pq = (long long) p * q;
    return pq > CUSTO_EXCESSIVO / r ? CUSTO_EXCESSIVO : pq * r;
}

long long TCCuda_calcular_ordem(const int* dims, int n, TCCudaOrdem ordem, int* splits) {
    if (dims == NULL || n < 1) return -1;
    // Zerada ja aqui, para nunca ficar com lixo quando o retorno e -1. (Zeros nao
    // descrevem uma parentizacao para n >= 3: TCCuda_parentizacao_texto os recusa.)
    if (splits != NULL) memset(splits, 0, sizeof(int) * (size_t) n * n);
    if (ordem != TCCUDA_ORDEM_OTIMA && ordem != TCCUDA_ORDEM_ESQUERDA_DIREITA) return -1;
    for (int i = 0; i <= n; i++)
        if (dims[i] < 1) return -1;

    if (ordem == TCCUDA_ORDEM_ESQUERDA_DIREITA) {
        // ((A1*A2)*A3)*...: o passo k multiplica o acumulado (dims[0] x dims[k])
        // pela matriz k (dims[k] x dims[k+1]). Em toda subcadeia i..j a ultima
        // multiplicacao junta (i..j-1) com a matriz j.
        long long custo = 0;
        for (int k = 1; k < n; k++)
            custo = somar_custos(custo, custo_do_produto(dims[0], dims[k], dims[k + 1]));
        if (splits != NULL)
            for (int i = 0; i < n; i++)
                for (int j = i + 1; j < n; j++)
                    splits[(size_t) i * n + j] = j - 1;
        return custo == CUSTO_EXCESSIVO ? -1 : custo;
    }

    std::vector<long long> custo((size_t) n * n, 0);
    for (int comp = 2; comp <= n; comp++) {
        for (int i = 0; i + comp - 1 < n; i++) {
            int j = i + comp - 1;
            long long melhor = -1;
            int melhor_k = i;
            for (int k = i; k < j; k++) {
                long long c = somar_custos(
                    somar_custos(custo[(size_t) i * n + k], custo[(size_t) (k + 1) * n + j]),
                    custo_do_produto(dims[i], dims[k + 1], dims[j + 1]));
                if (melhor < 0 || c < melhor) {
                    melhor = c;
                    melhor_k = k;
                }
            }
            custo[(size_t) i * n + j] = melhor;
            if (splits != NULL) splits[(size_t) i * n + j] = melhor_k;
        }
    }
    long long total = custo[(size_t) 0 * n + (n - 1)];
    return total == CUSTO_EXCESSIVO ? -1 : total;
}

// Acrescenta `texto` a saida garantindo espaco para o terminador. 0 = ok.
static int anexar(char* saida, size_t tamanho, size_t* pos, const char* texto) {
    size_t len = strlen(texto);
    if (*pos + len + 1 > tamanho) return 1;
    memcpy(saida + *pos, texto, len);
    *pos += len;
    return 0;
}

// Usa uma pilha explicita, e nao recursao: na ordem esquerda->direita a arvore tem
// profundidade n, o que poderia estourar a pilha da thread em cadeias longas.
int TCCuda_parentizacao_texto(const int* splits, int n, char* saida, size_t tamanho) {
    if (splits == NULL || saida == NULL || n < 1 || tamanho < 1) return TCCUDA_ERRO_ARGUMENTO;
    saida[0] = '\0';

    // Item a escrever: o produto i..j ou, se simbolo != 0, esse caractere.
    struct Item { int i, j; char simbolo; };
    std::vector<Item> pilha;
    pilha.push_back(Item{0, n - 1, 0});
    size_t pos = 0;
    while (!pilha.empty()) {
        Item item = pilha.back();
        pilha.pop_back();
        int falhou = 0;
        if (item.simbolo != 0) {
            char texto[2] = {item.simbolo, '\0'};
            falhou = anexar(saida, tamanho, &pos, texto);
        } else if (item.i == item.j) {
            char nome[16];
            snprintf(nome, sizeof(nome), "A%d", item.i + 1);
            falhou = anexar(saida, tamanho, &pos, nome);
        } else {
            int k = splits[(size_t) item.i * n + item.j];
            if (k < item.i || k >= item.j) {
                falhou = 1;   // `splits` nao descreve uma parentizacao (lixo ou zerado)
            } else {          // empilhados ao contrario: sai "(", i..k, "*", k+1..j, ")"
                pilha.push_back(Item{0, 0, ')'});
                pilha.push_back(Item{k + 1, item.j, 0});
                pilha.push_back(Item{0, 0, '*'});
                pilha.push_back(Item{item.i, k, 0});
                pilha.push_back(Item{0, 0, '('});
            }
        }
        if (falhou) {
            saida[0] = '\0';
            return TCCUDA_ERRO_ARGUMENTO;
        }
    }
    saida[pos] = '\0';
    return TCCUDA_DUZENTOS_OK;
}

// ---------------------------------------------------------------------------
// Cadeia de matrizes na GPU
//
// A arvore de produtos descrita por `splits` e percorrida em pos-ordem (filhos
// antes do pai), sem recursao: na ordem esquerda->direita a profundidade e n.
//
// Memoria: as n entradas sobem juntas no inicio; depois, cada matriz (entrada ou
// produto parcial) e liberada assim que o produto que a consome e calculado, e o
// espaco e reaproveitado pelos produtos seguintes. O plano (onde cada matriz fica
// na area de trabalho) e calculado no host antes de usar a GPU: todos os comandos
// vao para o mesmo stream e executam em ordem, entao um produto so escreve num
// espaco depois que o produto que lia a matriz anterior dali terminou.
// ---------------------------------------------------------------------------

// Um produto da arvore: C(i..j) = (i..k) * (k+1..j). `a` e `b` sao os indices
// das matrizes operandas no plano (entradas: 0..n-1; produtos: n em diante).
struct ProdutoCadeia {
    int i, k, j;
    int a, b;
};

struct PlanoCadeia {
    std::vector<ProdutoCadeia> produtos;  // em pos-ordem; o ultimo e o resultado
    std::vector<size_t> posicao;          // deslocamento de cada matriz na area (bytes)
    size_t area;                          // tamanho necessario da area (com alinhamento)
    long long pico;                       // maior soma de bytes vivos ao mesmo tempo
};

// Bloco ocupado [inicio, fim) da area, pertencente a matriz `dono`.
struct BlocoArea {
    size_t inicio, fim;
    int dono;
};

// Ocupa `bytes` (alinhados) no primeiro espaco livre que couber (first-fit).
// `vivos` fica ordenado por inicio. Devolve o deslocamento escolhido.
static size_t ocupar(std::vector<BlocoArea>& vivos, size_t bytes, int dono, size_t* area) {
    size_t tamanho = alinhar(bytes);
    size_t pos = 0, indice = 0;
    for (; indice < vivos.size(); indice++) {
        if (vivos[indice].inicio - pos >= tamanho) break;
        pos = vivos[indice].fim;
    }
    vivos.insert(vivos.begin() + (long) indice, BlocoArea{pos, pos + tamanho, dono});
    if (pos + tamanho > *area) *area = pos + tamanho;
    return pos;
}

static void desocupar(std::vector<BlocoArea>& vivos, int dono) {
    for (size_t i = 0; i < vivos.size(); i++)
        if (vivos[i].dono == dono) {
            vivos.erase(vivos.begin() + (long) i);
            return;
        }
}

static void planejar_cadeia(const int* dims, int n, const int* splits, PlanoCadeia& p) {
    // Produtos em pos-ordem, com pilha explicita.
    struct Item { int i, j; bool filhos_prontos; };
    std::vector<Item> pilha;
    pilha.push_back(Item{0, n - 1, false});
    // matriz[i*n+j] = indice no plano da matriz que guarda o produto i..j.
    std::vector<int> matriz((size_t) n * n, -1);
    for (int i = 0; i < n; i++) matriz[(size_t) i * n + i] = i;
    while (!pilha.empty()) {
        Item item = pilha.back();
        pilha.pop_back();
        if (item.i == item.j) continue;
        int k = splits[(size_t) item.i * n + item.j];
        if (item.filhos_prontos) {
            ProdutoCadeia prod;
            prod.i = item.i;
            prod.k = k;
            prod.j = item.j;
            prod.a = matriz[(size_t) item.i * n + k];
            prod.b = matriz[(size_t) (k + 1) * n + item.j];
            matriz[(size_t) item.i * n + item.j] = n + (int) p.produtos.size();
            p.produtos.push_back(prod);
            continue;
        }
        pilha.push_back(Item{item.i, item.j, true});
        pilha.push_back(Item{k + 1, item.j, false});
        pilha.push_back(Item{item.i, k, false});
    }

    // Posicao de cada matriz na area, simulando o tempo de vida de cada uma.
    std::vector<size_t> bytes(n + p.produtos.size());
    for (int i = 0; i < n; i++) bytes[i] = sizeof(float) * (size_t) dims[i] * dims[i + 1];
    for (size_t t = 0; t < p.produtos.size(); t++)
        bytes[n + t] = sizeof(float) * (size_t) dims[p.produtos[t].i] * dims[p.produtos[t].j + 1];

    p.posicao.assign(bytes.size(), 0);
    p.area = 0;
    p.pico = 0;
    std::vector<BlocoArea> vivos;
    long long vivos_bytes = 0;
    for (int i = 0; i < n; i++) {
        p.posicao[i] = ocupar(vivos, bytes[i], i, &p.area);
        vivos_bytes += (long long) bytes[i];
    }
    if (vivos_bytes > p.pico) p.pico = vivos_bytes;
    for (size_t t = 0; t < p.produtos.size(); t++) {
        int dono = n + (int) t;
        p.posicao[dono] = ocupar(vivos, bytes[dono], dono, &p.area);
        vivos_bytes += (long long) bytes[dono];
        if (vivos_bytes > p.pico) p.pico = vivos_bytes;
        // Os operandos nao sao mais necessarios depois deste produto.
        desocupar(vivos, p.produtos[t].a);
        desocupar(vivos, p.produtos[t].b);
        vivos_bytes -= (long long) (bytes[p.produtos[t].a] + bytes[p.produtos[t].b]);
    }
}

int TCCuda_multiplicar_cadeia(const TCCudaMatriz* const* matrizes, int n, TCCudaOrdem ordem,
                              TCCudaMatriz** resultado, TCCudaTempos* tempos, long long* custo) {
    // Antes de qualquer validacao: em erro, o chamador recebe NULL e o pico e 0.
    g_pico_bytes_device = 0;
    if (resultado != NULL) *resultado = NULL;
    if (matrizes == NULL || resultado == NULL || n < 1) return TCCUDA_ERRO_ARGUMENTO;
    if (ordem != TCCUDA_ORDEM_OTIMA && ordem != TCCUDA_ORDEM_ESQUERDA_DIREITA)
        return TCCUDA_ERRO_ARGUMENTO;
    for (int i = 0; i < n; i++)
        if (matrizes[i] == NULL || matrizes[i]->dados == NULL ||
            matrizes[i]->linhas < 1 || matrizes[i]->colunas < 1) return TCCUDA_ERRO_ARGUMENTO;
    for (int i = 0; i + 1 < n; i++)
        if (matrizes[i]->colunas != matrizes[i + 1]->linhas) return TCCUDA_ERRO_DIMENSOES;

    // Ordem de multiplicacao (no host).
    std::vector<int> dims((size_t) n + 1);
    dims[0] = matrizes[0]->linhas;
    for (int i = 0; i < n; i++) dims[i + 1] = matrizes[i]->colunas;
    std::vector<int> splits((size_t) n * n, 0);
    long long custo_calc = TCCuda_calcular_ordem(dims.data(), n, ordem, splits.data());
    if (custo_calc < 0) return TCCUDA_ERRO_ARGUMENTO;
    if (custo != NULL) *custo = custo_calc;

    TCCudaMatriz* r = alocar_matriz(dims[0], dims[n]);
    if (r == NULL) return TCCUDA_ERRO_MEMORIA;

    if (n == 1) {   // cadeia de uma matriz: so copia
        memcpy(r->dados, matrizes[0]->dados, sizeof(float) * (size_t) dims[0] * dims[1]);
        if (tempos != NULL) memset(tempos, 0, sizeof(*tempos));
        *resultado = r;
        return TCCUDA_DUZENTOS_OK;
    }

    // Plano de execucao e de memoria (no host, sem estado compartilhado).
    PlanoCadeia plano;
    planejar_cadeia(dims.data(), n, splits.data(), plano);
    const size_t indice_resultado = (size_t) n + plano.produtos.size() - 1;

    // A partir daqui usa a GPU e o estado compartilhado: uma thread por vez.
    std::lock_guard<std::mutex> trava(g_mutex);

    cublasHandle_t handle = NULL;
    int erro = TCCUDA_DUZENTOS_OK;
    cudaEvent_t ev[6];
    for (int i = 0; i < 6; i++) ev[i] = NULL;
    float ms_h2d = 0.f, ms_calc = 0.f, ms_d2h = 0.f;

    // Contexto CUDA, handle e area da GPU (reaproveitados): fora das janelas medidas.
    g_pico_bytes_device = plano.pico;
    if (cudaFree(0) != cudaSuccess) erro = TCCUDA_ERRO_CUDA;
    if (erro == TCCUDA_DUZENTOS_OK) erro = obter_handle(&handle);
    if (erro == TCCUDA_DUZENTOS_OK) erro = reservar_area(plano.area);
    for (int i = 0; i < 6 && erro == TCCUDA_DUZENTOS_OK; i++)
        if (cudaEventCreate(&ev[i]) != cudaSuccess) erro = TCCUDA_ERRO_CUDA;

    if (erro == TCCUDA_DUZENTOS_OK) {
        size_t no_buffer = 0;
        for (int i = 0; i < n; i++)
            no_buffer += bytes_no_buffer(sizeof(float) * (size_t) dims[i] * dims[i + 1]);
        reservar_envio(no_buffer);
    }

    // (1/3) host -> device: todas as matrizes, uma unica vez.
    if (erro == TCCUDA_DUZENTOS_OK) {
        size_t usado = 0;
        cudaEventRecord(ev[0], 0);
        cudaStreamQuery(0);   // marca o inicio antes da copia para o buffer fixado
        for (int i = 0; i < n && erro == TCCUDA_DUZENTOS_OK; i++) {
            size_t bytes = sizeof(float) * (size_t) dims[i] * dims[i + 1];
            if (enviar((float*) (g_area + plano.posicao[i]), matrizes[i]->dados, bytes,
                       &usado) != cudaSuccess)
                erro = TCCUDA_ERRO_CUDA;
        }
        cudaEventRecord(ev[1], 0);
    }

    // (2/3) calculo: os produtos em pos-ordem, sem sair da GPU.
    if (erro == TCCUDA_DUZENTOS_OK) {
        const float um = 1.0f, zero = 0.0f;
        cudaEventRecord(ev[2], 0);
        for (size_t t = 0; t < plano.produtos.size(); t++) {
            const ProdutoCadeia& p = plano.produtos[t];
            const float* A = (const float*) (g_area + plano.posicao[p.a]);  // dims[i]   x dims[k+1]
            const float* B = (const float*) (g_area + plano.posicao[p.b]);  // dims[k+1] x dims[j+1]
            float* C = (float*) (g_area + plano.posicao[(size_t) n + t]);   // dims[i]   x dims[j+1]
            int m = dims[p.i], kk = dims[p.k + 1], nn = dims[p.j + 1];
            // C(m x nn) = A(m x kk) * B(kk x nn)  <=>  C^T = B^T * A^T (column-major)
            if (cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, nn, m, kk,
                            &um, B, nn, A, kk, &zero, C, nn) != CUBLAS_STATUS_SUCCESS) {
                erro = TCCUDA_ERRO_CUBLAS;
                break;
            }
        }
        cudaEventRecord(ev[3], 0);
    }

    // (3/3) device -> host: so o resultado final.
    if (erro == TCCUDA_DUZENTOS_OK) {
        size_t bytes = sizeof(float) * (size_t) dims[0] * dims[n];
        cudaEventRecord(ev[4], 0);
        if (cudaMemcpy(r->dados, g_area + plano.posicao[indice_resultado], bytes,
                       cudaMemcpyDeviceToHost) != cudaSuccess)
            erro = TCCUDA_ERRO_CUDA;
        cudaEventRecord(ev[5], 0);
    }

    if (erro == TCCUDA_DUZENTOS_OK) {
        if (cudaEventSynchronize(ev[5]) != cudaSuccess) {
            erro = TCCUDA_ERRO_CUDA;
        } else {
            cudaEventElapsedTime(&ms_h2d, ev[0], ev[1]);
            cudaEventElapsedTime(&ms_calc, ev[2], ev[3]);
            cudaEventElapsedTime(&ms_d2h, ev[4], ev[5]);
        }
    }

    // Em caso de erro, espera copias pendentes antes de o buffer ser reutilizado.
    if (erro != TCCUDA_DUZENTOS_OK) cudaDeviceSynchronize();

    // Limpeza (sempre executada; a area da GPU fica reservada).
    for (int i = 0; i < 6; i++)
        if (ev[i] != NULL) cudaEventDestroy(ev[i]);

    if (erro != TCCUDA_DUZENTOS_OK) {
        TCCuda_liberar_matriz(r);
        return erro;
    }

    if (tempos != NULL) {
        tempos->h2d_ms = ms_h2d;
        tempos->calculo_ms = ms_calc;
        tempos->d2h_ms = ms_d2h;
        tempos->total_ms = (double) ms_h2d + ms_calc + ms_d2h;
    }
    *resultado = r;
    return TCCUDA_DUZENTOS_OK;
}

// ---------------------------------------------------------------------------
// Saida
// ---------------------------------------------------------------------------
void TCCuda_imprimir_resultado(const TCCudaMatriz* r, const TCCudaTempos* t,
                            int imprimir_matriz, FILE* saida) {
    if (saida == NULL) saida = stdout;
    if (r == NULL) return;

    fprintf(saida, "Dimensoes da matriz resultante: %d x %d\n", r->linhas, r->colunas);

    if (imprimir_matriz) {
        fprintf(saida, "Matriz resultante:\n");
        for (int i = 0; i < r->linhas; i++) {
            for (int j = 0; j < r->colunas; j++)
                fprintf(saida, "%.6f ", r->dados[(size_t) i * r->colunas + j]);
            fprintf(saida, "\n");
        }
    }

    if (t != NULL) {
        fprintf(saida, "Tempo decorrido (GPU):\n");
        fprintf(saida, "  transferencia host->device : %.4f ms\n", t->h2d_ms);
        fprintf(saida, "  calculo                    : %.4f ms\n", t->calculo_ms);
        fprintf(saida, "  transferencia device->host : %.4f ms\n", t->d2h_ms);
        fprintf(saida, "  total                      : %.4f ms\n", t->total_ms);
    }
}

int TCCuda_executar(TCCudaOperacao op, const char* arquivo_a, const char* arquivo_b,
                 int imprimir_matriz) {
    int erro = TCCUDA_DUZENTOS_OK;
    TCCudaMatriz* a = TCCuda_ler_matriz(arquivo_a, &erro);
    if (a == NULL) {
        fprintf(stderr, "Erro ao ler '%s': %s\n", arquivo_a ? arquivo_a : "(null)",
                TCCuda_mensagem_erro(erro));
        return erro;
    }
    TCCudaMatriz* b = TCCuda_ler_matriz(arquivo_b, &erro);
    if (b == NULL) {
        fprintf(stderr, "Erro ao ler '%s': %s\n", arquivo_b ? arquivo_b : "(null)",
                TCCuda_mensagem_erro(erro));
        TCCuda_liberar_matriz(a);
        return erro;
    }

    TCCudaMatriz* r = NULL;
    TCCudaTempos t;
    memset(&t, 0, sizeof(t));
    int rc;
    switch (op) {
        case TCCUDA_SOMAR:       rc = TCCuda_somar(a, b, &r, &t); break;
        case TCCUDA_SUBTRAIR:    rc = TCCuda_subtrair(a, b, &r, &t); break;
        case TCCUDA_MULTIPLICAR: rc = TCCuda_multiplicar(a, b, &r, &t); break;
        default:              rc = TCCUDA_ERRO_ARGUMENTO; break;
    }

    if (rc != TCCUDA_DUZENTOS_OK) {
        fprintf(stderr, "Erro na operacao (A %dx%d, B %dx%d): %s\n",
                a->linhas, a->colunas, b->linhas, b->colunas, TCCuda_mensagem_erro(rc));
    } else {
        TCCuda_imprimir_resultado(r, &t, imprimir_matriz, stdout);
    }

    TCCuda_liberar_matriz(r);
    TCCuda_liberar_matriz(a);
    TCCuda_liberar_matriz(b);
    return rc;
}

int TCCuda_executar_cadeia(const char* const* arquivos, int n, TCCudaOrdem ordem,
                           int imprimir_matriz) {
    if (arquivos == NULL || n < 1) return TCCUDA_ERRO_ARGUMENTO;

    std::vector<TCCudaMatriz*> lidas((size_t) n, (TCCudaMatriz*) NULL);
    int rc = TCCUDA_DUZENTOS_OK;
    for (int i = 0; i < n && rc == TCCUDA_DUZENTOS_OK; i++) {
        int erro = TCCUDA_DUZENTOS_OK;
        lidas[i] = TCCuda_ler_matriz(arquivos[i], &erro);
        if (lidas[i] == NULL) {
            fprintf(stderr, "Erro ao ler '%s': %s\n", arquivos[i] ? arquivos[i] : "(null)",
                    TCCuda_mensagem_erro(erro));
            rc = erro;
        }
    }

    TCCudaMatriz* r = NULL;
    TCCudaTempos t;
    memset(&t, 0, sizeof(t));
    long long custo = 0;
    if (rc == TCCUDA_DUZENTOS_OK) {
        std::vector<const TCCudaMatriz*> vista(lidas.begin(), lidas.end());
        rc = TCCuda_multiplicar_cadeia(vista.data(), n, ordem, &r, &t, &custo);
        if (rc != TCCUDA_DUZENTOS_OK)
            fprintf(stderr, "Erro na cadeia de %d matrizes: %s\n", n, TCCuda_mensagem_erro(rc));
    }

    if (rc == TCCUDA_DUZENTOS_OK) {
        std::vector<int> dims((size_t) n + 1), splits((size_t) n * n, 0);
        dims[0] = lidas[0]->linhas;
        for (int i = 0; i < n; i++) dims[i + 1] = lidas[i]->colunas;
        TCCuda_calcular_ordem(dims.data(), n, ordem, splits.data());
        std::vector<char> texto((size_t) n * 16 + 16);
        TCCuda_parentizacao_texto(splits.data(), n, texto.data(), texto.size());

        printf("Ordem de multiplicacao: %s\n",
               ordem == TCCUDA_ORDEM_OTIMA ? "otima (programacao dinamica)" : "esquerda para a direita");
        printf("Parentizacao: %s\n", texto.data());
        printf("Custo: %lld multiplicacoes escalares\n", custo);
        TCCuda_imprimir_resultado(r, &t, imprimir_matriz, stdout);
    }

    TCCuda_liberar_matriz(r);
    for (size_t i = 0; i < lidas.size(); i++) TCCuda_liberar_matriz(lidas[i]);
    return rc;
}
