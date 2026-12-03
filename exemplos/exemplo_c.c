/*
 * Exemplo de uso da TCCuBLAS em um programa em C (outro projeto).
 *
 * Multiplica a cadeia A1*A2*A3 (50x5, 5x100, 100x10) na GPU, mostra a
 * parentizacao otima escolhida e compara com a ordem esquerda -> direita.
 *
 * Compilar (a partir da pasta TCCuBLAS/, com a biblioteca ja compilada):
 *   Windows (prompt do MSVC):  cl /nologo /MD /I. exemplos\exemplo_c.c libTCCuBLAS.lib
 *   (/MD: mesmo runtime de C da DLL; ver TCCuda_imprimir_resultado em TCCuBLAS.h)
 *   Linux:                     gcc exemplos/exemplo_c.c -I. -L. -lTCCuBLAS -o exemplo_c
 * Executar com libTCCuBLAS.dll (ou .so) e as bibliotecas cuBLAS do CUDA 12 no
 * PATH (Windows) ou no LD_LIBRARY_PATH (Linux).
 */
#include <stdio.h>
#include <stdlib.h>

#include "TCCuBLAS.h"

#define N 3   /* numero de matrizes da cadeia */

/* Matriz do proprio programa (o seu codigo é dono dela; libere com free). */
static TCCudaMatriz criar(int linhas, int colunas, float inicio) {
    TCCudaMatriz m;
    m.linhas = linhas;
    m.colunas = colunas;
    m.dados = (float*) malloc(sizeof(float) * (size_t) linhas * colunas);
    for (long i = 0; i < (long) linhas * colunas; i++)
        m.dados[i] = inicio + (float) (i % 7) * 0.01f;   /* valores quaisquer */
    return m;
}

int main(void) {
    int dims[N + 1] = {50, 5, 100, 10};   /* a matriz i tem dims[i] x dims[i+1] */
    TCCudaMatriz m[N];
    const TCCudaMatriz* cadeia[N];
    for (int i = 0; i < N; i++) {
        m[i] = criar(dims[i], dims[i + 1], 0.1f * (float) (i + 1));
        cadeia[i] = &m[i];
    }

    /* 1) Ordem de multiplicacao (so calculo no host, nao usa a GPU). */
    int splits[N * N];
    char texto[16 * N + 16];
    long long otimo = TCCuda_calcular_ordem(dims, N, TCCUDA_ORDEM_OTIMA, splits);
    TCCuda_parentizacao_texto(splits, N, texto, sizeof(texto));
    printf("ordem otima        : %s  (%lld multiplicacoes escalares)\n", texto, otimo);

    long long ingenuo = TCCuda_calcular_ordem(dims, N, TCCUDA_ORDEM_ESQUERDA_DIREITA, splits);
    TCCuda_parentizacao_texto(splits, N, texto, sizeof(texto));
    printf("esquerda->direita  : %s  (%lld multiplicacoes escalares)\n", texto, ingenuo);

    /* 2) Multiplica a cadeia na GPU (ordem otima). */
    TCCudaMatriz* resultado = NULL;
    TCCudaTempos tempos;
    int rc = TCCuda_multiplicar_cadeia(cadeia, N, TCCUDA_ORDEM_OTIMA, &resultado, &tempos, NULL);
    if (rc != TCCUDA_DUZENTOS_OK) {
        fprintf(stderr, "erro: %s\n", TCCuda_mensagem_erro(rc));
        return 1;
    }

    printf("resultado: %d x %d, primeiro elemento = %f\n",
           resultado->linhas, resultado->colunas, resultado->dados[0]);
    printf("tempo: h2d %.4f ms | calculo %.4f ms | d2h %.4f ms | total %.4f ms\n",
           tempos.h2d_ms, tempos.calculo_ms, tempos.d2h_ms, tempos.total_ms);

    /* O resultado foi alocado DENTRO da biblioteca: libere-o com a funcao dela "TCCuda_liberar_matriz(matriz)"
     * (nunca com free(), que pode ser de outra runtime em C no Windows). */
    TCCuda_liberar_matriz(resultado);
    for (int i = 0; i < N; i++) free(m[i].dados);   /* suas matrizes: free normal */

    TCCuda_finalizar();   /* opcional: libera a memoria da GPU, o buffer de envio e o handle */
    return 0;
}
