/*
Formato do TXT lido (gerado por gerar_matrizes_txt.py):
     <linhas> <colunas>
     valores row-major separados por espaco
     (exatamente linhas*colunas valores; faltar ou sobrar e erro de arquivo;
     linhas e colunas de 1 a 2^31-1; valores finitos em float32: inf, nan ou
     numeros fora da faixa do float32 tambem sao erro de arquivo)
*/


#ifndef TCCUBLAS_H
#define TCCUBLAS_H

#include <stdio.h>


// Visibilidade dos simbolos no Windows: quem CONSTROI a biblioteca (ou compila
// TCCuBLAS.cu junto com o seu programa) define TCCUDA_BUILD e os simbolos sao
// exportados; quem apenas USA a DLL em outro projeto nao define nada e os
// simbolos sao importados. Em Linux a macro e vazia.
#if defined(_WIN32)
  #if defined(TCCUDA_BUILD)
    #define TCCUDA_API __declspec(dllexport)
  #else
    #define TCCUDA_API __declspec(dllimport)
  #endif
#else
  #define TCCUDA_API
#endif

#ifdef __cplusplus
extern "C" {
#endif


typedef struct {
    int linhas;
    int colunas;
    float* dados;   
} TCCudaMatriz;

// Tempos medidos com cudaEvent em milisegundos(ms).
typedef struct {
    double h2d_ms;      // host to(2) device
    double calculo_ms;  // operacao feita na GPU
    double d2h_ms;      // transferencia device to host (resultado)
    double total_ms;    // soma dos tempos acima
} TCCudaTempos;

typedef enum {
    TCCUDA_SOMAR = 0,
    TCCUDA_SUBTRAIR = 1,
    TCCUDA_MULTIPLICAR = 2
} TCCudaOperacao;

// Ordem de multiplicacao de uma cadeia A1*A2*...*An.
typedef enum {
    TCCUDA_ORDEM_OTIMA = 0,            // parentizacao otima (programacao dinamica)
    TCCUDA_ORDEM_ESQUERDA_DIREITA = 1  // ((A1*A2)*A3)*...*An
} TCCudaOrdem;

// Codigos de retorno.
enum {
    TCCUDA_DUZENTOS_OK = 0,        //Sem erro 
    TCCUDA_ERRO_ARGUMENTO = 1,     // argumento invalido (NULL, dimensao < 1 etc.)
    TCCUDA_ERRO_ARQUIVO = 2,       // nao abriu ou formato invalido
    TCCUDA_ERRO_DIMENSOES = 3,     // dimensoes incompativeis com a operacao
    TCCUDA_ERRO_MEMORIA = 4,       // malloc no host
    TCCUDA_ERRO_CUDA = 5,          // erro com driver da placa
    TCCUDA_ERRO_CUBLAS = 6         // erro do cuBLAS
};


TCCUDA_API const char* TCCuda_mensagem_erro(int codigo);



TCCUDA_API TCCudaMatriz* TCCuda_ler_matriz(const char* caminho, int* erro);
TCCUDA_API void TCCuda_liberar_matriz(TCCudaMatriz* m);



// Operacoes entre duas matrizes. Em qualquer erro, *resultado recebe NULL.
// Dimensao menor que 1 (ou matriz/dados NULL) devolve TCCUDA_ERRO_ARGUMENTO.
TCCUDA_API int TCCuda_somar(const TCCudaMatriz* a, const TCCudaMatriz* b,
              TCCudaMatriz** resultado, TCCudaTempos* tempos);
TCCUDA_API int TCCuda_subtrair(const TCCudaMatriz* a, const TCCudaMatriz* b,
                 TCCudaMatriz** resultado, TCCudaTempos* tempos);
TCCUDA_API int TCCuda_multiplicar(const TCCudaMatriz* a, const TCCudaMatriz* b,
                    TCCudaMatriz** resultado, TCCudaTempos* tempos);

// Imprime em `saida` (NULL = stdout da biblioteca). No Windows, um FILE* aberto pelo
// seu programa so e valido dentro da DLL se os dois usarem o mesmo runtime de C: a
// DLL e compilada com /MD (CRT dinamico, ucrtbase.dll), entao compile o seu
// programa tambem com /MD. Com /MT, passe NULL.
TCCUDA_API void TCCuda_imprimir_resultado(const TCCudaMatriz* r, const TCCudaTempos* t,
                            int imprimir_matriz, FILE* saida);



TCCUDA_API int TCCuda_executar(TCCudaOperacao op, const char* arquivo_a, const char* arquivo_b,
                 int imprimir_matriz);


// ---------------------------------------------------------------------------
// Cadeia de matrizes A1*A2*...*An
// ---------------------------------------------------------------------------

// Calcula a ordem de multiplicacao de uma cadeia.
//   dims  : n+1 inteiros; a matriz i (0-indexada) tem dims[i] x dims[i+1].
//   n     : numero de matrizes.
//   ordem : TCCUDA_ORDEM_OTIMA (programacao dinamica) ou ESQUERDA_DIREITA.
//   splits: saida opcional (NULL permitido) com n*n inteiros: splits[i*n+j] = k
//           significa que o produto das matrizes i..j divide-se em (i..k)(k+1..j).
//           E sempre zerada antes de qualquer validacao (exceto dims NULL ou n < 1);
//           so descreve uma parentizacao quando o retorno e >= 0.
// Retorna o custo em multiplicacoes escalares, ou -1 se os argumentos forem invalidos
// ou se o custo da ordem pedida nao couber em 64 bits (precisa ser menor que 2^63 - 1;
// nesse caso, nao use `splits`). Se todas as dimensoes forem ate D e
// (n - 1) * D^3 < 2^63 - 1, o custo sempre cabe (n = 8: D ate cerca de 1 milhao).
TCCUDA_API long long TCCuda_calcular_ordem(const int* dims, int n, TCCudaOrdem ordem,
                                           int* splits);

// Escreve a parentizacao em texto, ex.: "((A1*A2)*A3)", a partir de `splits`.
// Retorna TCCUDA_DUZENTOS_OK, ou ERRO_ARGUMENTO se `tamanho` for insuficiente ou se
// `splits` nao descrever uma parentizacao (algum k usado fora de [i, j-1]), caso em
// que `saida` fica vazia. Reserve pelo menos 16*n + 16 caracteres.
TCCUDA_API int TCCuda_parentizacao_texto(const int* splits, int n, char* saida,
                                         size_t tamanho);

// Multiplica a cadeia na GPU na ordem escolhida. Envia as n matrizes uma vez,
// mantem os produtos parciais na GPU e traz so o resultado final. Cada matriz
// (entrada ou produto parcial) deixa de ocupar a GPU assim que o produto que a usa
// e calculado, e o espaco e reaproveitado pelos produtos seguintes.
//   matrizes: vetor de n ponteiros para matrizes do host.
//   resultado: recebe uma matriz alocada pela biblioteca (libere com
//              TCCuda_liberar_matriz).
//   tempos / custo: opcionais (NULL permitido); custo = multiplicacoes escalares.
TCCUDA_API int TCCuda_multiplicar_cadeia(const TCCudaMatriz* const* matrizes, int n,
                                         TCCudaOrdem ordem, TCCudaMatriz** resultado,
                                         TCCudaTempos* tempos, long long* custo);

// Le n matrizes de arquivos TXT, multiplica a cadeia e imprime a ordem usada, o
// custo, as dimensoes, a matriz (se imprimir_matriz) e os tempos.
TCCUDA_API int TCCuda_executar_cadeia(const char* const* arquivos, int n, TCCudaOrdem ordem,
                                      int imprimir_matriz);

// Pico de memoria da GPU (bytes) da ultima operacao chamada PELA THREAD que chama
// esta funcao: a maior soma das matrizes presentes na GPU ao mesmo tempo (sem o
// alinhamento). Duas matrizes: A + B + resultado. Cadeia: entradas ainda nao
// consumidas + produtos parciais ainda necessarios + o produto sendo calculado.
// E 0 se essa operacao falhou antes de usar a GPU ou nao precisou dela (n = 1).
TCCUDA_API long long TCCuda_pico_memoria_device(void);

// Resumo (SHA-256, 12 digitos) dos fontes com que a biblioteca foi compilada
// (TCCuBLAS.cu, TCCuBLAS.h e Makefile), ou "desconhecida" se o Makefile nao
// conseguiu gera-lo (Python ausente). Usado pelo benchmark para recusar uma
// biblioteca compilada de outros fontes.
TCCUDA_API const char* TCCuda_versao_fontes(void);

// Memoria da GPU (bytes) que a biblioteca mantem reservada entre chamadas. Ela e
// reaproveitada pelas operacoes, cresce ate o tamanho da maior ja executada e so e
// devolvida por TCCuda_finalizar.
TCCUDA_API long long TCCuda_memoria_reservada_device(void);

// Libera a memoria da GPU reservada, o buffer fixado de envio (memoria do host,
// ate 64 MiB, usado para matrizes de ate 1 MiB) e o handle do cuBLAS mantidos entre
// chamadas (o sistema operacional os libera ao encerrar o processo). Use se o programa
// precisar da VRAM para outra coisa; a biblioteca os recria sozinha se for preciso.
// Espera as operacoes em andamento terminarem.
TCCUDA_API void TCCuda_finalizar(void);

// THREAD-SAFETY: todas as funcoes podem ser chamadas de varias threads ao mesmo
// tempo. As operacoes na GPU sao serializadas internamente por um mutex (uma por
// vez), o que mantem os tempos medidos corretos; nao ha ganho de velocidade em
// chamar de varias threads. Matrizes de entrada nao podem ser modificadas por
// outra thread durante a chamada que as usa, e cada TCCudaMatriz devolvida
// pertence a thread que a recebeu.

#ifdef __cplusplus
}
#endif

#endif // TCCUBLAS_H
