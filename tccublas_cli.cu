
#include "TCCuBLAS.h"

#include <stdio.h>
#include <string.h>

#include <vector>

static void uso(const char* prog) {
    fprintf(stderr,
            "Uso:\n"
            "  %s <soma|subtracao|multiplicacao> matriz_a.txt matriz_b.txt [--sem-matriz]\n"
            "  %s cadeia matriz_1.txt matriz_2.txt [matriz_3.txt ...] [--esq-dir] [--sem-matriz]\n"
            "\n"
            "  cadeia      multiplica A1*A2*...*An na GPU (ordem otima por programacao dinamica)\n"
            "  --esq-dir   na cadeia, multiplica da esquerda para a direita (sem otimizar)\n"
            "  --sem-matriz  nao imprime a matriz resultante\n",
            prog, prog);
}

int main(int argc, char** argv) {
    if (argc < 4) {
        uso(argv[0]);
        return 1;
    }

    // Cadeia de matrizes: tccublas cadeia A.txt B.txt C.txt ... [opcoes]
    if (strcmp(argv[1], "cadeia") == 0) {
        std::vector<const char*> arquivos;
        int imprimir = 1;
        TCCudaOrdem ordem = TCCUDA_ORDEM_OTIMA;
        for (int i = 2; i < argc; i++) {
            if (strcmp(argv[i], "--sem-matriz") == 0) imprimir = 0;
            else if (strcmp(argv[i], "--esq-dir") == 0) ordem = TCCUDA_ORDEM_ESQUERDA_DIREITA;
            else arquivos.push_back(argv[i]);
        }
        if (arquivos.size() < 2) {
            uso(argv[0]);
            return 1;
        }
        return TCCuda_executar_cadeia(arquivos.data(), (int) arquivos.size(), ordem, imprimir);
    }

    TCCudaOperacao op;
    if (strcmp(argv[1], "soma") == 0) op = TCCUDA_SOMAR;
    else if (strcmp(argv[1], "subtracao") == 0) op = TCCUDA_SUBTRAIR;
    else if (strcmp(argv[1], "multiplicacao") == 0) op = TCCUDA_MULTIPLICAR;
    else {
        uso(argv[0]);
        return 1;
    }

    int imprimir = 1;
    if (argc >= 5 && strcmp(argv[4], "--sem-matriz") == 0) imprimir = 0;

    return TCCuda_executar(op, argv[2], argv[3], imprimir);
}
