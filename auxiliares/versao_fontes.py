"""
Resumo (SHA-256, 12 digitos) de arquivos-fonte, igual no Windows e no Linux (as
quebras de linha CRLF sao normalizadas para LF antes do calculo).

Usado de dois lados, para conferir que a biblioteca compilada corresponde aos
fontes atuais:
  - o Makefile roda este script ao compilar e grava o resumo de
    TCCuBLAS.cu, TCCuBLAS.h e Makefile em versao_fontes.h, que a biblioteca
    devolve em TCCuda_versao_fontes();
  - o benchmark (ambiente.py) calcula o mesmo resumo e compara.

Uso: python versao_fontes.py versao_fontes.h

So usa a biblioteca padrao (o build nao depende do NumPy).
"""

import hashlib
import os
import sys

PASTA_TCC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Arquivos que determinam o que a biblioteca faz (o Makefile define como se compila).
FONTES_DA_BIBLIOTECA = ("TCCuBLAS.cu", "TCCuBLAS.h", "Makefile")


def resumo(nomes, pasta=PASTA_TCC):
    """SHA-256 (12 digitos hexadecimais) do conteudo dos arquivos, em ordem."""
    h = hashlib.sha256()
    for nome in nomes:
        with open(os.path.join(pasta, nome), "rb") as f:
            h.update(f.read().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:12]


def main():
    if len(sys.argv) != 2:
        sys.exit("uso: python versao_fontes.py ARQUIVO_DE_SAIDA.h")
    with open(sys.argv[1], "w", encoding="ascii", newline="\n") as f:
        f.write("// Gerado por auxiliares/versao_fontes.py ao compilar. Nao edite.\n")
        f.write(f'#define TCCUDA_VERSAO_FONTES "{resumo(FONTES_DA_BIBLIOTECA)}"\n')


if __name__ == "__main__":
    main()
