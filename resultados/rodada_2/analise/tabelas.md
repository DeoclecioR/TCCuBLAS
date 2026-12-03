# Resultados do benchmark

- Arquivos: 30; sementes: 30; casos: 12; linhas: 1800.
- Linhas com `correto=False`: 0.
- Versão do código: 283db163ef1e.
- Execuções: 1 (início: 2026-11-30T15:16:41-03:00).
- GPU nas abordagens de GPU: 40 a 68 °C; clock de processamento ao fim das repetições: mediana 1809 MHz (139–1822).
- Medições de GPU com limitação térmica ou de hardware: 0/1080; com limite de potência: 256/1080.
- Medições de GPU com clock baixo: 2/1080 — semente 3, n=3 32–1024, CuPy, ordem ótima (139 MHz); semente 23, n=3 32–1024, CuPy, ordem ótima (139 MHz).

Valores entre sementes. Cada semente é uma instância (dimensões diferentes) e já traz a mediana das repetições de tempo.

## Tabela 1 — Tempo total ponta a ponta (ms), mediana

| Caso | NumPy, esquerda→direita | NumPy, ordem ótima (multi_dot) | CuPy, ordem ótima | TCCuBLAS, esquerda→direita | TCCuBLAS, ordem ótima |
|---|---|---|---|---|---|
| n=3, 32–1024 | 1,28 | 0,99 | 1,06 | 1,09 | 0,95 |
| n=5, 32–1024 | 2,72 | 1,20 | 1,25 | 1,67 | 1,18 |
| n=8, 32–1024 | 4,90 | 1,55 | 1,70 | 2,58 | 1,58 |
| n=12, 32–1024 | 7,40 | 2,26 | 2,47 | 3,74 | 2,21 |
| n=8, 480–512 | 3,41 | 3,42 | 2,10 | 2,07 | 2,06 |
| n=8, 128–512 | 1,51 | 1,14 | 1,27 | 0,84 | 0,69 |
| n=8, 16–512 | 1,15 | 0,67 | 1,23 | 0,57 | 0,42 |
| n=8, 64–2048 | 31,3 | 7,44 | 5,88 | 13,2 | 5,79 |
| n=8, 3840–4096 | 1334 | 1240 | 538 | 541 | 537 |
| n=8, 1024–4096 | 398 | 187 | 91,8 | 158 | 91,4 |
| n=8, 128–4096 | 226 | 48,6 | 28,4 | 86,7 | 29,5 |
| n=8, 256–8192 | 1642 | 335 | 177 | 637 | 176 |

## Tabela 2 — GFLOP/s sobre o tempo total, mediana

A ordem esquerda→direita executa mais operações: um GFLOP/s maior nela não significa menor tempo. Compare GFLOP/s só entre abordagens com a mesma ordem.

| Caso | NumPy, esquerda→direita | NumPy, ordem ótima (multi_dot) | CuPy, ordem ótima | TCCuBLAS, esquerda→direita | TCCuBLAS, ordem ótima |
|---|---|---|---|---|---|
| n=3, 32–1024 | 425 | 395 | 435 | 503 | 440 |
| n=5, 32–1024 | 437 | 323 | 315 | 747 | 330 |
| n=8, 32–1024 | 433 | 256 | 240 | 835 | 264 |
| n=12, 32–1024 | 430 | 229 | 220 | 867 | 229 |
| n=8, 480–512 | 505 | 492 | 791 | 824 | 803 |
| n=8, 128–512 | 308 | 206 | 189 | 578 | 336 |
| n=8, 16–512 | 245 | 76,9 | 40,1 | 457 | 118 |
| n=8, 64–2048 | 553 | 433 | 525 | 1289 | 535 |
| n=8, 3840–4096 | 658 | 688 | 1589 | 1632 | 1589 |
| n=8, 1024–4096 | 622 | 639 | 1368 | 1532 | 1365 |
| n=8, 128–4096 | 601 | 528 | 895 | 1521 | 911 |
| n=8, 256–8192 | 660 | 627 | 1184 | 1635 | 1210 |

## Tabela 3 — Ganho da ordem ótima sobre a esquerda→direita (vezes)

Mediana (1º–3º quartil). Multiplicações: contagem teórica; cálculo e total: tempos medidos na TCCuBLAS.

| Caso | Multiplicações | Tempo de cálculo | Tempo total |
|---|---|---|---|
| n=3, 32–1024 | 1,07 (1,00–1,32) | 1,02 (1,00–1,33) | 1,02 (0,98–1,13) |
| n=5, 32–1024 | 2,24 (1,33–5,09) | 1,78 (1,35–3,32) | 1,25 (1,14–1,57) |
| n=8, 32–1024 | 5,21 (2,61–7,66) | 3,45 (1,94–4,65) | 1,64 (1,36–1,90) |
| n=12, 32–1024 | 6,82 (2,89–8,63) | 3,91 (2,42–5,05) | 1,83 (1,46–2,05) |
| n=8, 480–512 | 1,03 (1,01–1,04) | 1,00 (1,00–1,01) | 1,00 (1,00–1,00) |
| n=8, 128–512 | 2,09 (1,47–2,32) | 1,53 (1,18–1,86) | 1,20 (1,07–1,31) |
| n=8, 16–512 | 5,21 (2,63–7,75) | 2,29 (1,61–2,73) | 1,34 (1,20–1,42) |
| n=8, 64–2048 | 5,19 (2,61–7,62) | 4,02 (2,23–5,77) | 2,19 (1,56–2,60) |
| n=8, 3840–4096 | 1,03 (1,01–1,04) | 1,01 (1,00–1,01) | 1,01 (1,00–1,01) |
| n=8, 1024–4096 | 2,09 (1,47–2,32) | 2,16 (1,49–2,37) | 1,89 (1,39–2,05) |
| n=8, 128–4096 | 5,18 (2,61–7,62) | 4,97 (2,66–6,49) | 3,14 (2,03–3,82) |
| n=8, 256–8192 | 5,18 (2,61–7,62) | 4,98 (2,55–7,55) | 3,91 (2,20–5,25) |

## Tabela 4 — Outra abordagem ÷ TCCuBLAS (ordem ótima)

Mediana (1º–3º quartil); depois, em quantas sementes a TCCuBLAS foi mais rápida. Acima de 1, a TCCuBLAS é mais rápida.

| Caso | CuPy: cálculo | CuPy: total | NumPy multi_dot: total |
|---|---|---|---|
| n=3, 32–1024 | 1,01 (0,99–1,10); 20/30 | 1,04 (1,00–1,14); 23/30 | 1,11 (0,89–1,23); 18/30 |
| n=5, 32–1024 | 1,00 (1,00–1,51); 16/30 | 1,03 (0,98–1,13); 19/30 | 1,07 (0,92–1,33); 18/30 |
| n=8, 32–1024 | 1,24 (1,00–1,73); 22/30 | 1,07 (0,98–1,22); 21/30 | 1,03 (0,90–1,12); 18/30 |
| n=12, 32–1024 | 1,54 (1,00–2,27); 25/30 | 1,15 (0,97–1,28); 20/30 | 1,06 (1,01–1,19); 23/30 |
| n=8, 480–512 | 1,00 (1,00–1,00); 8/30 | 1,02 (1,01–1,02); 27/30 | 1,63 (1,55–1,75); 30/30 |
| n=8, 128–512 | 2,48 (2,05–2,91); 30/30 | 1,84 (1,61–2,04); 30/30 | 1,67 (1,55–1,76); 30/30 |
| n=8, 16–512 | 5,91 (4,70–6,51); 30/30 | 2,96 (2,38–3,20); 30/30 | 1,47 (1,42–1,58); 30/30 |
| n=8, 64–2048 | 1,00 (1,00–1,00); 14/30 | 1,00 (0,98–1,00); 13/30 | 1,19 (0,94–1,44); 21/30 |
| n=8, 3840–4096 | 1,00 (1,00–1,00); 14/30 | 1,00 (1,00–1,00); 28/30 | 2,30 (2,29–2,34); 30/30 |
| n=8, 1024–4096 | 1,00 (0,99–1,00); 12/30 | 1,01 (1,00–1,01); 24/30 | 2,17 (2,12–2,21); 30/30 |
| n=8, 128–4096 | 1,00 (0,99–1,00); 16/30 | 1,02 (1,01–1,03); 27/30 | 1,68 (1,49–1,84); 28/30 |
| n=8, 256–8192 | 1,00 (1,00–1,01); 16/30 | 1,02 (1,02–1,04); 28/30 | 1,91 (1,85–2,06); 30/30 |

## Tabela 5 — Etapas na GPU (ms, mediana)

| Caso | Abordagem | Host→GPU | Cálculo | GPU→host | Transferência ÷ cálculo |
|---|---|---|---|---|---|
| n=3, 32–1024 | CuPy, ordem ótima | 0,407 | 0,374 | 0,211 | 1,63 |
| n=3, 32–1024 | TCCuBLAS, ordem ótima | 0,351 | 0,359 | 0,151 | 1,71 |
| n=5, 32–1024 | CuPy, ordem ótima | 0,590 | 0,407 | 0,159 | 1,60 |
| n=5, 32–1024 | TCCuBLAS, ordem ótima | 0,572 | 0,350 | 0,152 | 1,92 |
| n=8, 32–1024 | CuPy, ordem ótima | 0,817 | 0,599 | 0,125 | 1,67 |
| n=8, 32–1024 | TCCuBLAS, ordem ótima | 0,829 | 0,386 | 0,119 | 2,47 |
| n=12, 32–1024 | CuPy, ordem ótima | 1,275 | 0,914 | 0,314 | 1,62 |
| n=12, 32–1024 | TCCuBLAS, ordem ótima | 1,280 | 0,564 | 0,307 | 2,62 |
| n=8, 480–512 | CuPy, ordem ótima | 0,710 | 1,181 | 0,157 | 0,74 |
| n=8, 480–512 | TCCuBLAS, ordem ótima | 0,653 | 1,182 | 0,151 | 0,68 |
| n=8, 128–512 | CuPy, ordem ótima | 0,480 | 0,652 | 0,076 | 0,86 |
| n=8, 128–512 | TCCuBLAS, ordem ótima | 0,273 | 0,262 | 0,069 | 1,37 |
| n=8, 16–512 | CuPy, ordem ótima | 0,453 | 0,645 | 0,063 | 0,81 |
| n=8, 16–512 | TCCuBLAS, ordem ótima | 0,185 | 0,110 | 0,048 | 2,20 |
| n=8, 64–2048 | CuPy, ordem ótima | 2,875 | 2,386 | 0,472 | 1,37 |
| n=8, 64–2048 | TCCuBLAS, ordem ótima | 2,861 | 2,380 | 0,465 | 1,30 |
| n=8, 3840–4096 | CuPy, ordem ótima | 42,217 | 487,715 | 7,717 | 0,10 |
| n=8, 3840–4096 | TCCuBLAS, ordem ótima | 40,577 | 488,309 | 7,743 | 0,10 |
| n=8, 1024–4096 | CuPy, ordem ótima | 16,928 | 73,026 | 2,761 | 0,30 |
| n=8, 1024–4096 | TCCuBLAS, ordem ótima | 15,992 | 73,273 | 2,729 | 0,29 |
| n=8, 128–4096 | CuPy, ordem ótima | 11,493 | 15,447 | 1,505 | 0,87 |
| n=8, 128–4096 | TCCuBLAS, ordem ótima | 10,518 | 15,565 | 1,492 | 0,84 |
| n=8, 256–8192 | CuPy, ordem ótima | 46,144 | 117,935 | 5,759 | 0,47 |
| n=8, 256–8192 | TCCuBLAS, ordem ótima | 40,610 | 116,076 | 5,761 | 0,43 |

## Tabela 6 — Maior erro relativo contra a referência em float64

| Abordagem | Erro relativo máximo |
|---|---|
| NumPy, esquerda→direita | 1,20e-06 |
| NumPy, ordem ótima (multi_dot) | 1,26e-06 |
| CuPy, ordem ótima | 5,70e-06 |
| TCCuBLAS, esquerda→direita | 6,57e-06 |
| TCCuBLAS, ordem ótima | 5,70e-06 |

## Tabela 7 — Intervalo de confiança da mediana das razões (tempo total)

Cada coluna é a razão A ÷ B entre os tempos. Mediana [limite inferior; limite superior]; depois, em quantas sementes B foi mais rápida. Acima de 1, B é mais rápida. O intervalo não supõe distribuição: são dois dos valores ordenados das sementes, com cobertura de ao menos 95% (com 30 sementes, o 10º e o 21º: 95,7%).

| Caso | CuPy ÷ TCCuBLAS ótima | NumPy multi_dot ÷ TCCuBLAS ótima | TCCuBLAS esquerda→direita ÷ ótima | NumPy esquerda→direita ÷ TCCuBLAS ótima | NumPy multi_dot ÷ TCCuBLAS esquerda→direita |
|---|---|---|---|---|---|
| n=3, 32–1024 | 1,038 [1,008; 1,115]; 23/30 | 1,105 [0,925; 1,196]; 18/30 | 1,020 [0,998; 1,092]; 20/30 | 1,331 [1,007; 1,463]; 21/30 | 1,017 [0,861; 1,140]; 15/30 |
| n=5, 32–1024 | 1,033 [0,991; 1,093]; 19/30 | 1,069 [0,958; 1,272]; 18/30 | 1,250 [1,153; 1,464]; 29/30 | 2,057 [1,713; 2,703]; 27/30 | 0,882 [0,745; 1,008]; 11/30 |
| n=8, 32–1024 | 1,069 [1,000; 1,183]; 21/30 | 1,034 [0,945; 1,072]; 18/30 | 1,643 [1,389; 1,827]; 29/30 | 3,132 [2,494; 3,689]; 29/30 | 0,629 [0,536; 0,771]; 4/30 |
| n=12, 32–1024 | 1,150 [0,987; 1,229]; 20/30 | 1,057 [1,024; 1,133]; 23/30 | 1,826 [1,538; 1,998]; 30/30 | 3,872 [3,178; 4,255]; 28/30 | 0,583 [0,551; 0,737]; 2/30 |
| n=8, 480–512 | 1,016 [1,014; 1,017]; 27/30 | 1,632 [1,557; 1,717]; 30/30 | 1,002 [1,001; 1,003]; 22/30 | 1,622 [1,560; 1,695]; 30/30 | 1,628 [1,556; 1,703]; 30/30 |
| n=8, 128–512 | 1,843 [1,649; 2,002]; 30/30 | 1,671 [1,591; 1,753]; 30/30 | 1,201 [1,127; 1,298]; 28/30 | 2,134 [1,950; 2,294]; 30/30 | 1,373 [1,276; 1,480]; 29/30 |
| n=8, 16–512 | 2,963 [2,485; 3,130]; 30/30 | 1,472 [1,429; 1,539]; 30/30 | 1,339 [1,227; 1,417]; 30/30 | 2,494 [2,189; 2,791]; 30/30 | 1,110 [1,020; 1,227]; 22/30 |
| n=8, 64–2048 | 0,998 [0,979; 1,001]; 13/30 | 1,187 [1,028; 1,427]; 21/30 | 2,194 [1,791; 2,505]; 29/30 | 5,168 [4,038; 5,942]; 28/30 | 0,585 [0,402; 0,750]; 3/30 |
| n=8, 3840–4096 | 1,003 [1,002; 1,004]; 28/30 | 2,304 [2,292; 2,339]; 30/30 | 1,005 [0,999; 1,012]; 20/30 | 2,490 [2,468; 2,522]; 30/30 | 2,288 [2,280; 2,307]; 30/30 |
| n=8, 1024–4096 | 1,005 [1,004; 1,011]; 24/30 | 2,166 [2,130; 2,198]; 30/30 | 1,885 [1,602; 1,984]; 30/30 | 4,670 [3,905; 4,960]; 30/30 | 1,166 [1,074; 1,386]; 25/30 |
| n=8, 128–4096 | 1,021 [1,011; 1,025]; 27/30 | 1,679 [1,518; 1,819]; 28/30 | 3,144 [2,307; 3,674]; 28/30 | 7,987 [5,679; 9,233]; 29/30 | 0,554 [0,432; 0,879]; 5/30 |
| n=8, 256–8192 | 1,022 [1,017; 1,034]; 28/30 | 1,910 [1,873; 1,996]; 30/30 | 3,908 [2,363; 4,803]; 29/30 | 9,779 [6,105; 12,190]; 30/30 | 0,514 [0,395; 0,856]; 6/30 |

## Ambiente

```
plataforma=Windows-11-10.0.26200-SP0
cpu=AMD Ryzen 5 5600X 6-Core Processor
cpu_threads_logicas=12
ram_gib=15.9
python=3.12.10
numpy=1.26.4
numpy_blas=openblas64 0.3.23.dev
numpy_blas_config=OpenBLAS 0.3.23.dev  USE64BITINT DYNAMIC_ARCH NO_AFFINITY Zen MAX_THREADS=24
numpy_blas_threads=12
cupy=13.3.0
gpu_nome_driver_vram=NVIDIA GeForce GTX 1050 Ti, 582.78, 4096 MiB
cuda_runtime_cupy=12.6
cuda_max_suportado_driver=13.0
nvcc=release 12.6, V12.6.20
plano_de_energia=8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c  (Alto desempenho)
versao_codigo=283db163ef1e
hash_biblioteca=c5cd09aa2300
inicio_execucao=2026-11-30T15:16:41-03:00
fim_execucao=2026-11-30T16:23:41-03:00
sementes_nesta_execucao=1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30
sementes_concluidas=1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30
repeticoes_por_caso=10
aquecimento=min. 3 iteracoes e 0.2 s
semente_valores=42
tolerancia_erro_relativo=5e-05
resultados_incorretos=0
falhas=0
```
