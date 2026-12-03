# Resultados do benchmark

- Arquivos: 30; sementes: 30; casos: 12; linhas: 1800.
- Linhas com `correto=False`: 0.
- Versão do código: 283db163ef1e.
- Execuções: 1 (início: 2026-11-30T13:50:09-03:00).
- GPU nas abordagens de GPU: 42 a 68 °C; clock de processamento ao fim das repetições: mediana 1809 MHz (139–1835).
- Medições de GPU com limitação térmica ou de hardware: 0/1080; com limite de potência: 269/1080.
- Medições de GPU com clock baixo: 3/1080 — semente 3, n=3 32–1024, CuPy, ordem ótima (139 MHz); semente 6, n=3 32–1024, TCCuBLAS, ordem ótima (746 MHz); semente 24, n=3 32–1024, TCCuBLAS, ordem ótima (911 MHz).

Valores entre sementes. Cada semente é uma instância (dimensões diferentes) e já traz a mediana das repetições de tempo.

## Tabela 1 — Tempo total ponta a ponta (ms), mediana

| Caso | NumPy, esquerda→direita | NumPy, ordem ótima (multi_dot) | CuPy, ordem ótima | TCCuBLAS, esquerda→direita | TCCuBLAS, ordem ótima |
|---|---|---|---|---|---|
| n=3, 32–1024 | 1,32 | 0,96 | 1,03 | 1,15 | 1,16 |
| n=5, 32–1024 | 2,89 | 1,25 | 1,26 | 1,72 | 1,19 |
| n=8, 32–1024 | 4,88 | 1,57 | 1,64 | 2,49 | 1,51 |
| n=12, 32–1024 | 7,67 | 2,31 | 2,54 | 3,77 | 2,24 |
| n=8, 480–512 | 3,39 | 3,30 | 2,10 | 2,07 | 2,06 |
| n=8, 128–512 | 1,48 | 1,14 | 1,28 | 0,84 | 0,68 |
| n=8, 16–512 | 1,12 | 0,66 | 1,23 | 0,57 | 0,42 |
| n=8, 64–2048 | 30,9 | 7,35 | 5,87 | 13,2 | 5,80 |
| n=8, 3840–4096 | 1339 | 1244 | 539 | 541 | 537 |
| n=8, 1024–4096 | 398 | 187 | 91,9 | 157 | 91,4 |
| n=8, 128–4096 | 225 | 48,7 | 28,3 | 86,3 | 30,9 |
| n=8, 256–8192 | 1654 | 335 | 181 | 638 | 178 |

## Tabela 2 — GFLOP/s sobre o tempo total, mediana

A ordem esquerda→direita executa mais operações: um GFLOP/s maior nela não significa menor tempo. Compare GFLOP/s só entre abordagens com a mesma ordem.

| Caso | NumPy, esquerda→direita | NumPy, ordem ótima (multi_dot) | CuPy, ordem ótima | TCCuBLAS, esquerda→direita | TCCuBLAS, ordem ótima |
|---|---|---|---|---|---|
| n=3, 32–1024 | 426 | 388 | 411 | 494 | 389 |
| n=5, 32–1024 | 422 | 318 | 310 | 740 | 323 |
| n=8, 32–1024 | 427 | 250 | 238 | 847 | 263 |
| n=12, 32–1024 | 419 | 220 | 207 | 874 | 230 |
| n=8, 480–512 | 515 | 508 | 790 | 827 | 806 |
| n=8, 128–512 | 313 | 202 | 177 | 577 | 335 |
| n=8, 16–512 | 240 | 77,6 | 40,2 | 452 | 119 |
| n=8, 64–2048 | 538 | 431 | 524 | 1294 | 533 |
| n=8, 3840–4096 | 656 | 687 | 1587 | 1628 | 1590 |
| n=8, 1024–4096 | 620 | 636 | 1377 | 1525 | 1380 |
| n=8, 128–4096 | 600 | 529 | 894 | 1524 | 897 |
| n=8, 256–8192 | 657 | 618 | 1174 | 1636 | 1206 |

## Tabela 3 — Ganho da ordem ótima sobre a esquerda→direita (vezes)

Mediana (1º–3º quartil). Multiplicações: contagem teórica; cálculo e total: tempos medidos na TCCuBLAS.

| Caso | Multiplicações | Tempo de cálculo | Tempo total |
|---|---|---|---|
| n=3, 32–1024 | 1,07 (1,00–1,32) | 1,01 (0,97–1,29) | 1,01 (0,98–1,11) |
| n=5, 32–1024 | 2,24 (1,33–5,09) | 1,78 (1,38–3,32) | 1,24 (1,13–1,55) |
| n=8, 32–1024 | 5,21 (2,61–7,66) | 3,47 (1,93–4,70) | 1,62 (1,37–1,89) |
| n=12, 32–1024 | 6,82 (2,89–8,63) | 3,89 (2,44–5,04) | 1,83 (1,46–2,00) |
| n=8, 480–512 | 1,03 (1,01–1,04) | 1,01 (1,00–1,01) | 1,00 (1,00–1,01) |
| n=8, 128–512 | 2,09 (1,47–2,32) | 1,53 (1,18–1,86) | 1,20 (1,05–1,31) |
| n=8, 16–512 | 5,21 (2,63–7,75) | 2,28 (1,63–2,73) | 1,35 (1,19–1,45) |
| n=8, 64–2048 | 5,19 (2,61–7,62) | 4,01 (2,21–5,76) | 2,20 (1,58–2,61) |
| n=8, 3840–4096 | 1,03 (1,01–1,04) | 1,01 (1,00–1,02) | 1,01 (1,00–1,02) |
| n=8, 1024–4096 | 2,09 (1,47–2,32) | 2,17 (1,49–2,38) | 1,89 (1,39–2,05) |
| n=8, 128–4096 | 5,18 (2,61–7,62) | 4,82 (2,67–6,60) | 3,08 (2,02–3,84) |
| n=8, 256–8192 | 5,18 (2,61–7,62) | 4,95 (2,55–7,39) | 3,90 (2,18–5,26) |

## Tabela 4 — Outra abordagem ÷ TCCuBLAS (ordem ótima)

Mediana (1º–3º quartil); depois, em quantas sementes a TCCuBLAS foi mais rápida. Acima de 1, a TCCuBLAS é mais rápida.

| Caso | CuPy: cálculo | CuPy: total | NumPy multi_dot: total |
|---|---|---|---|
| n=3, 32–1024 | 1,01 (0,97–1,12); 16/30 | 1,04 (0,98–1,11); 22/30 | 0,98 (0,81–1,20); 14/30 |
| n=5, 32–1024 | 1,01 (1,00–1,53); 20/30 | 1,04 (0,98–1,18); 20/30 | 1,04 (0,92–1,30); 19/30 |
| n=8, 32–1024 | 1,29 (1,01–1,74); 24/30 | 1,09 (0,99–1,20); 21/30 | 1,04 (0,90–1,16); 18/30 |
| n=12, 32–1024 | 1,61 (1,01–2,36); 26/30 | 1,17 (0,97–1,30); 20/30 | 1,07 (1,00–1,17); 23/30 |
| n=8, 480–512 | 1,00 (1,00–1,00); 10/30 | 1,02 (1,02–1,02); 29/30 | 1,60 (1,56–1,66); 30/30 |
| n=8, 128–512 | 2,51 (2,09–2,96); 30/30 | 1,91 (1,66–2,03); 30/30 | 1,69 (1,55–1,76); 30/30 |
| n=8, 16–512 | 5,99 (4,71–6,53); 30/30 | 2,95 (2,41–3,23); 30/30 | 1,47 (1,39–1,58); 30/30 |
| n=8, 64–2048 | 1,00 (1,00–1,00); 12/30 | 1,00 (0,98–1,01); 9/30 | 1,19 (0,94–1,50); 21/30 |
| n=8, 3840–4096 | 1,00 (1,00–1,00); 19/30 | 1,00 (1,00–1,00); 29/30 | 2,32 (2,30–2,35); 30/30 |
| n=8, 1024–4096 | 1,00 (0,99–1,00); 7/30 | 1,01 (1,00–1,01); 25/30 | 2,17 (2,11–2,24); 30/30 |
| n=8, 128–4096 | 1,00 (1,00–1,01); 16/30 | 1,02 (1,00–1,03); 25/30 | 1,66 (1,49–1,87); 28/30 |
| n=8, 256–8192 | 1,00 (0,99–1,00); 17/30 | 1,02 (1,02–1,04); 29/30 | 1,93 (1,82–2,09); 30/30 |

## Tabela 5 — Etapas na GPU (ms, mediana)

| Caso | Abordagem | Host→GPU | Cálculo | GPU→host | Transferência ÷ cálculo |
|---|---|---|---|---|---|
| n=3, 32–1024 | CuPy, ordem ótima | 0,374 | 0,361 | 0,228 | 1,69 |
| n=3, 32–1024 | TCCuBLAS, ordem ótima | 0,382 | 0,380 | 0,171 | 1,67 |
| n=5, 32–1024 | CuPy, ordem ótima | 0,594 | 0,412 | 0,164 | 1,61 |
| n=5, 32–1024 | TCCuBLAS, ordem ótima | 0,571 | 0,352 | 0,156 | 2,02 |
| n=8, 32–1024 | CuPy, ordem ótima | 0,815 | 0,603 | 0,127 | 1,61 |
| n=8, 32–1024 | TCCuBLAS, ordem ótima | 0,828 | 0,386 | 0,121 | 2,47 |
| n=12, 32–1024 | CuPy, ordem ótima | 1,265 | 0,935 | 0,304 | 1,52 |
| n=12, 32–1024 | TCCuBLAS, ordem ótima | 1,242 | 0,561 | 0,296 | 2,66 |
| n=8, 480–512 | CuPy, ordem ótima | 0,711 | 1,178 | 0,158 | 0,74 |
| n=8, 480–512 | TCCuBLAS, ordem ótima | 0,653 | 1,179 | 0,151 | 0,68 |
| n=8, 128–512 | CuPy, ordem ótima | 0,481 | 0,660 | 0,083 | 0,86 |
| n=8, 128–512 | TCCuBLAS, ordem ótima | 0,271 | 0,261 | 0,075 | 1,35 |
| n=8, 16–512 | CuPy, ordem ótima | 0,460 | 0,647 | 0,063 | 0,82 |
| n=8, 16–512 | TCCuBLAS, ordem ótima | 0,185 | 0,108 | 0,048 | 2,19 |
| n=8, 64–2048 | CuPy, ordem ótima | 2,869 | 2,385 | 0,468 | 1,37 |
| n=8, 64–2048 | TCCuBLAS, ordem ótima | 2,863 | 2,384 | 0,460 | 1,32 |
| n=8, 3840–4096 | CuPy, ordem ótima | 42,200 | 488,724 | 7,735 | 0,10 |
| n=8, 3840–4096 | TCCuBLAS, ordem ótima | 40,469 | 488,645 | 7,758 | 0,10 |
| n=8, 1024–4096 | CuPy, ordem ótima | 16,907 | 73,009 | 2,988 | 0,31 |
| n=8, 1024–4096 | TCCuBLAS, ordem ótima | 16,004 | 73,230 | 2,764 | 0,29 |
| n=8, 128–4096 | CuPy, ordem ótima | 11,487 | 15,423 | 1,509 | 0,87 |
| n=8, 128–4096 | TCCuBLAS, ordem ótima | 10,518 | 16,197 | 1,497 | 0,83 |
| n=8, 256–8192 | CuPy, ordem ótima | 45,809 | 115,796 | 6,190 | 0,47 |
| n=8, 256–8192 | TCCuBLAS, ordem ótima | 40,607 | 116,853 | 5,772 | 0,43 |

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
| n=3, 32–1024 | 1,035 [1,008; 1,100]; 22/30 | 0,984 [0,894; 1,189]; 14/30 | 1,008 [0,991; 1,044]; 18/30 | 1,159 [0,886; 1,454]; 19/30 | 0,987 [0,825; 1,181]; 15/30 |
| n=5, 32–1024 | 1,039 [0,996; 1,120]; 20/30 | 1,043 [0,946; 1,282]; 19/30 | 1,236 [1,153; 1,467]; 29/30 | 2,241 [1,697; 2,868]; 27/30 | 0,874 [0,742; 1,005]; 10/30 |
| n=8, 32–1024 | 1,089 [1,014; 1,183]; 21/30 | 1,037 [0,968; 1,120]; 18/30 | 1,623 [1,387; 1,809]; 30/30 | 3,208 [2,898; 3,829]; 29/30 | 0,629 [0,547; 0,775]; 4/30 |
| n=12, 32–1024 | 1,167 [0,995; 1,249]; 20/30 | 1,067 [1,020; 1,114]; 23/30 | 1,826 [1,533; 1,942]; 28/30 | 3,839 [3,179; 4,243]; 28/30 | 0,586 [0,550; 0,737]; 1/30 |
| n=8, 480–512 | 1,017 [1,016; 1,018]; 29/30 | 1,597 [1,565; 1,646]; 30/30 | 1,004 [1,002; 1,006]; 27/30 | 1,624 [1,581; 1,752]; 30/30 | 1,593 [1,552; 1,643]; 30/30 |
| n=8, 128–512 | 1,910 [1,720; 1,999]; 30/30 | 1,691 [1,642; 1,759]; 30/30 | 1,202 [1,125; 1,297]; 29/30 | 2,188 [2,043; 2,299]; 30/30 | 1,407 [1,280; 1,499]; 29/30 |
| n=8, 16–512 | 2,954 [2,462; 3,130]; 30/30 | 1,471 [1,400; 1,525]; 30/30 | 1,350 [1,234; 1,433]; 29/30 | 2,479 [2,285; 2,747]; 30/30 | 1,137 [1,016; 1,251]; 22/30 |
| n=8, 64–2048 | 0,996 [0,976; 0,998]; 9/30 | 1,189 [1,008; 1,443]; 21/30 | 2,197 [1,755; 2,506]; 29/30 | 5,288 [4,331; 5,817]; 28/30 | 0,578 [0,397; 0,744]; 5/30 |
| n=8, 3840–4096 | 1,003 [1,002; 1,004]; 29/30 | 2,317 [2,298; 2,342]; 30/30 | 1,006 [1,000; 1,014]; 21/30 | 2,503 [2,476; 2,526]; 30/30 | 2,295 [2,283; 2,305]; 30/30 |
| n=8, 1024–4096 | 1,006 [1,005; 1,007]; 25/30 | 2,172 [2,120; 2,222]; 30/30 | 1,891 [1,625; 1,982]; 30/30 | 4,695 [3,956; 4,940]; 30/30 | 1,180 [1,072; 1,387]; 25/30 |
| n=8, 128–4096 | 1,020 [1,009; 1,026]; 25/30 | 1,662 [1,535; 1,821]; 28/30 | 3,082 [2,296; 3,671]; 28/30 | 7,917 [5,760; 9,198]; 29/30 | 0,569 [0,433; 0,878]; 5/30 |
| n=8, 256–8192 | 1,024 [1,016; 1,033]; 29/30 | 1,929 [1,870; 2,002]; 30/30 | 3,898 [2,359; 4,794]; 30/30 | 9,949 [5,681; 12,216]; 30/30 | 0,516 [0,371; 0,853]; 7/30 |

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
inicio_execucao=2026-11-30T13:50:09-03:00
fim_execucao=2026-11-30T14:57:30-03:00
sementes_nesta_execucao=1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30
sementes_concluidas=1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30
repeticoes_por_caso=10
aquecimento=min. 3 iteracoes e 0.2 s
semente_valores=42
tolerancia_erro_relativo=5e-05
resultados_incorretos=0
falhas=0
```
