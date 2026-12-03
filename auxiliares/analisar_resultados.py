"""
Resume os CSVs do benchmark (um por semente) em tabelas e graficos.

Uso:
    python analisar_resultados.py [pasta_dos_resultados]

Le resultados/benchmarks_semente_*.csv e grava em resultados/analise/:
    tabelas.md               tabelas prontas para consulta e para o texto
    resumo_abordagens.csv    mediana e quartis por caso e abordagem
    resumo_razoes.csv        ganhos e comparacoes, pareados por semente
    figura_1_comprimento.svg tempo total x numero de matrizes
    figura_2_tamanho.svg     tempo total x tamanho das matrizes
    figura_3_ganhos.svg      ganho da ordem otima x comprimento e x tamanho
    figura_4_heterogeneidade.svg
                             ganho da ordem otima x heterogeneidade, por dimensao
                             maxima

Todas as estatisticas sao ENTRE SEMENTES (mediana e quartis das instancias); cada
valor de uma semente ja e a mediana das repeticoes de tempo. As razoes sao
calculadas dentro de cada semente (mesmas matrizes) e so depois resumidas. Para
cada razao tambem e calculado um intervalo de confianca da mediana (ao menos 95%),
sem supor distribuicao: a Tabela 7 e as colunas ic_* de resumo_razoes.csv.

Usa somente a biblioteca padrao do Python.
"""

import csv
import glob
import math
import os
import statistics
import sys
from xml.sax.saxutils import escape

PASTA_TCC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

LIB = "biblioteca_desenvolvida"
LIB_ESQ = "biblioteca_esquerda_direita"
CUPY = "cupy_multidot"
NUMPY = "numpy_multidot"
SIMPLES = "encadeamento_simples"

# Cor = quem executa; linha cheia = ordem otima, tracejada = esquerda->direita.
AZUL, LARANJA, AGUA = "#2a78d6", "#eb6834", "#1baf7a"
ABORDAGENS = {
    SIMPLES: ("NumPy, esquerda→direita", AZUL, "circulo", True),
    NUMPY: ("NumPy, ordem ótima (multi_dot)", AZUL, "circulo", False),
    CUPY: ("CuPy, ordem ótima", AGUA, "triangulo", False),
    LIB_ESQ: ("TCCuBLAS, esquerda→direita", LARANJA, "quadrado", True),
    LIB: ("TCCuBLAS, ordem ótima", LARANJA, "quadrado", False),
}

COLUNAS_NECESSARIAS = {"semente", "caso_n", "dim_min", "dim_max", "abordagem", "posicao",
                       "gflops_total", "versao_codigo", "inicio_execucao", "gpu_limitacao"}

# Bits da NVML que indicam GPU abaixo do clock normal por calor ou energia:
# reducao por hardware (0x8), termica por software (0x20) e por hardware (0x40) e
# freio de energia (0x80). Limite de potencia por software (0x4) e contado a parte.
LIMITACAO_TERMICA = 0x8 | 0x20 | 0x40 | 0x80
LIMITE_DE_POTENCIA = 0x4

CONFIANCA = 0.95   # cobertura minima do intervalo de confianca da mediana


# ---------------------------------------------------------------------------
# Leitura
# ---------------------------------------------------------------------------
def numero(texto):
    return float(texto.replace(",", ".")) if texto not in ("", None) else None


def ler(pasta):
    """dados[(n, dmin, dmax)][semente][abordagem] = linha do CSV."""
    arquivos = sorted(glob.glob(os.path.join(pasta, "benchmarks_semente_*.csv")))
    if not arquivos:
        sys.exit(f"nenhum benchmarks_semente_*.csv em {pasta}")
    dados, incorretas, total = {}, [], 0
    for caminho in arquivos:
        with open(caminho, encoding="utf-8", newline="") as f:
            leitor = csv.DictReader(f, delimiter=";")
            faltam = COLUNAS_NECESSARIAS - set(leitor.fieldnames or ())
            if faltam:
                sys.exit(f"{os.path.basename(caminho)}: formato antigo (faltam "
                         f"{sorted(faltam)}). Rode run_benchmarks.py novamente.")
            for linha in leitor:
                total += 1
                caso = tuple(int(linha[c]) for c in ("caso_n", "dim_min", "dim_max"))
                semente = int(linha["semente"])
                dados.setdefault(caso, {}).setdefault(semente, {})[linha["abordagem"]] = linha
                if linha["correto"] != "True":
                    incorretas.append((os.path.basename(caminho), caso, linha["abordagem"]))
    return dados, len(arquivos), total, incorretas


def medicoes_com_clock_baixo(linhas):
    """
    Medicoes de GPU terminadas com clock de memoria abaixo de 95% ou de
    processamento abaixo de 70% do maior valor visto: a GPU ficou em um estado de
    economia de energia, e o tempo nao representa o desempenho normal.
    """
    def valor(linha, coluna):
        return numero(linha.get(coluna, ""))

    limites = {}
    for coluna, fracao in (("gpu_clock_mem_fim_mhz", 0.95), ("gpu_clock_sm_fim_mhz", 0.70)):
        vistos = [valor(l, coluna) for l in linhas if l.get(coluna)]
        if vistos:
            limites[coluna] = fracao * max(vistos)
    return [l for l in linhas
            if any(l.get(c) and valor(l, c) < minimo for c, minimo in limites.items())]


def medicoes_ausentes(dados, casos, sementes):
    """Textos "caso, abordagem (sementes)" das combinacoes sem medicao."""
    presentes = [a for a in ABORDAGENS
                 if any(a in linhas for c in casos for linhas in dados[c].values())]
    ausentes = []
    for c in casos:
        for a in presentes:
            faltam = [s for s in sementes if a not in dados[c].get(s, {})]
            if faltam:
                ausentes.append(f"{nome_caso(c)}, {ABORDAGENS[a][0]} (sementes "
                                f"{', '.join(map(str, faltam))})")
    return ausentes


def condicoes_da_coleta(dados, casos):
    """Texto sobre versao do codigo, execucoes e estado da GPU; avisa sobre misturas."""
    linhas = [l for c in casos for s in dados[c].values() for l in s.values()]
    versoes = sorted({l["versao_codigo"] for l in linhas})
    execucoes = sorted({l["inicio_execucao"] for l in linhas})
    texto = f"- Versão do código: {', '.join(versoes)}.\n"
    if len(versoes) > 1:
        texto += ("- **Atenção:** há resultados de VERSÕES DIFERENTES do código na mesma "
                  "pasta; não os compare.\n")
    texto += f"- Execuções: {len(execucoes)} (início: {', '.join(execucoes)}).\n"

    gpu = [l for l in linhas if l["abordagem"] in (CUPY, LIB, LIB_ESQ)]
    temperaturas = [numero(l[c]) for l in gpu
                    for c in ("gpu_temp_ini_c", "gpu_temp_fim_c") if l.get(c)]
    clocks = [numero(l["gpu_clock_sm_fim_mhz"]) for l in gpu if l.get("gpu_clock_sm_fim_mhz")]
    if temperaturas:
        texto += (f"- GPU nas abordagens de GPU: {min(temperaturas):.0f} a "
                  f"{max(temperaturas):.0f} °C")
        if clocks:
            texto += (f"; clock de processamento ao fim das repetições: mediana "
                      f"{statistics.median(clocks):.0f} MHz ({min(clocks):.0f}–"
                      f"{max(clocks):.0f})")
        texto += ".\n"
    motivos = [int(l["gpu_limitacao"], 16) for l in gpu if l["gpu_limitacao"]]
    if motivos:
        texto += (f"- Medições de GPU com limitação térmica ou de hardware: "
                  f"{sum(bool(m & LIMITACAO_TERMICA) for m in motivos)}/{len(motivos)}; "
                  f"com limite de potência: "
                  f"{sum(bool(m & LIMITE_DE_POTENCIA) for m in motivos)}/{len(motivos)}.\n")
    else:
        texto += "- Estado da GPU não disponível (NVML).\n"
    baixas = medicoes_com_clock_baixo(gpu)
    if clocks:
        texto += f"- Medições de GPU com clock baixo: {len(baixas)}/{len(gpu)}"
        if baixas:
            itens = [f"semente {l['semente']}, n={l['caso_n']} {l['dim_min']}–{l['dim_max']}, "
                     f"{ABORDAGENS[l['abordagem']][0]} ({l['gpu_clock_sm_fim_mhz']} MHz)"
                     for l in baixas[:10]]
            texto += " — " + "; ".join(itens) + (" …" if len(baixas) > 10 else "")
        texto += ".\n"
    return texto


# ---------------------------------------------------------------------------
# Estatistica
# ---------------------------------------------------------------------------
def resumo(valores):
    """(mediana, 1o quartil, 3o quartil) ou None se nao houver valores."""
    valores = [v for v in valores if v is not None]
    if not valores:
        return None
    if len(valores) == 1:
        return valores[0], valores[0], valores[0]
    q = statistics.quantiles(valores, n=4, method="inclusive")
    return statistics.median(valores), q[0], q[2]


def intervalo_mediana(valores, confianca=CONFIANCA):
    """
    Intervalo de confianca da mediana sem supor distribuicao: (limite inferior,
    limite superior, cobertura), ou None se houver poucos valores para atingir
    `confianca` (menos de 6, com 95%).

    Os limites sao o k-esimo menor e o k-esimo maior valor, com o maior k cuja
    cobertura, 1 - 2*P(B <= k-1) com B ~ binomial(n, 1/2), ainda alcanca
    `confianca`. Com 30 valores: o 10o e o 21o, cobertura de 95,7%.
    """
    ordenados = sorted(v for v in valores if v is not None)
    n = len(ordenados)
    intervalo = None
    cauda = 0.0     # P(B <= k-1)
    for k in range(1, n // 2 + 1):
        cauda += math.comb(n, k - 1) / 2 ** n
        cobertura = 1 - 2 * cauda
        if cobertura < confianca:
            break
        intervalo = (ordenados[k - 1], ordenados[n - k], cobertura)
    return intervalo


def serie(dados, caso, abordagem, campo, fator=1.0):
    saida = []
    for semente in sorted(dados[caso]):
        linha = dados[caso][semente].get(abordagem)
        if linha is not None:
            v = numero(linha[campo])
            saida.append(None if v is None else v * fator)
    return saida


def razoes(dados, caso, numerador, denominador, campo):
    """
    Razao numerador/denominador por semente. Sementes em que um dos dois valores
    esta vazio ou o denominador e 0 ficam de fora (e sao avisadas), em vez de
    interromper a analise.
    """
    saida, puladas = [], []
    for semente in sorted(dados[caso]):
        linhas = dados[caso][semente]
        if numerador in linhas and denominador in linhas:
            num = numero(linhas[numerador][campo])
            den = numero(linhas[denominador][campo])
            if num is None or den is None or den == 0:
                puladas.append(semente)
                continue
            saida.append(num / den)
    if puladas:
        print(f"[aviso] {nome_caso(caso)}, {campo} de {numerador}/{denominador}: "
              f"sementes {', '.join(map(str, puladas))} sem valor valido, fora da razao")
    return saida


def ganhos_algoritmicos(dados, caso):
    return [numero(next(iter(dados[caso][s].values()))["ganho_algoritmico"])
            for s in sorted(dados[caso])]


# nome da comparacao -> (numerador, denominador, campo). Razao > 1 significa que o
# denominador (a TCCuBLAS, com ordem otima salvo em "..._tccublas_esq_...") foi
# mais rapido.
COMPARACOES = {
    "ganho_calculo_ordem_otima": (LIB_ESQ, LIB, "calculo_s"),
    "ganho_total_ordem_otima": (LIB_ESQ, LIB, "total_mediana_s"),
    "cupy_sobre_tccublas_calculo": (CUPY, LIB, "calculo_s"),
    "cupy_sobre_tccublas_total": (CUPY, LIB, "total_mediana_s"),
    "numpy_multidot_sobre_tccublas_total": (NUMPY, LIB, "total_mediana_s"),
    "numpy_simples_sobre_tccublas_total": (SIMPLES, LIB, "total_mediana_s"),
    "numpy_multidot_sobre_tccublas_esq_total": (NUMPY, LIB_ESQ, "total_mediana_s"),
}


# ---------------------------------------------------------------------------
# Tabelas
# ---------------------------------------------------------------------------
def br(valor, casas=2):
    return "—" if valor is None else f"{valor:.{casas}f}".replace(".", ",")


def casas_para(valor):
    return 2 if valor < 10 else 1 if valor < 100 else 0


def nome_caso(caso):
    n, dmin, dmax = caso
    return f"n={n}, {dmin}–{dmax}"


def tabela(cabecalho, linhas):
    saida = ["| " + " | ".join(cabecalho) + " |",
             "|" + "---|" * len(cabecalho)]
    saida += ["| " + " | ".join(l) + " |" for l in linhas]
    return "\n".join(saida) + "\n"


def mediana_e_quartis(r):
    if r is None:
        return "—"
    return f"{br(r[0])} ({br(r[1])}–{br(r[2])})"


def escrever_tabelas(dados, casos, caminho, cabecalho_info, ambiente):
    partes = ["# Resultados do benchmark\n", cabecalho_info,
              "Valores entre sementes. Cada semente é uma instância (dimensões "
              "diferentes) e já traz a mediana das repetições de tempo.\n"]
    presentes = [a for a in ABORDAGENS
                 if any(a in linhas for c in casos for linhas in dados[c].values())]

    for titulo, campo, fator in (
            ("Tabela 1 — Tempo total ponta a ponta (ms), mediana", "total_mediana_s", 1e3),
            ("Tabela 2 — GFLOP/s sobre o tempo total, mediana", "gflops_total", 1.0)):
        linhas = []
        for c in casos:
            valores = [resumo(serie(dados, c, a, campo, fator)) for a in presentes]
            linhas.append([nome_caso(c)] + [
                "—" if v is None else br(v[0], casas_para(v[0])) for v in valores])
        partes.append(f"## {titulo}\n")
        if campo == "gflops_total":
            partes.append("A ordem esquerda→direita executa mais operações: um GFLOP/s maior "
                          "nela não significa menor tempo. Compare GFLOP/s só entre abordagens "
                          "com a mesma ordem.\n")
        partes.append(tabela(["Caso"] + [ABORDAGENS[a][0] for a in presentes], linhas))

    linhas = []
    for c in casos:
        linhas.append([
            nome_caso(c),
            mediana_e_quartis(resumo(ganhos_algoritmicos(dados, c))),
            mediana_e_quartis(resumo(razoes(dados, c, *COMPARACOES["ganho_calculo_ordem_otima"]))),
            mediana_e_quartis(resumo(razoes(dados, c, *COMPARACOES["ganho_total_ordem_otima"]))),
        ])
    partes += ["## Tabela 3 — Ganho da ordem ótima sobre a esquerda→direita (vezes)\n",
               "Mediana (1º–3º quartil). Multiplicações: contagem teórica; cálculo e total: "
               "tempos medidos na TCCuBLAS.\n",
               tabela(["Caso", "Multiplicações", "Tempo de cálculo", "Tempo total"], linhas)]

    linhas = []
    for c in casos:
        celulas = [nome_caso(c)]
        for chave in ("cupy_sobre_tccublas_calculo", "cupy_sobre_tccublas_total",
                      "numpy_multidot_sobre_tccublas_total"):
            r = razoes(dados, c, *COMPARACOES[chave])
            celulas.append("—" if not r else
                           f"{mediana_e_quartis(resumo(r))}; {sum(x > 1 for x in r)}/{len(r)}")
        linhas.append(celulas)
    partes += ["## Tabela 4 — Outra abordagem ÷ TCCuBLAS (ordem ótima)\n",
               "Mediana (1º–3º quartil); depois, em quantas sementes a TCCuBLAS foi mais "
               "rápida. Acima de 1, a TCCuBLAS é mais rápida.\n",
               tabela(["Caso", "CuPy: cálculo", "CuPy: total", "NumPy multi_dot: total"], linhas)]

    linhas = []
    for c in casos:
        for a in (CUPY, LIB):
            if a not in presentes:
                continue
            etapas = [resumo(serie(dados, c, a, campo, 1e3))
                      for campo in ("h2d_s", "calculo_s", "d2h_s")]
            proporcao = resumo(serie(dados, c, a, "razao_transf_calculo"))
            if all(e is None for e in etapas):      # sem nenhuma medicao no caso
                continue
            linhas.append([nome_caso(c), ABORDAGENS[a][0]]
                          + [br(None if e is None else e[0], 3) for e in etapas]
                          + [br(None if proporcao is None else proporcao[0])])
    partes += ["## Tabela 5 — Etapas na GPU (ms, mediana)\n",
               tabela(["Caso", "Abordagem", "Host→GPU", "Cálculo", "GPU→host",
                       "Transferência ÷ cálculo"], linhas)]

    linhas = []
    for a in presentes:
        erros = [v for c in casos for v in serie(dados, c, a, "erro_rel_max")]
        linhas.append([ABORDAGENS[a][0], f"{max(erros):.2e}".replace(".", ",")])
    partes += ["## Tabela 6 — Maior erro relativo contra a referência em float64\n",
               tabela(["Abordagem", "Erro relativo máximo"], linhas)]

    linhas = []
    for c in casos:
        celulas = [nome_caso(c)]
        for chave in ("cupy_sobre_tccublas_total", "numpy_multidot_sobre_tccublas_total",
                      "ganho_total_ordem_otima", "numpy_simples_sobre_tccublas_total",
                      "numpy_multidot_sobre_tccublas_esq_total"):
            r = razoes(dados, c, *COMPARACOES[chave])
            if not r:
                celulas.append("—")
                continue
            ic = intervalo_mediana(r)
            limites = "—" if ic is None else f"{br(ic[0], 3)}; {br(ic[1], 3)}"
            celulas.append(f"{br(statistics.median(r), 3)} [{limites}]; "
                           f"{sum(x > 1 for x in r)}/{len(r)}")
        linhas.append(celulas)
    partes += ["## Tabela 7 — Intervalo de confiança da mediana das razões (tempo total)\n",
               "Cada coluna é a razão A ÷ B entre os tempos. Mediana [limite inferior; limite "
               "superior]; depois, em quantas sementes B foi mais rápida. Acima de 1, B é mais "
               "rápida. O intervalo não supõe distribuição: são dois dos valores ordenados das "
               "sementes, com cobertura de ao menos 95% (com 30 sementes, o 10º e o 21º: "
               "95,7%).\n",
               tabela(["Caso", "CuPy ÷ TCCuBLAS ótima",
                       "NumPy multi_dot ÷ TCCuBLAS ótima",
                       "TCCuBLAS esquerda→direita ÷ ótima",
                       "NumPy esquerda→direita ÷ TCCuBLAS ótima",
                       "NumPy multi_dot ÷ TCCuBLAS esquerda→direita"], linhas)]

    if ambiente:
        partes += ["## Ambiente\n", "```\n" + ambiente.strip() + "\n```\n"]
    with open(caminho, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(partes))


def escrever_csv(caminho, campos, linhas):
    with open(caminho, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(campos)
        for linha in linhas:
            w.writerow([repr(v).replace(".", ",") if isinstance(v, float) else v
                        for v in linha])


def escrever_resumos(dados, casos, pasta):
    linhas = []
    for c in casos:
        for a in ABORDAGENS:
            for campo in ("total_mediana_s", "h2d_s", "calculo_s", "d2h_s",
                          "gflops", "gflops_total"):
                valores = serie(dados, c, a, campo)
                r = resumo(valores)
                if r is not None:
                    linhas.append([*c, a, campo, len(valores), *r])
    escrever_csv(os.path.join(pasta, "resumo_abordagens.csv"),
                 ["caso_n", "dim_min", "dim_max", "abordagem", "metrica", "sementes",
                  "mediana", "quartil_1", "quartil_3"], linhas)

    linhas = []
    for c in casos:
        grupos = [("ganho_multiplicacoes", ganhos_algoritmicos(dados, c))]
        grupos += [(nome, razoes(dados, c, *args)) for nome, args in COMPARACOES.items()]
        for nome, valores in grupos:
            if valores:
                ic = intervalo_mediana(valores) or ("", "", "")
                linhas.append([*c, nome, len(valores), *resumo(valores),
                               min(valores), max(valores), sum(v > 1 for v in valores),
                               *ic])
    escrever_csv(os.path.join(pasta, "resumo_razoes.csv"),
                 ["caso_n", "dim_min", "dim_max", "razao", "sementes", "mediana",
                  "quartil_1", "quartil_3", "minimo", "maximo", "sementes_acima_de_1",
                  "ic_inferior", "ic_superior", "ic_cobertura"], linhas)


# ---------------------------------------------------------------------------
# Graficos (SVG)
# ---------------------------------------------------------------------------
TINTA, TINTA_2, GRADE, EIXO = "#0b0b0b", "#52514e", "#e6e5e0", "#8a8983"
FUNDO = "#ffffff"


def marcador(forma, x, y, cor, vazado, titulo):
    preenchimento = FUNDO if vazado else cor
    estilo = f'fill="{preenchimento}" stroke="{cor}" stroke-width="2"'
    t = f"<title>{escape(titulo)}</title>"
    if forma == "circulo":
        return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" {estilo}>{t}</circle>'
    if forma == "quadrado":
        return (f'<rect x="{x - 4.2:.1f}" y="{y - 4.2:.1f}" width="8.4" height="8.4" '
                f'{estilo}>{t}</rect>')
    pontos = f"{x:.1f},{y - 5.5:.1f} {x + 5.2:.1f},{y + 3.8:.1f} {x - 5.2:.1f},{y + 3.8:.1f}"
    return f'<polygon points="{pontos}" {estilo}>{t}</polygon>'


def texto(x, y, conteudo, ancora="middle", cor=TINTA_2, tamanho=12, extra=""):
    return (f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{ancora}" fill="{cor}" '
            f'font-size="{tamanho}" {extra}>{escape(conteudo)}</text>')


def marcas_log(minimo, maximo):
    marcas = [m * 10 ** e for e in range(-3, 6) for m in (1, 2, 5)]
    abaixo = max([m for m in marcas if m <= minimo], default=marcas[0])
    acima = min([m for m in marcas if m >= maximo], default=marcas[-1])
    return [m for m in marcas if abaixo <= m <= acima]


def marcas_lineares(maximo):
    bruto = maximo / 5
    base = 10 ** math.floor(math.log10(bruto))
    passo = next(m * base for m in (1, 2, 2.5, 5, 10) if m * base >= bruto)
    return [i * passo for i in range(int(math.ceil(maximo / passo)) + 1)]


def rotulo_numero(v):
    return (f"{v:g}").replace(".", ",")


def grafico(caminho, categorias, series, titulo_y, titulo_x, log, linhas_ligadas,
            referencia=None, descricao="", grupos=None):
    """
    categorias: lista de rotulos (cada um: lista de linhas de texto).
    series: lista de (nome, cor, forma, tracejada, [resumo ou None por categoria]).
    grupos: lista opcional de (titulo, numero de categorias), na ordem das
    categorias; cada grupo recebe um titulo e e separado do anterior por um traco.
    Cada ponto e a mediana; a haste vai do 1o ao 3o quartil.
    """
    largura, altura = 760, 460
    esq, dir_, topo, base = 72, 20, 92, 70
    w, h = largura - esq - dir_, altura - topo - base

    extremos = [v for s in series for r in s[4] if r is not None for v in r[1:]]
    extremos += [r[0] for s in series for r in s[4] if r is not None]
    if referencia is not None:
        extremos.append(referencia)
    if log:
        marcas = marcas_log(min(extremos), max(extremos))
        lo, hi = math.log10(marcas[0]), math.log10(marcas[-1])

        def py(v):
            return topo + h - (math.log10(v) - lo) / (hi - lo) * h
    else:
        marcas = marcas_lineares(max(extremos))

        def py(v):
            return topo + h - v / marcas[-1] * h

    passo_x = w / len(categorias)
    desvio = min(9.0, passo_x * 0.7 / max(1, len(series)))

    def px(i, j):
        return esq + passo_x * (i + 0.5) + (j - (len(series) - 1) / 2) * desvio

    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{largura}" height="{altura}" '
         f'viewBox="0 0 {largura} {altura}" font-family="Arial, Helvetica, sans-serif" '
         f'role="img">',
         f"<desc>{escape(descricao)}</desc>",
         f'<rect width="{largura}" height="{altura}" fill="{FUNDO}"/>']

    for m in marcas:
        y = py(m)
        s.append(f'<line x1="{esq}" x2="{esq + w}" y1="{y:.1f}" y2="{y:.1f}" '
                 f'stroke="{GRADE}" stroke-width="1"/>')
        s.append(texto(esq - 8, y + 4, rotulo_numero(m), "end"))
    s.append(f'<line x1="{esq}" x2="{esq + w}" y1="{topo + h}" y2="{topo + h}" '
             f'stroke="{EIXO}" stroke-width="1"/>')
    if referencia is not None:
        y = py(referencia)
        s.append(f'<line x1="{esq}" x2="{esq + w}" y1="{y:.1f}" y2="{y:.1f}" '
                 f'stroke="{EIXO}" stroke-width="1.5" stroke-dasharray="2 3"/>')

    inicio = 0
    for titulo, quantidade in grupos or ():
        if inicio:
            x = esq + passo_x * inicio
            s.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{topo - 26}" y2="{topo + h}" '
                     f'stroke="{EIXO}" stroke-width="1"/>')
        s.append(texto(esq + passo_x * (inicio + quantidade / 2), topo - 14, titulo,
                       "middle", TINTA, 13))
        inicio += quantidade

    for i, linhas_rotulo in enumerate(categorias):
        for k, parte in enumerate(linhas_rotulo):
            s.append(texto(esq + passo_x * (i + 0.5), topo + h + 18 + 15 * k, parte))

    for j, (nome, cor, forma, tracejada, pontos) in enumerate(series):
        if linhas_ligadas:
            caminho_linha = " ".join(f"{px(i, j):.1f},{py(r[0]):.1f}"
                                     for i, r in enumerate(pontos) if r is not None)
            traco = ' stroke-dasharray="7 4"' if tracejada else ""
            s.append(f'<polyline points="{caminho_linha}" fill="none" stroke="{cor}" '
                     f'stroke-width="2"{traco}/>')
        for i, r in enumerate(pontos):
            if r is None:
                continue
            x = px(i, j)
            s.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{py(r[1]):.1f}" '
                     f'y2="{py(r[2]):.1f}" stroke="{cor}" stroke-width="1.5" opacity="0.65"/>')
            dica = (f"{nome} | {' '.join(categorias[i])}: mediana {br(r[0])}, "
                    f"quartis {br(r[1])} a {br(r[2])}")
            s.append(marcador(forma, x, py(r[0]), cor, tracejada, dica))

    # legenda (duas ou tres colunas acima do grafico)
    colunas = 3 if len(series) <= 3 else 2
    for j, (nome, cor, forma, tracejada, _) in enumerate(series):
        x = esq + (j % colunas) * (w / colunas)
        y = 18 + 22 * (j // colunas)
        if linhas_ligadas:
            traco = ' stroke-dasharray="7 4"' if tracejada else ""
            s.append(f'<line x1="{x:.1f}" x2="{x + 34:.1f}" y1="{y}" y2="{y}" '
                     f'stroke="{cor}" stroke-width="2"{traco}/>')
        s.append(marcador(forma, x + 17, y, cor, tracejada, nome))
        s.append(texto(x + 42, y + 4, nome, "start", TINTA))

    s.append(texto(18, topo + h / 2, titulo_y, "middle", TINTA, 13,
                   f'transform="rotate(-90 18 {topo + h / 2:.1f})"'))
    s.append(texto(esq + w / 2, altura - 12, titulo_x, "middle", TINTA, 13))
    s.append("</svg>")
    with open(caminho, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(s) + "\n")


def figura_tempo(dados, casos_do_eixo, rotulos, caminho, titulo_x, log):
    series = []
    for a, (nome, cor, forma, tracejada) in ABORDAGENS.items():
        pontos = [resumo(serie(dados, c, a, "total_mediana_s", 1e3)) for c in casos_do_eixo]
        if any(p is not None for p in pontos):
            series.append((nome, cor, forma, tracejada, pontos))
    grafico(caminho, rotulos, series,
            "Tempo total (ms)" + (", escala logarítmica" if log else ""), titulo_x, log, True,
            descricao="Tempo total por abordagem: mediana e quartis entre sementes.")


def figura_ganhos(dados, grupos, rotulo, caminho, titulo_x):
    """Ganho teorico, de calculo e total; grupos: lista de (titulo, casos)."""
    casos = [c for _, do_grupo in grupos for c in do_grupo]
    series = []
    for nome, cor, forma, valores in (
            ("Multiplicações (teórico)", AZUL, "circulo",
             [ganhos_algoritmicos(dados, c) for c in casos]),
            ("Tempo de cálculo", LARANJA, "quadrado",
             [razoes(dados, c, *COMPARACOES["ganho_calculo_ordem_otima"]) for c in casos]),
            ("Tempo total", AGUA, "triangulo",
             [razoes(dados, c, *COMPARACOES["ganho_total_ordem_otima"]) for c in casos])):
        pontos = [resumo(v) for v in valores]
        if any(p is not None for p in pontos):
            series.append((nome, cor, forma, False, pontos))
    grafico(caminho, [rotulo(c) for c in casos], series,
            "Esquerda→direita ÷ ordem ótima (vezes)", titulo_x, True, False, referencia=1.0,
            descricao="Ganho da ordem ótima na TCCuBLAS: mediana e quartis entre sementes.",
            grupos=[(titulo, len(do_grupo)) for titulo, do_grupo in grupos])


def gerar_figuras(dados, casos, pasta):
    comprimento = sorted(c for c in casos if c[1:] == (32, 1024))
    tamanho = sorted((c for c in casos if c[0] == 8 and c[2] == 32 * c[1]),
                     key=lambda c: c[2])
    # Heterogeneidade: um grupo por dimensao maxima com mais de um caso (n = 8), da
    # quase homogenea para a mais heterogenea.
    heterogeneidade = []
    for maxima in sorted({c[2] for c in casos if c[0] == 8}):
        do_grupo = sorted((c for c in casos if c[0] == 8 and c[2] == maxima),
                          key=lambda c: c[1], reverse=True)
        if len(do_grupo) > 1:
            heterogeneidade.append((f"Dimensão máxima {maxima} (n=8)", do_grupo))

    if len(comprimento) > 1:
        figura_tempo(dados, comprimento, [[str(c[0])] for c in comprimento],
                     os.path.join(pasta, "figura_1_comprimento.svg"),
                     "Número de matrizes na cadeia (dimensões 32–1024)", False)

    if len(tamanho) > 1:
        figura_tempo(dados, tamanho, [[f"{c[1]}–{c[2]}"] for c in tamanho],
                     os.path.join(pasta, "figura_2_tamanho.svg"),
                     "Faixa das dimensões (8 matrizes, máxima = 32 × mínima)", True)

    grupos = [(titulo, do_grupo) for titulo, do_grupo in
              (("Comprimento (32–1024)", comprimento), ("Tamanho (n=8)", tamanho))
              if len(do_grupo) > 1]
    if grupos:
        figura_ganhos(dados, grupos,
                      lambda c: [f"n={c[0]}" if c[1:] == (32, 1024) else "n=8",
                                 f"{c[1]}–{c[2]}"],
                      os.path.join(pasta, "figura_3_ganhos.svg"),
                      "Número de matrizes e faixa das dimensões")

    if heterogeneidade:
        figura_ganhos(dados, heterogeneidade,
                      lambda c: [f"{c[1]}–{c[2]}", f"máx./mín. {rotulo_numero(round(c[2] / c[1], 2))}"],
                      os.path.join(pasta, "figura_4_heterogeneidade.svg"),
                      "Faixa das dimensões, da quase homogênea à mais heterogênea")


# ---------------------------------------------------------------------------
def main():
    pasta = sys.argv[1] if len(sys.argv) > 1 else os.path.join(PASTA_TCC, "resultados")
    dados, n_arquivos, n_linhas, incorretas = ler(pasta)
    casos = list(dados)                      # na ordem em que aparecem nos CSVs
    saida = os.path.join(pasta, "analise")
    os.makedirs(saida, exist_ok=True)

    if not casos:
        sys.exit(f"nenhuma medicao nos CSVs de {pasta} (veja as falhas no ambiente.txt)")

    sementes = sorted({s for c in casos for s in dados[c]})
    ausentes = medicoes_ausentes(dados, casos, sementes)
    info = (f"- Arquivos: {n_arquivos}; sementes: {len(sementes)}; casos: {len(casos)}; "
            f"linhas: {n_linhas}.\n"
            f"- Linhas com `correto=False`: {len(incorretas)}.\n")
    if ausentes:
        info += (f"- **Atenção:** {len(ausentes)} combinações de caso e abordagem sem "
                 "todas as sementes (veja as falhas no `ambiente.txt`): "
                 + "; ".join(ausentes[:10]) + (" …" if len(ausentes) > 10 else "") + ".\n")

    info += condicoes_da_coleta(dados, casos)

    ambiente = ""
    caminho_ambiente = os.path.join(pasta, "ambiente.txt")
    if os.path.exists(caminho_ambiente):
        with open(caminho_ambiente, encoding="utf-8", errors="replace") as f:
            ambiente = f.read()

    escrever_tabelas(dados, casos, os.path.join(saida, "tabelas.md"), info, ambiente)
    escrever_resumos(dados, casos, saida)
    gerar_figuras(dados, casos, saida)

    print(info.replace("`", "").replace("**", ""), end="")
    print(f"Tabelas e figuras gravadas em {saida}")
    return 1 if incorretas else 0


if __name__ == "__main__":
    sys.exit(main())
