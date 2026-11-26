# NSGA-II para otimização de dietas: PHDI × aceitabilidade cultural

Implementação própria, em Python, do algoritmo evolutivo multiobjetivo **NSGA-II**, aplicada à geração de dietas que equilibram **qualidade nutricional e sustentabilidade**, medida pelo PHDI, e **aceitabilidade cultural**, medida pela proximidade com o consumo alimentar brasileiro. Projeto de iniciação científica na UFSJ, iniciado em setembro de 2025.

## O problema

Uma dieta com PHDI alto tende a se afastar do que a população de fato come, e uma dieta muito parecida com o consumo real tende a ter PHDI baixo. Como os dois objetivos são conflitantes, o resultado não é uma única dieta, e sim uma **frente de Pareto**: um conjunto de dietas em que nenhuma é melhor que outra nos dois objetivos ao mesmo tempo.

### PHDI

O *Planetary Health Diet Index* (Cacau et al., 2021) mede a adesão à dieta de referência da Comissão EAT-Lancet. Ele soma até **150 pontos** em 16 componentes, calculados sobre o percentual de calorias de cada grupo alimentar:

| Tipo | Componentes | Pontuação máxima |
|---|---|---|
| Adequação | Nozes e amendoim, leguminosas, frutas, vegetais, cereais integrais | 10 cada |
| Ótimo | Ovos, peixes e frutos do mar, tubérculos e batatas, laticínios, óleos vegetais | 10 cada |
| Razão | Vegetais verde-escuros (DGV) e vermelho-alaranjados (REV), em relação ao total de vegetais | 5 cada |
| Moderação | Carne vermelha, frango e substitutos, gorduras animais, açúcar adicionado | 10 cada |

### Aceitabilidade cultural

Para cada grupo, o percentual calórico da dieta é comparado com a distribuição do consumo nacional:

- pontuação máxima entre os percentis **p25 e p75**;
- zero fora do intervalo **[p10, p90]**;
- variação linear entre p10 e p25 e entre p75 e p90.

Nos grupos de adequação, o p25 é elevado até a média de consumo quando ela é maior. Nos de moderação, o p75 é reduzido até a média quando ela é menor. O máximo é 10 por grupo, e 5 para DGV e REV, num total teórico de **160 pontos**.

## Modelagem

- **Variáveis de decisão:** 17 genes, cada um com as kcal/dia de um grupo alimentar. São os 16 componentes do PHDI mais os cereais refinados, que entram em calorias, custo e aceitabilidade, mas não no PHDI.
- **Grupos fixos:** 5 grupos têm valor fixo em percentual do alvo calórico (nozes 11,6%, cereais integrais 0,8%, peixes 1,27%, DGV 0,11% e cereais refinados 30%), definidos com a equipe de nutrição do projeto. Os outros 12 genes são livres.
- **Limites:** cada gene livre fica entre o p10 e o p90 do consumo nacional. DGV e REV são subconjuntos dos vegetais, então a dieta também precisa respeitar DGV + REV ≤ vegetais. Os limites são impostos pelos operadores e por um reparo antes de cada avaliação.
- **Calorias e custo:** em vez de restrições rígidas, uma penalização multiplicativa
  `P = max(1 − |K − K_alvo| / K_alvo, 0) × max(1 − |C − C_alvo| / C_alvo, 0)`,
  em que os alvos são o consumo calórico e o custo médios nacionais, tirados do banco.
- **Objetivos (maximizar):** `fo_phdi = PHDI × P` e `fo_aceitabilidade = aceitabilidade × P`.

## Algoritmo

O NSGA-II foi implementado do zero, sem bibliotecas de otimização:

- ordenação por não dominância (*non-dominated sorting*);
- distância de aglomeração (*crowding distance*) para manter a diversidade da frente;
- seleção elitista da próxima geração entre pais e filhos;
- cruzamento **SBX** (*Simulated Binary Crossover*) e **mutação polinomial**, com os índices de distribuição ηc e ηm configuráveis.

## Dados

- `banco_INA_estratificado_ag.csv`: banco de consumo alimentar da população brasileira, derivado do Inquérito Nacional de Alimentação (INA), com uma linha por UF e faixa de renda per capita e uma linha de média nacional. Para cada grupo, traz o consumo médio, percentis (p10, p20, p25, p75, p80 e p90) em kcal e o custo. O código usa **só a linha nacional**.
- `banco_antigo.csv`: versão anterior do banco, substituída em novembro de 2026. Não é lida pelo código atual.

## Experimentos

O `testeFatorial.py` roda experimentos fatoriais, com 30 seeds por configuração, para escolher os parâmetros do algoritmo:

| Run | Fatores e níveis | Parâmetros fixos | Seeds |
|---|---|---|---|
| 1 | N {100, 300} × G {200, 500} × C {0,7; 1,0} × M {0,1; 0,3} | ηc = 20, ηm = 20 | 0–29 |
| 2 | ηc {2, 5, 10, 20, 40} × ηm {5, 10, 20, 35, 65} | N = 300, G = 500, C = 1,0, M = 0,3 | 0–29 |
| 3 | M {0,1; 0,3; 0,6} × ηc {10, 40} × ηm {20, 35, 65, 120} | N = 300, G = 500, C = 1,0 | 30–59 |
| 3b | G {500, 1000} × ηm {65, 120, 200} | N = 300, C = 1,0, M = 0,3, ηc = 10 | 30–59 |

N = tamanho da população, G = gerações, C = chance de cruzamento, M = chance de mutação. Há ainda uma run `teste`, com 12 execuções pequenas, só para verificar a infraestrutura.

O orquestrador grava cada execução numa pasta própria e só a considera concluída quando termina. Se o processo for interrompido, basta rodar o mesmo comando de novo para continuar de onde parou. As execuções são ordenadas por seed, para que uma interrupção deixe seeds inteiras completas. Ao final, ele consolida tudo em `pareto_final.csv`, `evolucao_agregada.csv`, `pareto_snapshots.csv` e `execucoes.csv`, além de um relatório de completude.

A análise (`analise_nsga2_v3.py`) compara as configurações por três métricas, à escolha:

- **score:** média de `fo_phdi` e `fo_aceitabilidade` na frente, normalizada pelos máximos teóricos;
- **hipervolume** 2D;
- **IGD** (*Inverted Generational Distance*), em relação a uma frente de referência formada por todas as dietas viáveis analisadas, opcionalmente somando as de outras runs.

Ela também calcula intervalos de confiança de 95%, testes estatísticos com correção de Holm, efeitos dos parâmetros (ANOVA, se o `statsmodels` estiver instalado) e convergência, e gera um relatório HTML autocontido com tabelas e gráficos.

## Como executar

Requisitos: Python 3.10 ou mais recente (testado com 3.10 e 3.13).

```bash
pip install -r requirements.txt
pip install scipy
```

O `requirements.txt` lista numpy, pandas, matplotlib e statsmodels. O **scipy**, usado pelos scripts de análise, ainda não está listado e precisa ser instalado à parte.

Os comandos devem ser executados na raiz do repositório, porque o `dieta.py` lê o banco pelo caminho relativo. No Windows, use `python` no lugar de `python3`.

```bash
# 1. Validação rápida (cerca de 10 s): deve terminar com "VALIDAÇÃO APROVADA"
python3 teste_validacao_rapida.py

# 2. Experimento fatorial (use --run teste para um teste rápido)
python3 testeFatorial.py --run 3b --saida resultados_run3b --workers 4

# 3. Análise e relatório HTML
python3 analise_nsga2_v3.py --final resultados_run3b/pareto_final.csv \
    --evolucao resultados_run3b/evolucao_agregada.csv \
    --banco banco_INA_estratificado_ag.csv --criterio igd \
    --saida analise_run3b --rotulo "Run 3b"
```

Uma execução avulsa do NSGA-II, com gráficos da frente em `./img`:

```bash
python3 NSGA2.py --N 100 --G 300 --seed 42
```

Por padrão, ela apaga `./stats` e `./img` antes de rodar. Use `--manter` para acrescentar aos resultados existentes.

## Estrutura dos arquivos

| Arquivo | Função |
|---|---|
| `NSGA2.py` | Implementação do NSGA-II (operadores, ordenação, *crowding distance*) e exportação dos resultados em CSV |
| `dieta.py` | Modelagem da dieta: grupos alimentares, PHDI, aceitabilidade cultural, penalização e reparo |
| `models.py` | Classe genérica `Problema` (objetivos, limites e sentido da otimização) |
| `testeFatorial.py` | Orquestrador dos experimentos fatoriais, com retomada e consolidação |
| `teste_validacao_rapida.py` | Validação rápida: dietas válidas, grupos fixos constantes, tamanho da população e reprodutibilidade |
| `analise_nsga2_v3.py` | Análise atual: métricas, testes estatísticos, IGD e relatório HTML |
| `analise_nsga2.py`, `analise_curta.py` | Versões anteriores da análise, para o formato antigo de saída |
| `three_bc.py`, `fval.py`, `calculate_ranges.py` | Problemas de teste usados antes da aplicação à dieta (legado) |
| `clear.py` | Utilitário antigo (legado) |

## Limitações conhecidas

- Os grupos fixos e os limites p10–p90 impedem que as dietas cheguem aos máximos teóricos do PHDI (150) e da aceitabilidade (160).
- **Carne vermelha** pontua sempre 0 no PHDI: o p10 do consumo nacional (4,57% das calorias) já passa do limite do índice (2,4%).
- **Nozes e amendoim** têm aceitabilidade sempre 0: o grupo é fixado em 11,6% das calorias, mas todos os percentis do consumo nacional são 0.
- A penalização multiplicativa permite trocar um pequeno erro de calorias ou de custo por pontuação nos objetivos.
- O IGD depende da frente de referência usada e só é comparável entre análises com a mesma referência. O hipervolume usa o ponto de referência (0, 0).
- A estimativa de tempo restante no `log.txt` do orquestrador fica bem abaixo do real quando se usa `--workers`. É só um problema de exibição e não afeta os dados.
- Só a linha nacional do banco é usada. Os estratos por UF e renda ainda não são explorados.
- Os arquivos legados não funcionam com o código atual: o `fval.py` e o `clear.py` importam funções que não existem mais.

## Referência

Cacau, L. T. et al. *Development and Validation of an Index Based on EAT-Lancet Recommendations: The Planetary Health Diet Index*. Nutrients, v. 13, n. 5, 1698, 2021. https://doi.org/10.3390/nu13051698