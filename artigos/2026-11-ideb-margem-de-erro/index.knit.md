---
title: "O Ideb da escola subiu. Melhorou mesmo?"
date: 2026-11-15
description: "O Ideb de cada escola é uma estimativa com margem de erro. Nos resultados de 2025, a maior parte das altas entre 2023 e 2025 cabe dentro dessa margem. Uma ferramenta permite checar, município a município, quais escolas mudaram de fato."
categories: [Ideb, Educação, Saeb, Avaliação Educacional, Margem de Erro]
author: Fábio Rocha
image: cover.png
format: html
lang: pt-BR
resources:
  - data/escolas/*.csv
  - data/geo/*.geojson
execute:
  echo: false
  warning: false
  message: false
---



O Brasil mede a aprendizagem dos seus alunos de forma sistemática há mais de três décadas. A cada dois anos, o Saeb aplica provas de Língua Portuguesa e Matemática aos alunos do 5º e do 9º ano do ensino fundamental e da 3ª série do ensino médio das escolas públicas e de uma amostra das escolas privadas. O Inep combina esse desempenho com a taxa de aprovação e publica o **Ideb** de cada escola. Foi com esse tipo de medida que o país passou a enxergar a desigualdade de aprendizagem entre redes, regiões e grupos de alunos, e a acompanhar se ela diminui. Sem ela, a discussão sobre qualidade da educação volta a ser feita no escuro.

O problema começa quando um número feito para monitorar o sistema vira veredito sobre uma escola, um diretor ou um professor. Redes que pagam bônus, montam rankings, premiam ou trocam gestores com base na **variação** do Ideb de uma edição para a outra tratam como certo um número que, escola a escola, carrega bastante incerteza. Uma escola pequena pode subir meio ponto porque a turma de 2025 era diferente da de 2023, não porque o ensino mudou.

### Quanto da variação é ruído?

Todo Ideb publicado é uma estimativa, não uma medida exata. A incerteza vem de duas fontes diferentes.

**A primeira é a própria prova.** Nenhuma prova mede com perfeição o que um aluno sabe. Ela tem um número limitado de questões, e no Saeb cada aluno responde só a uma parte dos itens. Pense numa aluna que domina boa parte da matemática do 5º ano. Se as questões do caderno dela caem justamente no tema que ela conhece menos, a nota sai abaixo do que ela sabe. Se ela acerta no chute duas questões de múltipla escolha, sai acima. Se estava cansada, nervosa ou doente no dia, sai abaixo de novo. A nota de cada aluno é uma estimativa com erro, e a média da escola herda esse erro. É como uma balança que varia alguns gramas a cada pesagem: o objeto é o mesmo, o número muda.

**A segunda é quem faz a prova.** O Ideb de 2023 e o de 2025 do 5º ano de uma escola não medem as mesmas crianças: medem duas turmas diferentes, que passaram pela mesma escola. Imagine uma escola com 25 alunos no 5º ano. Se a turma de 2025 chegou com três ou quatro crianças com mais dificuldade, ou se dois dos melhores alunos mudaram de escola, a média cai sem que nada tenha mudado no ensino. O inverso também acontece. Faltas no dia da prova e mudanças na taxa de aprovação, que também entra no cálculo do Ideb, mexem no número da mesma forma. Quanto menor a escola, maior o peso de cada aluno, e maior a oscilação.

Travitzki (2020) calculou essas duas parcelas para as escolas brasileiras de anos finais, com dados de 2015. A variação devida a quem faz a prova pesou mais (erro-padrão médio de 0,15 ponto) do que a devida à prova em si (0,07), e as duas somadas dão um erro de 0,22 ponto. Comparar duas edições soma o erro das duas, e a variação de uma escola só se distingue do ruído, com 95% de confiança, quando passa de cerca de **0,6 ponto**.

Usamos três cenários para essa margem: um **erro pequeno** (σ = 0,17), o **erro do artigo** (σ = 0,22) e o **erro medido nos dados** do próprio Ideb, estimado pela forma como as variações das escolas se revertem de uma edição para a seguinte (σ entre 0,26 e 0,40, conforme a etapa).

Entre 2023 e 2025, 72% das escolas de anos iniciais tiveram Ideb maior. No cenário do erro do artigo, porém, só 31% subiram além da margem. Das que subiram, 56% ficaram dentro dela; nos anos finais, 63%; no ensino médio, 75%. Com o erro medido nos dados, a melhora fora da margem cai para algo entre 11% e 13% das escolas.


::: {.cell}
::: {.cell-output-display}
![Fonte: Inep, Ideb 2025 (resultados por escola); Travitzki (2020). Elaboração: Núcleo MAPA.](index_files/figure-html/fig-classificacao-1.png){#fig-classificacao width=864}
:::
:::


Isso não quer dizer que as escolas não melhoraram. O Ideb médio subiu nas três etapas (0,40, 0,29 e 0,26 ponto), e essa alta média é real. O que não se pode afirmar é **qual** escola, individualmente, melhorou. "Sem evidência de melhora real" não é o mesmo que "não melhorou"; "compatível com ruído" não é o mesmo que "é ruído".

### O salto de hoje costuma encolher amanhã

Há outro sinal de que boa parte das variações escola a escola é passageira. Nos anos finais, as escolas que menos subiram entre 2021 e 2023 avançaram, em média, 0,64 ponto entre 2023 e 2025. As que mais subiram avançaram só 0,05. É a regressão à média: parte do salto era sorte da turma, e ela não se repete. Quem premia o salto da primeira edição tende a se decepcionar na seguinte, e quem pune a queda tende a "ver efeito" da punição que não existe.


::: {.cell}
::: {.cell-output-display}
![Escolas com Ideb em 2021, 2023 e 2025. Comparações que envolvem 2021 sofrem efeito da pandemia. Fonte: Inep, Ideb 2025. Elaboração: Núcleo MAPA.](index_files/figure-html/fig-regressao-1.png){#fig-regressao width=864}
:::
:::


### O que fazer com o número

O Ideb continua sendo a melhor medida disponível para acompanhar redes de ensino, municípios e estados. Na média de muitas escolas o ruído se compensa, e a evidência fica forte. Para uma escola isolada, a leitura responsável olha a trajetória em várias edições, compara com a média da rede e do país, e junta o Ideb a outras informações antes de qualquer decisão sobre pessoas. Um salto em uma única edição, dentro da margem, não sustenta bônus, prêmio ou punição.

## Confira o seu município

Escolha a UF e o município. O mapa mostra, em cada município do estado, a parcela de escolas que melhorou **além da margem de erro**. O gráfico abaixo dele mostra a variação de cada escola com o seu intervalo: se o intervalo cruza a linha do zero, a variação é compatível com ruído. A opção "contra a média nacional" desconta a alta que o país inteiro teve no período.


::: {.cell}

:::


```{ojs}
//| output: false
sigmas = transpose(sigmaTab)
nacionalMap = new Map(transpose(nacional).map(d => [d.etapa, d.delta_medio]))
classes = ["Melhora fora da margem", "Dentro da margem", "Piora fora da margem"]
coresClasse = ["#0A5232", "#A9CABD", "#7A7A7A"]
fmt = (x, d = 1) => x.toLocaleString("pt-BR", {minimumFractionDigits: d, maximumFractionDigits: d}).replace("-", "−")
fmtSinal = (x, d = 2) => (x > 0 ? "+" : "") + fmt(x, d)
pct = (a, b) => b > 0 ? fmt(100 * a / b, 0) + "%" : "–"
MIN_ESCOLAS = 5
ufs = ["AC","AL","AM","AP","BA","CE","DF","ES","GO","MA","MG","MS","MT","PA","PB","PE","PI","PR","RJ","RN","RO","RR","RS","SC","SE","SP","TO"]
```

::: {.ferramenta}

::: {.ferramenta-controles}

```{ojs}
viewof etapa = Inputs.radio(["Anos iniciais", "Anos finais", "Ensino médio"], {label: "Etapa", value: "Anos iniciais"})
viewof cenario = Inputs.radio(new Map([["Erro pequeno", "pequeno"], ["Erro do artigo", "artigo"], ["Erro medido nos dados", "dados"]]), {label: "Margem de erro", value: "artigo"})
viewof referencia = Inputs.radio(new Map([["Contra zero", "zero"], ["Contra a média nacional", "nacional"]]), {label: "Comparar", value: "zero"})
viewof uf = Inputs.select(ufs, {label: "UF", value: "SP"})
viewof muni = Inputs.select(listaMunis, {label: "Município", format: d => d.nome, value: listaMunis.find(d => d.co === 3510500) ?? listaMunis[0]})
```

:::

```{ojs}
//| output: false
escolasUF = d3.csv(`data/escolas/${uf}.csv`, d3.autoType)
geo = d3.json(`data/geo/${uf}.geojson`)
listaMunis = d3.sort(
  Array.from(new Map(escolasUF.map(d => [d.co_municipio, d.municipio])), ([co, nome]) => ({co, nome})),
  (a, b) => a.nome.localeCompare(b.nome, "pt-BR")
)
s = sigmas.find(d => d.etapa === etapa)[cenario]
limiar = 1.96 * Math.SQRT2 * s
ref = referencia === "nacional" ? nacionalMap.get(etapa) : 0
etapaUF = escolasUF.filter(d => d.etapa === etapa)
pares = etapaUF
  .filter(d => d.ideb_2023 != null && d.ideb_2025 != null)
  .map(d => {
    const delta = Math.round((d.ideb_2025 - d.ideb_2023) * 10) / 10
    const x = delta - ref
    return {...d, delta, x, classe: x > limiar ? classes[0] : x < -limiar ? classes[2] : classes[1]}
  })
porMuni = d3.rollup(pares, v => ({
  n: v.length,
  melhora: v.filter(d => d.classe === classes[0]).length,
  deltaMedio: d3.mean(v, d => d.delta)
}), d => d.co_municipio)
nomeMuni = new Map(listaMunis.map(d => [d.co, d.nome]))
selec = pares.filter(d => d.co_municipio === muni.co)
totalMuni = etapaUF.filter(d => d.co_municipio === muni.co).length
conta = c => selec.filter(d => d.classe === c).length
subiram = selec.filter(d => d.x > 0)
dmMuni = d3.mean(selec, d => d.delta)
icMuni = 1.96 * Math.SQRT2 * s / Math.sqrt(selec.length)
```

```{ojs}
selec.length === 0
  ? html`<p class="kpi-nota">${muni.nome} não tem escolas de ${etapa.toLowerCase()} com Ideb em 2023 e 2025.</p>`
  : html`<div class="kpi-grid">
  <div class="kpi"><span class="kpi-valor">${selec.length}</span><span class="kpi-rotulo">escolas comparáveis (de ${totalMuni} com Ideb)</span></div>
  <div class="kpi kpi-destaque"><span class="kpi-valor">${pct(conta(classes[0]), selec.length)}</span><span class="kpi-rotulo">melhoraram além da margem (${conta(classes[0])} escolas)</span></div>
  <div class="kpi"><span class="kpi-valor">${pct(conta(classes[1]), selec.length)}</span><span class="kpi-rotulo">variação compatível com ruído (${conta(classes[1])})</span></div>
  <div class="kpi"><span class="kpi-valor">${pct(conta(classes[2]), selec.length)}</span><span class="kpi-rotulo">pioraram além da margem (${conta(classes[2])})</span></div>
</div>
<p class="kpi-nota">Das ${subiram.length} escolas que ficaram acima ${referencia === "nacional" ? "da média nacional" : "de zero"}, <strong>${subiram.filter(d => d.x <= limiar).length}</strong> estão dentro da margem de erro.
Variação média do município: <strong>${fmtSinal(dmMuni)}</strong> (IC 95%: ${fmtSinal(dmMuni - icMuni)} a ${fmtSinal(dmMuni + icMuni)}), contra ${fmtSinal(nacionalMap.get(etapa))} no Brasil.
Limiar usado: |Δ| maior que ${fmt(limiar, 2)} ponto (σ = ${fmt(s, 2)}).</p>`
```

```{ojs}
Plot.plot({
  title: `${uf}: escolas de ${etapa.toLowerCase()} com melhora além da margem`,
  subtitle: `Municípios com menos de ${MIN_ESCOLAS} escolas comparáveis ficam em cinza.`,
  projection: {type: "mercator", domain: geo},
  width,
  color: {
    type: "linear", range: ["#EEF5F1", "#0A5232"], unknown: "#E6E6E6", clamp: true,
    domain: [0, Math.max(10, d3.quantile(Array.from(porMuni.values()).filter(d => d.n >= MIN_ESCOLAS), 0.95, d => 100 * d.melhora / d.n) ?? 10)],
    legend: true, label: "% de escolas com melhora além da margem", tickFormat: d => fmt(d, 0) + "%"
  },
  marks: [
    Plot.geo(geo, Plot.centroid({
      fill: f => { const m = porMuni.get(+f.properties.co_municipio); return m && m.n >= MIN_ESCOLAS ? 100 * m.melhora / m.n : undefined },
      stroke: "white", strokeWidth: 0.4,
      tip: true,
      title: f => {
        const co = +f.properties.co_municipio, m = porMuni.get(co)
        return m
          ? `${nomeMuni.get(co)}\n${m.melhora} de ${m.n} escolas com melhora além da margem\nVariação média: ${fmtSinal(m.deltaMedio)}`
          : `${nomeMuni.get(co) ?? ""}\nSem escolas comparáveis nesta etapa`
      }
    })),
    Plot.geo(geo.features.filter(f => +f.properties.co_municipio === muni.co), {stroke: "#2b2b2b", strokeWidth: 2.5})
  ]
})
```

```{ojs}
mostrar = selec.length <= 60
  ? selec
  : [...d3.sort(selec, d => -d.x).slice(0, 30), ...d3.sort(selec, d => d.x).slice(0, 30)]
nomeEscola = new Map(selec.map(d => [d.id_escola, d.escola.length > 36 ? d.escola.slice(0, 34) + "…" : d.escola]))
Plot.plot({
  title: `${muni.nome}: variação do Ideb de cada escola, 2023→2025`,
  subtitle: selec.length > 60 ? `Mostrando as 30 maiores altas e as 30 maiores quedas, de ${selec.length} escolas. A tabela abaixo traz todas.` : undefined,
  width,
  height: 70 + 20 * mostrar.length,
  marginLeft: Math.min(300, width * 0.42),
  x: {label: referencia === "nacional" ? "Variação menos a média nacional →" : "Variação do Ideb →", grid: true, tickFormat: d => fmt(d, 1)},
  y: {label: null, domain: d3.sort(mostrar, d => -d.x).map(d => d.id_escola), tickFormat: id => nomeEscola.get(id)},
  color: {domain: classes, range: coresClasse, legend: true},
  marks: [
    Plot.ruleX([0], {stroke: "#2b2b2b"}),
    Plot.link(mostrar, {x1: d => d.x - limiar, x2: d => d.x + limiar, y1: "id_escola", y2: "id_escola", stroke: "classe", strokeWidth: 3, strokeOpacity: 0.45}),
    Plot.dot(mostrar, {x: "x", y: "id_escola", fill: "classe", r: 4.5, tip: true,
      title: d => `${d.escola} (${d.rede})\nIdeb 2023: ${fmt(d.ideb_2023)} → 2025: ${fmt(d.ideb_2025)}\nVariação: ${fmtSinal(d.delta, 1)}\n${d.classe}`})
  ]
})
```

```{ojs}
viewof busca = Inputs.search(selec, {placeholder: "Buscar escola…", label: "Escolas", format: n => `${n} ${n === 1 ? "escola" : "escolas"}`})
Inputs.table(busca, {
  columns: ["escola", "rede", "ideb_2019", "ideb_2021", "ideb_2023", "ideb_2025", "delta", "classe"],
  header: {escola: "Escola", rede: "Rede", ideb_2019: "2019", ideb_2021: "2021", ideb_2023: "2023", ideb_2025: "2025", delta: "Δ 23→25", classe: "Leitura"},
  format: {
    ideb_2019: d => d == null ? "–" : fmt(d), ideb_2021: d => d == null ? "–" : fmt(d),
    ideb_2023: d => fmt(d), ideb_2025: d => fmt(d), delta: d => fmtSinal(d, 1)
  },
  width: {escola: "34%", rede: "11%", classe: "20%"},
  sort: "delta", reverse: true, rows: 14, layout: "fixed"
})
```

:::

A trajetória 2019–2025 na tabela ajuda a separar uma melhora consistente de um salto isolado: uma escola que sobe em três edições seguidas oferece evidência bem mais forte do que uma que sobe em uma só.

---

::: {.callout-note collapse="true"}
## Nota metodológica e limitações

**Dados.** Planilhas de divulgação do Ideb 2025 por escola (Inep), anos iniciais, anos finais e ensino médio. Entram na comparação as 78.276 escolas-etapa com Ideb publicado em 2023 e em 2025.

**Regra de decisão.** Se σ é o erro-padrão do Ideb de uma escola em uma edição, a variação entre duas edições independentes tem erro √2·σ. A variação é classificada como melhora (ou piora) além da margem quando |Δ| > 1,96·√2·σ. O multiplicador 1,96 (95%) é escolha nossa; Travitzki (2020) apresenta o erro-padrão.

**Três cenários de σ.** *Erro pequeno*: soma em quadratura do erro amostral (0,15) e do erro de medida da TRI (0,07) reportados no artigo. *Erro do artigo*: o erro total de 0,22 (anos finais, 2015). *Erro medido nos dados*: se as mudanças verdadeiras não se correlacionam entre períodos, a covariância entre Δ 2021→23 e Δ 2023→25 é −σ²; logo σ = √(−cov), excluindo |Δ| > 3. A correlação observada entre as duas variações fica entre −0,38 e −0,32 (com ruído puro seria −0,5).


::: {.cell}
::: {.cell-output-display}
![Barras: variação observada. Curva: o que o ruído sozinho produziria (erro do artigo), centrado na variação média da etapa. Fonte: Inep, Ideb 2025; Travitzki (2020). Elaboração: Núcleo MAPA.](index_files/figure-html/fig-distribuicao-1.png){#fig-distribuicao width=864}
:::
:::


**Limitações.**

- *σ constante*: o mesmo erro vale para todas as escolas, mas escolas pequenas têm mais ruído; as planilhas não trazem o número de alunos avaliados.
- *Ruído amplo*: o σ medido nos dados mistura erro de medida com oscilação real que não persiste; subestima o erro se a melhora real persiste e o superestima se a qualidade reverte à média.
- *Cobertura incompleta*: escolas sem Ideb em uma das edições ficam de fora.
- *Pandemia*: o σ medido nos dados e a regressão à média usam a tríade 2021–23–25, afetada pela pandemia.
- *Uma casa decimal*: o Ideb é publicado com uma casa, então Δ é múltiplo de 0,1. O teste padrão é contra zero, sem descontar a alta nacional do período; a ferramenta permite comparar com a média nacional, que é o teste mais exigente.
- *Agregados*: o intervalo da média do município supõe independência entre escolas.

**Reprodutibilidade.** O script `preparar_dados.R` lê as planilhas do [Inep](https://www.gov.br/inep/pt-br/areas-de-atuacao/pesquisas-estatisticas-e-indicadores/ideb/resultados), estima σ, gera as bases por UF e a malha municipal (geobr, IBGE 2022). O código está no [repositório do site](https://github.com/fabiorochav/nucleo-mapa/tree/main/artigos/2026-11-ideb-margem-de-erro).

**Referência.** Travitzki, R. (2020). Qual é o grau de incerteza do Ideb e por que isso importa? *Ensaio: Avaliação e Políticas Públicas em Educação*, 28(107).
:::

