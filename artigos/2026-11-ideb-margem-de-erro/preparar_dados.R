# ============================================================
# preparar_dados.R — Ideb por escola × margem de erro
#
# Roda UMA VEZ antes de renderizar o artigo, a partir da pasta do artigo:
#   setwd("artigos/2026-11-ideb-margem-de-erro"); source("preparar_dados.R")
#
# Entrada: planilhas "Divulgação dos resultados" do Ideb 2025 (Inep, seção
#   Escolas), descompactadas fora do repositório em PASTA_INEP:
#   https://www.gov.br/inep/pt-br/areas-de-atuacao/pesquisas-estatisticas-e-indicadores/ideb/resultados
#
# Saídas (em data/):
#   escolas/<UF>.csv   uma linha por escola × etapa, Ideb 2019–2025 (artigo e ferramenta)
#   sigma.csv          σ de cada cenário por etapa
#   geo/<UF>.geojson   malha municipal simplificada (mapa da ferramenta)
# ============================================================

library(tidyverse)
library(readxl)
library(sf)
library(geobr)

PASTA_INEP <- normalizePath("../../../incerteza-ideb/dados_inep")  # caminho absoluto (Google Drive falha com relativo longo)
dir.create("data/geo", recursive = TRUE, showWarnings = FALSE)

# ── 1. Leitura das três planilhas ────────────────────────────
# Cabeçalho na linha 10; ausentes como "-"; notas de rodapé no fim (sem ID_ESCOLA).
arquivos <- c(
  "Anos iniciais" = "anos_iniciais",
  "Anos finais"   = "anos_finais",
  "Ensino médio"  = "ensino_medio"
) |>
  map_chr(\(e) list.files(file.path(PASTA_INEP, e), "\\.xlsx$",
                          recursive = TRUE, full.names = TRUE))

escolas <- arquivos |>
  map(\(f) read_excel(f, skip = 9, col_types = "text")) |>
  list_rbind(names_to = "etapa") |>
  filter(!is.na(ID_ESCOLA)) |>
  select(etapa, uf = SG_UF, co_municipio = CO_MUNICIPIO, municipio = NO_MUNICIPIO,
         id_escola = ID_ESCOLA, escola = NO_ESCOLA, rede = REDE,
         num_range("VL_OBSERVADO_", c(2019, 2021, 2023, 2025))) |>
  rename_with(\(x) str_replace(x, "VL_OBSERVADO_", "ideb_")) |>
  mutate(across(starts_with("ideb_"), \(x) parse_number(x, na = c("-", "", "ND"))),
         etapa = factor(etapa, levels = names(arquivos)))

count(escolas, etapa)   # conferência: 66.152 / 48.019 / 22.183

# ── 2. σ dos três cenários ───────────────────────────────────
# Erro pequeno: quadratura de EP1 = 0,15 e EP2 = 0,07 (Travitzki, 2020).
# Erro do artigo: EP_total = 0,22 (anos finais, 2015).
# Erro medido nos dados: σ = √(−cov(Δ₁, Δ₂)) na tríade 2021–23–25, |Δ| ≤ 3.
EP1 <- 0.15; EP2 <- 0.07; EP_ARTIGO <- 0.22; DELTA_MAX <- 3

sigma <- escolas |>
  mutate(d1 = ideb_2023 - ideb_2021, d2 = ideb_2025 - ideb_2023) |>
  filter(abs(d1) <= DELTA_MAX, abs(d2) <= DELTA_MAX) |>
  summarise(n_triade = n(),
            corr_d1_d2 = cor(d1, d2),
            dados = sqrt(-cov(d1, d2)),
            .by = etapa) |>
  mutate(pequeno = sqrt(EP1^2 + EP2^2), artigo = EP_ARTIGO) |>
  arrange(etapa)

sigma
write_csv(sigma, "data/sigma.csv")

# ── 3. Validação contra a seção 5 das INSTRUCOES.md ─────────
# Classificação 2023→2025: |Δ| > 1,96·√2·σ. Δ arredondado a 1 casa para
# evitar resíduo de ponto flutuante (o Ideb é publicado com 1 casa).
validacao <- escolas |>
  filter(!is.na(ideb_2023), !is.na(ideb_2025)) |>
  mutate(delta = round(ideb_2025 - ideb_2023, 1)) |>
  left_join(sigma, by = "etapa") |>
  pivot_longer(c(pequeno, artigo, dados), names_to = "cenario", values_to = "s") |>
  mutate(limiar = 1.96 * sqrt(2) * s) |>
  summarise(pares = n(),
            delta_medio = mean(delta),
            dp_delta = sd(delta),
            pct_subiu = mean(delta > 0) * 100,
            pct_melhora = mean(delta > limiar) * 100,
            pct_piora = mean(delta < -limiar) * 100,
            pct_subiu_na_margem = mean(delta[delta > 0] <= limiar[delta > 0]) * 100,
            pct_ruido_var = 2 * first(s)^2 / var(delta) * 100,
            .by = c(etapa, cenario)) |>
  mutate(pct_indist = 100 - pct_melhora - pct_piora)

print(validacao, width = Inf)

# ── 4. Base da ferramenta e do artigo ───────────────────────
# Um arquivo por UF: a ferramenta carrega só o estado escolhido.
dir.create("data/escolas", showWarnings = FALSE)
escolas |>
  filter(if_any(starts_with("ideb_"), \(x) !is.na(x))) |>
  group_split(uf) |>
  walk(\(g) write_csv(g, file.path("data/escolas", paste0(g$uf[1], ".csv")), na = ""))

# ── 5. Malha municipal por UF (para o mapa da ferramenta) ───
# Simplificação em projeção métrica (tolerância de 1,5 km) e 4 casas decimais.
municipios <- read_municipality(year = 2022, simplified = TRUE, showProgress = FALSE) |>
  st_transform(5880) |>
  st_simplify(preserveTopology = TRUE, dTolerance = 1500) |>
  st_transform(4326) |>
  transmute(co_municipio = as.character(code_muni), uf = abbrev_state)

municipios |>
  group_split(uf) |>
  walk(\(g) st_write(g, file.path("data/geo", paste0(g$uf[1], ".geojson")),
                     layer_options = "COORDINATE_PRECISION=4",
                     delete_dsn = TRUE, quiet = TRUE))

message("Pronto. Agora rode: quarto render index.qmd")
