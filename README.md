# Motor de Busca Semântico - FGV IBRE (Desafio Técnico — Estágio em Ciência de Dados)

Este repositório contém a solução completa para o Desafio Técnico de Ciência de Dados do FGV IBRE. O objetivo do projeto é estruturar um pipeline completo de Processamento de Linguagem Natural (NLP) focado na etapa de *Retrieval*, construindo um motor de busca semântico aplicado a textos econômicos.

Como um diferencial, além dos scripts exigidos, foi desenvolvida uma **Interface Gráfica Interativa** em Streamlit para facilitar a avaliação do motor de busca.

---

## Arquitetura e Decisões Técnicas

O projeto foi dividido nas 3 etapas propostas:

### Etapa 1: Limpeza dos Dados (`scripts/limpeza_dados.ipynb`)
- **Limpeza com BeautifulSoup:** Inicialmente, foi utilizado o `BeautifulSoup` para fazer o *parsing* do texto bruto e limpar corretamente as tags HTML e decodificar entidades especiais (ex: transformando `&ccedil;` em `ç`).
- **Limpeza de Metadados:** Posteriormente, aplicou-se métodos do Pandas (como str.strip() e str.replace()) para remover metadados de publicação que não agregavam valor semântico aos embeddings (textos como "Publicado em", "Fonte:", "Nota à Imprensa").
- **Tratamento de Outliers:** Foi identificada uma notícia extrema (ID 18) que possuía apenas a palavra "Selic." como texto e fonte desconhecida. Optou-se por sua remoção através de um filtro de quantidade mínima de caracteres no Pandas, pois modelos semânticos requerem contexto mínimo para que o vetor traga resultados satisfatórios na etapa de busca. A remoção de ruídos extremos é a melhor prática em dados desestruturados.

### Etapa 2: Geração de Embeddings (`scripts/gera_embeddings.py`)
- **Modelo Escolhido:** `paraphrase-multilingual-MiniLM-L12-v2` (via `sentence-transformers`).
- **Justificativa:** Por se tratar de um *corpus* inteiramente no contexto econômico brasileiro (Português-BR), a utilização de modelos nativos em inglês geraria distorções na similaridade. O `MiniLM` multilíngue foi escolhido por três grandes motivos:
  1. Compreende perfeitamente o Português.
  2. É extremamente otimizado (roda em CPUs simples, garantindo a reprodutibilidade exigida pelo desafio).
  3. Foi treinado com o objetivo explícito de capturar similaridade de sentenças.
  4. É um dos modelos mais utilizados dessa categoria no HuggingFace.
- Os embeddings gerados (matriz multidimensional) foram salvos em formato binário `NumPy` `.npy` para rápido acesso e leitura na Etapa 3.

### Etapa 3: Busca Semântica (`scripts/busca_semantica.py`)
- **Abordagem Matemática:** O cálculo de similaridade entre o vetor da pesquisa (*query*) e o vetor de cada documento do *corpus* foi executado através de **Similaridade de Cosseno** utilizando a função otimizada `util.cos_sim` da própria biblioteca `sentence-transformers`.
- Os resultados são recuperados ordenando as pontuações e extraindo o "Top-K" utilizando tensores do `PyTorch`.

---

## Avaliação Qualitativa dos Resultados

Ao rodar as consultas (queries) solicitadas pelo desafio, o modelo de Similaridade de Cosseno retornou resultados excelentes e coerentes com a realidade de contexto econômico.

1. **Query: `"mudanças na taxa de juros"`**
   - **Resultado:** O motor de busca retornou as notícias que abordam as decisões do Copom sobre a manutenção da taxa Selic e seus impactos na inflação e atividade econômica.
   - **Análise Qualitativa:** O modelo acertou precisamente. A IA foi capaz de entender que conceitos como "Selic" e "Copom" estão totalmente ligados ao termo "taxa de juros".

2. **Query: `"mercado de trabalho e desemprego"`**
   - **Resultado:** O motor retornou as notícias detalhando o mercado de trabalho no Brasil, mostrando a variação de taxas de empregos e serviços no país.
   - **Análise Qualitativa:** Outro acerto claro de compreensão de sinônimos pesados e abstrações contextuais. A ligação matemática da IA entendeu que "mercado de trabalho" e "desemprego" estão semanticamente agrupados sob "taxas de desempregos" e "taxa de serviços".

3. **Query: `"inflação e preços ao consumidor"`**
   - **Resultado:** O motor retornou as notícias detalhando a inflação no Brasil, mostrando a variação de preços ao consumidor.
   - **Análise Qualitativa:** Novamente um acerto. A IA entendeu que "inflação" e "preços ao consumidor" estão semanticamente agrupados sob "índice de preços ao consumidor" e "taxa de inflação".

---

## Como Executar o Projeto (Reprodutibilidade)

### 1. Preparação do Ambiente
Clone este repositório e crie um ambiente virtual Python:
```bash
python -m venv .venv
```

Ative o ambiente (Windows):
```bash
.venv\Scripts\activate
```

Instale as dependências essenciais:
```bash
pip install -r requirements.txt
```

### 2. Rodando o Pipeline Completo (Terminal)
Caso queira rodar o pipeline através dos scripts puros:
1. Limpe os dados (se necessário recriar) rodando o notebook `scripts/limpeza_dados.ipynb`.
2. Gere a matriz de embeddings: `python scripts/gera_embeddings.py`
3. Teste a busca semântica em linha de comando: `python scripts/busca_semantica.py`

### 3. Rodando o Motor de Busca com Interface Visual (Recomendado)
Para visualizar o projeto funcionando de forma interativa em seu navegador, execute:
```bash
streamlit run app_streamlit.py
```
*(O aplicativo fará o carregamento da IA do HuggingFace e subirá localmente).*

---

### Autor: 
Pedro Tonelli da Cunha