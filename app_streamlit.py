import streamlit as st
import pandas as pd
import json
import numpy as np
from sentence_transformers import SentenceTransformer, util
import torch

# Configuracao da pagina
st.set_page_config(page_title="Busca Semântica Econômica - FGV", page_icon="🔍", layout="centered")

# --- Carregamento de Dados em Cache ---
# O @st.cache_resource garante que o modelo pesado seja carregado apenas 1 vez e nao a cada pesquisa
@st.cache_resource
def load_model():
    return SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')

@st.cache_data
def load_data():
    df = pd.read_json("dados/noticias_limpas.json")
    embeddings = np.load("dados/embeddings.npy")
    return df, embeddings

# Carregando as Variaveis 
with st.spinner('Carregando modelo de Inteligência Artificial...'):
    model = load_model()
    df, embeddings = load_data()

# Interface Visual 
st.title("🔍 Motor de Busca Semântico - FGV IBRE")
st.markdown("Bem-vindo! Digite um termo de busca livre. A nossa IA encontrará as notícias que possuem o mesmo **significado**, mesmo que você não use as mesmas palavras.")

# Barra de pesquisa
query = st.text_input("Faça sua pesquisa:", placeholder="Ex: mudanças na taxa de juros")

# Botao de busca
if st.button("Pesquisar") or query:
    if query.strip() == "":
        st.warning("Por favor, digite algo para pesquisar.")
    else:
        st.markdown("---")
        st.subheader("Resultados:")
        
        # O mesmo codigo do terminal, agora no Streamlit
        embeddings_query = model.encode(query)
        sim = util.cos_sim(embeddings_query, embeddings)
        top_resultados = torch.topk(sim, k=5)  # Pegando o Top 5 na interface grafica
        
        notas = top_resultados[0][0]
        posicoes = top_resultados[1][0]
        
        # Exibindo os resultados em "cards" visuais
        for nota, posicao in zip(notas, posicoes):
            nota_real = nota.item()
            posicao_real = posicao.item()
            
            noticia = df.iloc[posicao_real]
            
            # Criando um visual interessante
            with st.container():
                st.markdown(f"### {noticia['titulo']}")
                st.markdown(f"**Fonte:** {noticia['fonte']} | **Data:** {noticia['data']}")
                st.info(noticia['texto'])
                st.caption(f"Score de similaridade: {nota_real:.4f}")
                st.markdown("---")


# Para rodar a aplicacao:
# streamlit run app_streamlit.py
