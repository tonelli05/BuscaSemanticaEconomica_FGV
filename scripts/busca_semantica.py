import pandas as pd
import json
import numpy as np
from sentence_transformers import SentenceTransformer, util
import torch

# Carrega o df
df = pd.read_json("dados/noticias_limpas.json")

# Carregar o modelo e os embeddings
model = SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')

embeddings = np.load("dados/embeddings.npy")
with open("dados/ids.json") as f:
    ids = json.load(f)


def buscar_noticias(query):

    # Converte para vetor a pergunta
    embeddings_query = model.encode(query)

    # Calcula similaridade
    sim = util.cos_sim(embeddings_query, embeddings)

    # Acha as 3 maiores pontuacoes e seus indices
    top_resultados = torch.topk(sim, k=3)
    
    print(f"\n Resultados para: '{query}'")
    print("-" * 50)

    # top_resultados[0] tem as notas, top_resultados[1] tem os indices
    notas = top_resultados[0][0]
    posicoes = top_resultados[1][0]
    
    for nota, posicao in zip(notas, posicoes):
        # Transforma os tensores do PyTorch em numeros normais do Python
        nota_real = nota.item()
        posicao_real = posicao.item()
        
        # Puxa o titulo e o texto original 
        titulo = df.iloc[posicao_real]['titulo']
        texto = df.iloc[posicao_real]['texto']
        
        # Printa o titulo e a nota (formatada com 4 casas decimais)
        print(f"[{nota_real:.4f}] {titulo} \n")
        print(f"Conteudo: {texto} \n\n")


# Recebendo input do usuario
while True:
    busca_user = input("Digite sua busca ou digite 'sair' para encerrar...\n")
    if busca_user == "sair":
        break
    buscar_noticias(busca_user)


''' Exemplos de queries para validar o modelo:
        - mudanças na taxa de juros
        - mercado de trabalho e desemprego
        - inflação e preços ao consumidor '''