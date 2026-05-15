import pandas as pd
import json
import numpy as np
from sentence_transformers import SentenceTransformer

# Carregando o arquivo e transformando os textos em lista
df = pd.read_json("dados/noticias_limpas.json")
texto = df['texto'].tolist()

# Definindo o modelo e gerando os embeddings
model = SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')
embeddings = model.encode(texto)

# Salvando a matriz num arquivo binario do NumPy
np.save("dados/embeddings.npy", embeddings)

# Salvar a lista de IDs na mesma ordem para sabermos de qual noticia eh qual vetor
ids = df['id'].tolist()
with open('dados/ids.json', 'w') as f:
    json.dump(ids, f)
