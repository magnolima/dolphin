#
# Embeddings visualizer https://projector.tensorflow.org/ 
#
# Convert numpy embeddings + vocab.json into .tsv files
#
import json
import numpy as np

def criar_metadata_tsv(caminho_vocab, caminho_saida_metadata):
    print(f"Lendo vocabulário de {caminho_vocab}...")
    with open(caminho_vocab, 'r', encoding='utf-8') as f:
        vocab = json.load(f)

    # Inverte de {"token": ID} para {ID: "token"}
    id_to_token = {v: k for k, v in vocab.items()}
    vocab_size = max(id_to_token.keys()) + 1

    print(f"Gerando {caminho_saida_metadata} para {vocab_size} tokens...")

    with open(caminho_saida_metadata, 'w', encoding='utf-8') as f:
        
        for i in range(vocab_size):
            token = id_to_token.get(i, f"[UNK_{i}]")
            
            # json.dumps para escapar tabs, newlines e aspas com segurança
            token_seguro = json.dumps(token)
            
            # Removendo apenas as aspas de formatação adicionadas pelo json.dumps,
            # mantendo os tokens de aspas reais do seu vocabulário intactos
            if token_seguro.startswith('"') and token_seguro.endswith('"'):
                token_seguro = token_seguro[1:-1]
            
            # se o token for literalmente um espaço vazio invisível
            if token_seguro.strip() == "":
                token_seguro = f"[ESPACO_{i}]"
                
            f.write(f"{token_seguro}\n")

    print("✅ metadata.tsv criado (Corrigido)!")
    return vocab_size

def criar_vectors_tsv(caminho_npy, caminho_saida_vectors):
    print(f"Carregando tensores de {caminho_npy}...")
    embeddings = np.load(caminho_npy)
    
    linhas, colunas = embeddings.shape
    print(f"Formato da matriz de embeddings: {linhas} tokens x {colunas} dimensões")
    
    print(f"Convertendo para texto e salvando em {caminho_saida_vectors} (isso pode levar alguns segundos)...")
    
    # O savetxt do numpy é eficiente para isso. 
    # delimiter='\t' garante que os números fiquem separados por tabulações
    # fmt='%.6f' garante 6 casas decimais (suficiente para visualização e economiza espaço)
    np.savetxt(caminho_saida_vectors, embeddings, delimiter='\t', fmt='%.6f')
    
    print("✅ vectors.tsv criado!")
    return linhas

if __name__ == "__main__":
    # Nomes dos arquivos de entrada
    arquivo_vocab = 'vocab.json'
    arquivo_npy = 'Embeddings.npy'
    
    # Nomes dos arquivos de saída para o Projector
    saida_metadata = 'metadata.tsv'
    saida_vectors = 'vectors.tsv'
    
    try:
        qtd_tokens = criar_metadata_tsv(arquivo_vocab, saida_metadata)
        qtd_vetores = criar_vectors_tsv(arquivo_npy, saida_vectors)
        
        print("-" * 40)
        # O TensorFlow Projector exige que a quantidade seja idêntica
        if qtd_tokens == qtd_vetores:
            print("SUCESSO! A quantidade de tokens bate com a de vetores.")
            print("Agora é só subir os dois arquivos no https://projector.tensorflow.org/")
        else:
            print("AVISO: Inconsistência encontrada!")
            print(f"Seu vocab.json tem {qtd_tokens} IDs, mas o Embeddings.npy tem {qtd_vetores} linhas.")
            print("O TensorFlow Projector pode dar erro. Verifique se o tamanho do vocabulário da sua engine bate com a matriz gerada.")
            
    except FileNotFoundError as e:
        print(f"Erro: Arquivo não encontrado. Detalhes: {e}")
