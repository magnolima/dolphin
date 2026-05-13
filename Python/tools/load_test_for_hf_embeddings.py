import numpy as np
import torch  # For HF-like check

embeddings = np.load('Embeddings.npy')
print("Shape:", embeddings.shape)  # Should be (vocab_size, embed_dim), e.g., (289, 128)
print("DType:", embeddings.dtype)  # float64
print("Flags:", embeddings.flags)  # Expect C_CONTIGUOUS: True, F_CONTIGUOUS: False

# HF compat: Convert to torch tensor (e.g., for model.embedding.weight.data)
torch_emb = torch.from_numpy(embeddings)
print("Torch shape:", torch_emb.shape)  # Same as NumPy
print("First token embedding (partial):", torch_emb[0][:5])  # Should match sample embeddings