# Just in case the need to install Torch
# run nvidia-smi check for CUDA version, my case at that time as 13, so .../whl/cu130
# pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu130
import torch
print("PyTorch version:", torch.__version__)  # Should end in +cu121
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("CUDA version:", torch.version.cuda)
    print("GPU count:", torch.cuda.device_count())
    for i in range(torch.cuda.device_count()):
        print(f"GPU {i}: {torch.cuda.get_device_name(i)}")
        print(f"GPU {i} memory: {torch.cuda.get_device_properties(i).total_memory / 1024**3:.1f} GB")
    # Quick tensor test
    x = torch.rand(5, 3).cuda()  # Moves to GPU
    print("GPU tensor sample:\n", x)
else:
    print("No CUDA GPU detected—check drivers/PyTorch install.")