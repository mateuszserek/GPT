import torch

print("Is CUDA available?", torch.cuda.is_available())
print("Torch CUDA version:", torch.version.cuda)
print("CUDA device name:", torch.cuda.get_device_name(0))
print("Is bfloat16 supported?", torch.cuda.is_bf16_supported())