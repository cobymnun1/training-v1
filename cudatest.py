python -c "
import torch
print('PyTorch:', torch.__version__)
print('CUDA available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('GPU:', torch.cuda.get_device_name(0))
    print('Compute capability:', torch.cuda.get_device_capability(0))
    x = torch.randn(2, 2, device='cuda') @ torch.randn(2, 2, device='cuda')
    print('GPU compute test: OK')
"
