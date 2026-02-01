import random
import numpy as np
import torch
import os

def set_seed(seed=42):
    """
    Fija todos los seeds para garantizar resultados reproducibles
    
    Con esto, cada vez que ejecutes el notebook obtendrás
    exactamente los mismos resultados.
    
    Args:
        seed (int): Número seed (default: 42)
    """
    # Python random
    random.seed(seed)
    
    # Numpy
    np.random.seed(seed)
    
    # PyTorch
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    # CuDNN (crítico para reproducibilidad en CNN con GPU)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    # Python hash seed
    os.environ['PYTHONHASHSEED'] = str(seed)