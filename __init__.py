import sys
sys.path.append('./ViT')
try:
    from ViT.resnet import resnet18, resnet50
except ImportError:
    resnet18 = None
    resnet50 = None

from ViT.vit import VisionTransformer

model_dict = {
    'vit': VisionTransformer}

if resnet18 is not None:
    model_dict['resnet18'] = resnet18
if resnet50 is not None:
    model_dict['resnet50'] = resnet50

def create_model(model_name, **kwargs):
    if model_name in model_dict:
        return model_dict[model_name](**kwargs)
    else:
        raise ValueError(f'Model {model_name} not found in model_dict')
    
