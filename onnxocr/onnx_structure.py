import time
from .predict_structure import StructureSystem
from .utils import infer_args as init_args
import argparse

class ONNXStructure(StructureSystem):
    def __init__(self, **kwargs):
        parser = init_args()
        inference_args_dict = {}
        for action in parser._actions:
            inference_args_dict[action.dest] = action.default
        params = argparse.Namespace(**inference_args_dict)
        
        # Override params
        params.__dict__.update(**kwargs)
        
        super().__init__(params)

if __name__ == "__main__":
    import cv2
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python -m onnxocr.onnx_structure <image_path>")
        sys.exit(1)
        
    img_path = sys.argv[1]
    model = ONNXStructure(use_gpu=False)
    
    img = cv2.imread(img_path)
    if img is None:
        print(f"Failed to read {img_path}")
        sys.exit(1)
        
    res = model(img)
    print(res)
