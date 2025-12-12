import os
import cv2
import numpy as np
import time
from .predict_base import PredictBase
from . import imaug
from . import operators

class LayoutPredictor(PredictBase):
    def __init__(self, args):
        super().__init__(args, args.layout_model_dir, "layout")
        self.args = args
        self.pre_process_list = [
            # Picodet default
            {'PLResize': {'resize_type': 0}}, # 800x608
            {'NormalizeImage': {
                'scale': 1.0/255.0,
                'mean': [0.485, 0.456, 0.406],
                'std': [0.229, 0.224, 0.225],
                'order': 'hwc'
            }},
            {'ToCHWImage': None},
            {'KeepKeys': {'keep_keys': ['image']}}
        ]
        self.preprocess_op = imaug.create_operators(self.pre_process_list)
        
        # Load Labels
        if os.path.exists(args.layout_dict_path):
            with open(args.layout_dict_path, 'r', encoding='utf-8') as f:
                self.labels = [line.strip() for line in f.readlines()]
        else:
            # Default PP-Structure V2 labels
            self.labels = ["text", "title", "figure", "figure_caption", "table", "table_caption", "header", "footer", "reference", "equation"]

    def __call__(self, img):
        ori_im = img.copy()
        data = {'image': img}
        data = imaug.transform(data, self.preprocess_op)
        img = data[0]
        
        if img is None:
            return None
            
        img = np.expand_dims(img, axis=0)
        
        input_dict = {}
        input_dict[self.input_tensor.name] = img
        
        outputs = self.predictor.run(self.output_tensors, input_dict)
        
        # Post Processing
        # Picodet Output: [batch, N, 6] -> [class_id, score, xmin, ymin, xmax, ymax]
        preds = outputs[0]
        if len(preds.shape) == 3:
            preds = preds[0]
            
        res = []
        h, w = ori_im.shape[:2]
        
        # Picodet preprocessing: Resize to 800x608 (fixed)
        rh = 608
        rw = 800
        
        for pred in preds:
            cls_id = int(pred[0])
            score = pred[1]
            if score < self.args.layout_score_threshold:
                continue
            if cls_id < 0: 
                continue
                
            xmin, ymin, xmax, ymax = pred[2:]
            
            # Map back
            xmin = xmin / rw * w
            xmax = xmax / rw * w
            ymin = ymin / rh * h
            ymax = ymax / rh * h
            
            # Clip
            xmin = max(0, xmin)
            ymin = max(0, ymin)
            xmax = min(w, xmax)
            ymax = min(h, ymax)
            
            label = self.labels[cls_id] if cls_id < len(self.labels) else "unknown"
            
            res.append({
                'bbox': [int(xmin), int(ymin), int(xmax), int(ymax)], 
                'label': label, 
                'score': float(score),
                'category_id': cls_id
            })
            
        return res
