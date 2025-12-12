import os
import cv2
import numpy as np
import time
from .predict_base import PredictBase
from . import imaug
from . import operators
from .table_postprocess import TableLabelDecode

class TableStructPredictor(PredictBase):
    def __init__(self, args):
        super().__init__(args, args.table_model_dir, "table")
        self.args = args
        self.pre_process_list = [
            {'ResizeTableImage': {'max_len': args.table_max_len}},
            {'NormalizeImage': {
                'scale': 1.0/255.0,
                'mean': [0.485, 0.456, 0.406],
                'std': [0.229, 0.224, 0.225],
                'order': 'hwc'
            }},
            {'ToCHWImage': None},
            {'KeepKeys': {'keep_keys': ['image', 'shape']}}
        ]
        self.preprocess_op = imaug.create_operators(self.pre_process_list)
        self.postprocess_op = TableLabelDecode(args.table_char_dict_path, args.merge_no_span_structure)

    def __call__(self, img):
        ori_im = img.copy()
        data = {'image': img}
        data = imaug.transform(data, self.preprocess_op)
        if data is None:
            return None
        img, shape_list = data
        
        img = np.expand_dims(img, axis=0)
        shape_list = np.expand_dims(shape_list, axis=0)
        
        input_dict = {}
        input_dict[self.input_tensor.name] = img
        
        outputs = self.predictor.run(self.output_tensors, input_dict)
        
        # Identify outputs by shape
        out0 = outputs[0]
        out1 = outputs[1]
        
        if out0.shape[-1] == 4:
            loc_preds = out0
            structure_probs = out1
        else:
            structure_probs = out0
            loc_preds = out1
            
        res = self.postprocess_op(structure_probs, loc_preds, shape_list)
        return res
