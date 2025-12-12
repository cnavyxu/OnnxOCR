import numpy as np

class TableLabelDecode(object):
    def __init__(self, character_dict_path, merge_no_span_structure=True, **kwargs):
        self.merge_no_span_structure = merge_no_span_structure
        self.character_str = []
        with open(character_dict_path, "rb") as fin:
            lines = fin.readlines()
            for line in lines:
                line = line.decode('utf-8').strip("\n").strip("\r\n")
                self.character_str.append(line)
        # add ' ' to the first, because 0 is for padding
        self.character_str.insert(0, " ")
        self.dict = {}
        for i, char in enumerate(self.character_str):
            self.dict[char] = i

    def __call__(self, structure_probs, loc_preds, shape_list):
        # structure_probs: [Batch, Step, NumClasses] or [Batch, Step] (indices)
        # loc_preds: [Batch, Step, 4]
        # shape_list: [Batch, 4] (src_h, src_w, ratio_h, ratio_w)
        
        if len(structure_probs.shape) == 3:
            structure_indices = structure_probs.argmax(axis=2)
        else:
            structure_indices = structure_probs

        results = []
        for i in range(len(structure_indices)):
            res = self.decode(structure_indices[i], loc_preds[i], shape_list[i])
            results.append(res)
        return results

    def decode(self, structure_indices, loc_preds, shape):
        src_h, src_w, ratio_h, ratio_w = shape
        
        res_tokens = []
        res_boxes = []
        
        for idx, token_idx in enumerate(structure_indices):
            if token_idx >= len(self.character_str):
                continue
            char = self.character_str[int(token_idx)]
            
            if char == "end":
                break
                
            res_tokens.append(char)
            
            if char == '<td>':
                # This corresponds to a cell, get its box
                # loc_preds is normalized [0, 1] relative to input size (488x488)
                # We multiply by 488 to get pixels in resized image
                box = loc_preds[idx] * 488
                
                # Map back to original image
                xmin = box[0] / ratio_w
                ymin = box[1] / ratio_h
                xmax = box[2] / ratio_w
                ymax = box[3] / ratio_h
                
                res_boxes.append([xmin, ymin, xmax, ymax])
                
        return {'tokens': res_tokens, 'boxes': res_boxes}
