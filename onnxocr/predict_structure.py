import os
import cv2
import numpy as np
from .predict_layout import LayoutPredictor
from .predict_table import TableStructPredictor
from .predict_system import TextSystem

class StructureSystem(object):
    def __init__(self, args):
        self.args = args
        self.layout_predictor = LayoutPredictor(args)
        self.table_predictor = TableStructPredictor(args)
        self.text_system = TextSystem(args) 
        
    def __call__(self, img):
        # 1. Layout Analysis
        layout_res = self.layout_predictor(img)
        
        if not layout_res:
            return []
            
        # Sort layout results by y then x
        layout_res.sort(key=lambda x: (x['bbox'][1], x['bbox'][0]))
        
        results = []
        
        for region in layout_res:
            bbox = region['bbox']
            label = region['label']
            score = region['score']
            
            # Crop region
            xmin, ymin, xmax, ymax = bbox
            crop_img = img[int(ymin):int(ymax), int(xmin):int(xmax)].copy()
            if crop_img.size == 0:
                continue
                
            res = {
                'type': label,
                'bbox': bbox,
                'score': score
            }
            
            if label == 'table':
                # Table Recognition
                structure_res = self.table_predictor(crop_img)
                structure_res = structure_res[0] # Batch size 1
                
                cell_boxes = structure_res['boxes']
                html_tokens = structure_res['tokens']
                
                # Crop cells for OCR
                cell_texts = []
                
                for i, box in enumerate(cell_boxes):
                    cx1, cy1, cx2, cy2 = box
                    # Clip to image bounds
                    cx1 = max(0, cx1)
                    cy1 = max(0, cy1)
                    cx2 = min(crop_img.shape[1], cx2)
                    cy2 = min(crop_img.shape[0], cy2)
                    
                    if cx2 <= cx1 or cy2 <= cy1:
                        cell_texts.append("")
                        continue

                    cell_img = crop_img[int(cy1):int(cy2), int(cx1):int(cx2)]
                    
                    # Run OCR on cell
                    # Use TextSystem (Det + Rec)
                    dt_boxes, rec_res = self.text_system(cell_img)
                    text = ""
                    if rec_res:
                        text = "".join([r[0] for r in rec_res])
                    cell_texts.append(text)
                
                # Reconstruct HTML
                final_html = []
                box_cursor = 0
                for token in html_tokens:
                    if token == '<td>':
                        if box_cursor < len(cell_texts):
                            txt = cell_texts[box_cursor]
                            final_html.append(f'<td>{txt}')
                            box_cursor += 1
                        else:
                            final_html.append('<td>')
                    else:
                        final_html.append(token)
                
                res['html'] = "".join(final_html)
                res['cell_bbox'] = cell_boxes # Relative to table crop
                
            elif label in ['text', 'title', 'list', 'header', 'footer', 'figure_caption', 'table_caption']:
                # Run OCR on this region
                dt_boxes, rec_res = self.text_system(crop_img)
                texts = []
                if rec_res:
                    texts = [r[0] for r in rec_res]
                    
                # Store full result
                # dt_boxes is numpy array
                res['regions'] = []
                if dt_boxes is not None and rec_res is not None:
                     for box, rec in zip(dt_boxes, rec_res):
                         res['regions'].append({
                             'bbox': box.tolist(),
                             'text': rec[0],
                             'score': float(rec[1])
                         })
                         
                res['text'] = "\n".join(texts)
                
            results.append(res)
            
        return results
