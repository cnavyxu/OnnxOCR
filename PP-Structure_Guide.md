# PP-Structure V3/V2 ONNX Runtime 部署指南

本项目新增了基于 ONNX Runtime 的 PP-Structure 版面分析和表格识别产线。

## 1. 产线介绍
PP-Structure 是 PaddleOCR 团队提出的文档分析系统，支持版面分析（Layout Analysis）和表格识别（Table Recognition）。
- **版面分析**：使用 Picodet 模型识别文档中的文本、标题、表格、图片等区域。
- **表格识别**：使用 SLANet 模型进行表格结构预测，并结合 OCR 识别单元格内容，最终输出 HTML。

## 2. 模型获取与导出
由于 ONNX Runtime 需要 `.onnx` 模型文件，我们提供了一个脚本来自动下载 Paddle 模型并转换为 ONNX。

**前提条件**：
你需要安装 `paddlepaddle` 和 `paddle2onnx`。
```bash
pip install paddlepaddle paddle2onnx
```

**运行脚本**：
```bash
python get_ppstructure_models.py
```
该脚本会自动下载以下模型并转换为 ONNX 格式，保存在 `onnxocr/models/ppstructure/` 目录下：
- Layout: Picodet-LCNet (CDLA dataset)
- Table: SLANet (V2)

## 3. 推理代码
新增了以下核心模块：
- `onnxocr/predict_layout.py`: 版面分析预测器
- `onnxocr/predict_table.py`: 表格结构预测器
- `onnxocr/predict_structure.py`: 串联 Layout 和 Table 的系统
- `onnxocr/onnx_structure.py`: 对外 API 封装

**Python 调用示例**：
```python
import cv2
from onnxocr.onnx_structure import ONNXStructure

# 初始化（需先下载模型）
# 确保 onnxocr/models/ppstructure/ 下有转换好的 layout.onnx 和 table.onnx
engine = ONNXStructure(use_gpu=False)

# 读取图片
img = cv2.imread('path/to/image.jpg')

# 推理
results = engine(img)

# 打印结果
for region in results:
    print(f"Type: {region['type']}, Box: {region['bbox']}")
    if region['type'] == 'table':
        print(f"HTML: {region['html']}")
    else:
        print(f"Text: {region.get('text', '')}")
```

## 4. API 接口
服务启动后 (`python app-service.py`)，新增 `/ocr/structure` 接口。

**请求**：
- Method: `POST`
- URL: `http://localhost:5005/ocr/structure`
- Body (JSON):
  ```json
  {
      "image": "Base64 encoded image string..."
  }
  ```

**响应**：
```json
{
    "processing_time": 0.5,
    "results": [
        {
            "type": "title",
            "bbox": [x1, y1, x2, y2],
            "score": 0.9,
            "text": "..."
        },
        {
            "type": "table",
            "bbox": [x1, y1, x2, y2],
            "html": "<table>...</table>",
            "cell_bbox": [[cx1, cy1, cx2, cy2], ...]
        }
    ]
}
```
