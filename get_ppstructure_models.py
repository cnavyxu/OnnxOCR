import os
import subprocess
import sys

def run_command(cmd):
    print(f"Running: {cmd}")
    subprocess.check_call(cmd, shell=True)

def main():
    print("Setting up PP-Structure Models for ONNX Runtime...")
    print("This script requires 'wget', 'tar', and 'paddle2onnx'.")
    
    try:
        import paddle2onnx
    except ImportError:
        print("Warning: paddle2onnx is not installed. Please install it via: pip install paddle2onnx")
    
    # Base directory
    base_dir = os.path.dirname(os.path.abspath(__file__))
    models_dir = os.path.join(base_dir, "onnxocr/models/ppstructure")
    layout_dir = os.path.join(models_dir, "layout")
    table_dir = os.path.join(models_dir, "table")
    
    os.makedirs(layout_dir, exist_ok=True)
    os.makedirs(table_dir, exist_ok=True)
    
    # 1. Layout Model (Picodet - CDLA - Chinese/English common)
    layout_url = "https://paddleocr.bj.bcebos.com/ppstructure/models/layout/picodet_lcnet_x1_0_fgd_layout_cdla_infer.tar"
    layout_tar = os.path.join(layout_dir, "layout.tar")
    if not os.path.exists(layout_tar):
        print("Downloading Layout Model...")
        run_command(f"wget -O {layout_tar} {layout_url}")
        run_command(f"tar -xf {layout_tar} -C {layout_dir}")
    
    # 2. Table Model (SLANet - Chinese)
    table_url = "https://paddleocr.bj.bcebos.com/ppstructure/models/slanet/ch_ppstructure_mobile_v2.0_SLANet_infer.tar"
    table_tar = os.path.join(table_dir, "table.tar")
    if not os.path.exists(table_tar):
        print("Downloading Table Model...")
        run_command(f"wget -O {table_tar} {table_url}")
        run_command(f"tar -xf {table_tar} -C {table_dir}")
    
    # 3. Export to ONNX
    print("Converting Models to ONNX... (Ensure paddle2onnx is installed)")
    
    # Layout
    layout_src = os.path.join(layout_dir, "picodet_lcnet_x1_0_fgd_layout_cdla_infer")
    layout_onnx = os.path.join(layout_dir, "layout.onnx")
    if not os.path.exists(layout_onnx):
        cmd = (f"paddle2onnx --model_dir {layout_src} "
               f"--model_filename inference.pdmodel "
               f"--params_filename inference.pdiparams "
               f"--save_file {layout_onnx} "
               f"--opset_version 11 "
               f"--enable_onnx_checker True "
               f"--input_shape_dict \"{{'image':[1,3,608,800]}}\"")
        run_command(cmd)
        
    # Table
    table_src = os.path.join(table_dir, "ch_ppstructure_mobile_v2.0_SLANet_infer")
    table_onnx = os.path.join(table_dir, "table.onnx")
    if not os.path.exists(table_onnx):
        cmd = (f"paddle2onnx --model_dir {table_src} "
               f"--model_filename inference.pdmodel "
               f"--params_filename inference.pdiparams "
               f"--save_file {table_onnx} "
               f"--opset_version 11 "
               f"--enable_onnx_checker True "
               f"--input_shape_dict \"{{'image':[1,3,488,488]}}\"")
        run_command(cmd)

    # 4. Create/Download Dictionaries
    layout_dict_path = os.path.join(layout_dir, "layout_dict.txt")
    if not os.path.exists(layout_dict_path):
        with open(layout_dict_path, "w") as f:
            # CDLA dataset labels
            labels = ["text", "title", "figure", "figure_caption", "table", "table_caption", "header", "footer", "reference", "equation"]
            f.write("\n".join(labels))
            
    table_dict_path = os.path.join(table_dir, "table_structure_dict.txt")
    if not os.path.exists(table_dict_path):
        print("Downloading Table Dictionary...")
        dict_url = "https://raw.githubusercontent.com/PaddlePaddle/PaddleOCR/release/2.6/ppocr/utils/dict/table_structure_dict_ch.txt"
        run_command(f"wget -O {table_dict_path} {dict_url}")

    print("All done. Models and dictionaries are ready.")

if __name__ == "__main__":
    main()
