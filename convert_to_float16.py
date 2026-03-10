#!/usr/bin/env python3
"""
Convert ONNX models to Float16 format using ONNX Runtime transformers.
This is the most reliable method that ensures type consistency.
"""

import os
import shutil
import onnx
from pathlib import Path

def convert_to_fp16_onnxruntime(input_path: str, output_path: str, load_external: bool = False):
    """
    Convert ONNX model to FP16 using ONNX Runtime's transformer.
    This ensures proper type handling and compatibility.
    """
    try:
        from onnxruntime.transformers.float16 import convert_float_to_float16
        has_ort_transformer = True
    except ImportError:
        has_ort_transformer = False
    
    input_path = Path(input_path)
    output_path = Path(output_path)
    model_name = output_path.stem
    
    print(f"--- Converting {input_path.name} to FP16 ---")
    
    if not has_ort_transformer:
        print("  ERROR: onnxruntime transformers not available")
        print("  Please install: pip install onnxruntime-tools")
        return
    
    # Load model
    if load_external:
        print(f"  Loading model with external data...")
        original_dir = os.getcwd()
        os.chdir(input_path.parent)
        try:
            model = onnx.load(input_path.name, load_external_data=True)
        finally:
            os.chdir(original_dir)
    else:
        print(f"  Loading model...")
        model = onnx.load(str(input_path))
    
    print(f"  Loaded ({len(model.graph.initializer)} initializers)")
    
    # Convert using ORT transformer
    print(f"  Converting to FP16 with ORT transformer...")
    model_fp16 = convert_float_to_float16(
        model,
        keep_io_types=True,  # Keep model I/O in FP32
        disable_shape_infer=False
    )
    
    print(f"  Conversion complete")
    
    # Clean up existing files
    if output_path.exists():
        output_path.unlink()
    weights_file = output_path.parent / f"{model_name}.weights"
    if weights_file.exists():
        weights_file.unlink()
    
    # Save
    print(f"  Saving...")
    if load_external:
        original_dir = os.getcwd()
        os.chdir(output_path.parent)
        try:
            onnx.save(
                model_fp16,
                output_path.name,
                save_as_external_data=True,
                all_tensors_to_one_file=True,
                location=f"{model_name}.weights",
                size_threshold=1024,
            )
        finally:
            os.chdir(original_dir)
        
        if weights_file.exists():
            weights_size = weights_file.stat().st_size / (1024*1024)
            print(f"✓ Saved: {output_path.name} + {weights_file.name} ({weights_size:.2f} MB)")
    else:
        onnx.save(model_fp16, str(output_path))
        model_size = output_path.stat().st_size / (1024*1024)
        print(f"✓ Saved: {output_path.name} ({model_size:.2f} MB)")
    
    print()

def convert_to_fp16_quantize(input_path: str, output_path: str, load_external: bool = False):
    """
    Alternative: Use ONNX quantization to convert to FP16.
    This is the most compatible approach.
    """
    try:
        from onnxruntime.quantization import quantize_dynamic, QuantType
        has_quantization = True
    except ImportError:
        has_quantization = False
    
    input_path = Path(input_path)
    output_path = Path(output_path)
    
    print(f"--- Converting {input_path.name} to FP16 (via quantization) ---")
    
    if not has_quantization:
        print("  ERROR: onnxruntime quantization not available")
        return
    
    print(f"  Quantizing to FP16...")
    
    # For models with external data, we need to preprocess
    if load_external:
        # First load and save as a single file temporarily
        temp_path = output_path.parent / f"temp_{input_path.name}"
        
        original_dir = os.getcwd()
        os.chdir(input_path.parent)
        try:
            model = onnx.load(input_path.name, load_external_data=True)
        finally:
            os.chdir(original_dir)
        
        onnx.save(model, str(temp_path))
        input_to_quantize = str(temp_path)
    else:
        input_to_quantize = str(input_path)
    
    try:
        quantize_dynamic(
            input_to_quantize,
            str(output_path),
            weight_type=QuantType.QUInt8,  # Unfortunately FP16 quantization is limited
        )
        print(f"✓ Saved: {output_path.name}")
    except Exception as e:
        print(f"  ERROR: {e}")
    finally:
        if load_external and temp_path.exists():
            temp_path.unlink()
    
    print()

def convert_simple_cast(input_path: str, output_path: str, load_external: bool = False):
    """
    Simple conversion: Just cast the weight tensors to FP16.
    Most compatible but requires manual Cast nodes in the graph.
    """
    import numpy as np
    from onnx import numpy_helper, TensorProto, helper
    
    input_path = Path(input_path)
    output_path = Path(output_path)
    model_name = output_path.stem
    
    print(f"--- Converting {input_path.name} to FP16 (Simple Cast) ---")
    
    # Load model
    if load_external:
        print(f"  Loading model with external data...")
        original_dir = os.getcwd()
        os.chdir(input_path.parent)
        try:
            model = onnx.load(input_path.name, load_external_data=True)
        finally:
            os.chdir(original_dir)
    else:
        print(f"  Loading model...")
        model = onnx.load(str(input_path))
    
    print(f"  Loaded ({len(model.graph.initializer)} initializers)")
    
    # Convert initializers to FP16
    print(f"  Converting weights to FP16...")
    
    # Track which initializers were converted
    converted_names = set()
    new_initializers = []
    
    for init in model.graph.initializer:
        if init.data_type == TensorProto.FLOAT:
            # Convert to FP16
            arr = numpy_helper.to_array(init)
            arr_fp16 = arr.astype(np.float16)
            new_init = numpy_helper.from_array(arr_fp16, init.name)
            new_initializers.append(new_init)
            converted_names.add(init.name)
        else:
            new_initializers.append(init)
    
    # Clear and replace initializers
    del model.graph.initializer[:]
    model.graph.initializer.extend(new_initializers)
    
    # Add Cast nodes after FP16 initializers to convert them back to FP32 for ops
    print(f"  Adding Cast nodes for type compatibility...")
    
    new_nodes = []
    cast_counter = 0
    
    for node in model.graph.node:
        # Check if any inputs are converted initializers
        modified_inputs = []
        for input_name in node.input:
            if input_name in converted_names:
                # Add a Cast node
                cast_output = f"{input_name}_fp32_cast"
                cast_node = helper.make_node(
                    'Cast',
                    inputs=[input_name],
                    outputs=[cast_output],
                    to=TensorProto.FLOAT,  # Cast to FP32
                    name=f"cast_fp16_to_fp32_{cast_counter}"
                )
                new_nodes.append(cast_node)
                modified_inputs.append(cast_output)
                cast_counter += 1
            else:
                modified_inputs.append(input_name)
        
        # Update node inputs
        del node.input[:]
        node.input.extend(modified_inputs)
        new_nodes.append(node)
    
    # Replace nodes
    del model.graph.node[:]
    model.graph.node.extend(new_nodes)
    
    print(f"  Added {cast_counter} Cast nodes")
    
    # Clean up existing files
    if output_path.exists():
        output_path.unlink()
    weights_file = output_path.parent / f"{model_name}.weights"
    if weights_file.exists():
        weights_file.unlink()
    
    # Save
    print(f"  Saving...")
    if load_external:
        original_dir = os.getcwd()
        os.chdir(output_path.parent)
        try:
            onnx.save(
                model,
                output_path.name,
                save_as_external_data=True,
                all_tensors_to_one_file=True,
                location=f"{model_name}.weights",
                size_threshold=1024,
            )
        finally:
            os.chdir(original_dir)
        
        if weights_file.exists():
            weights_size = weights_file.stat().st_size / (1024*1024)
            print(f"✓ Saved: {output_path.name} + {weights_file.name} ({weights_size:.2f} MB)")
    else:
        onnx.save(model, str(output_path))
        model_size = output_path.stat().st_size / (1024*1024)
        print(f"✓ Saved: {output_path.name} ({model_size:.2f} MB)")
    
    print()

def get_total_size(base_path: Path, check_external: bool = False) -> int:
    """Calculate total size including external weights."""
    total = 0
    
    if base_path.exists():
        total += base_path.stat().st_size
    else:
        return 0
    
    if check_external:
        weights_file = base_path.parent / f"{base_path.stem}.weights"
        if weights_file.exists():
            total += weights_file.stat().st_size
        else:
            parent_dir = base_path.parent
            for weight_file in parent_dir.glob("*.weight"):
                total += weight_file.stat().st_size
            for weight_file in parent_dir.glob("Constant_*"):
                total += weight_file.stat().st_size
    
    return total

def main():
    source_dir = Path("content")
    output_dir = Path("float16_onnx")
    output_dir.mkdir(exist_ok=True)
    
    print("="*70)
    print("ONNX FP32 to FP16 Conversion")
    print("Method: Simple Cast (Most Compatible)")
    print("="*70)
    print()
    
    models = [
        ("encoder", True),
        ("decoder", False),
        ("joiner", False),
    ]
    
    # Convert models using the simple cast method (most compatible)
    for model_name, has_external_data in models:
        input_path = source_dir / f"{model_name}.onnx"
        output_path = output_dir / f"{model_name}.onnx"
        
        if input_path.is_file():
            try:
                convert_simple_cast(
                    str(input_path),
                    str(output_path),
                    load_external=has_external_data
                )
            except Exception as e:
                print(f"❌ Error converting {model_name}: {e}")
                import traceback
                traceback.print_exc()
                print()
        else:
            print(f"⚠ Warning: {input_path} not found")
            print()
    
    # Copy support files
    tokens_src = source_dir / "tokens.txt"
    if tokens_src.is_file():
        shutil.copy(tokens_src, output_dir / "tokens.txt")
        print(f"✓ Copied tokens.txt\n")
    
    # Size comparison
    print("="*70)
    print("SIZE COMPARISON")
    print("="*70)
    print(f"{'Model':<12} {'Original':<15} {'FP16':<15} {'Reduction':<15}")
    print("-"*70)
    
    total_orig = 0
    total_fp16 = 0
    
    for model_name, has_external_data in models:
        orig_onnx = source_dir / f"{model_name}.onnx"
        fp16_onnx = output_dir / f"{model_name}.onnx"
        
        if orig_onnx.is_file():
            orig_total = get_total_size(orig_onnx, check_external=has_external_data)
            fp16_total = get_total_size(fp16_onnx, check_external=has_external_data) if fp16_onnx.is_file() else 0
            
            total_orig += orig_total
            total_fp16 += fp16_total
            
            reduction = ((orig_total - fp16_total) / orig_total * 100) if orig_total > 0 else 0
            
            print(f"{model_name:<12} {orig_total/(1024*1024):>8.2f} MB    {fp16_total/(1024*1024):>8.2f} MB    {reduction:>6.1f}%")
    
    print("-"*70)
    total_reduction = ((total_orig - total_fp16) / total_orig * 100) if total_orig > 0 else 0
    print(f"{'TOTAL':<12} {total_orig/(1024*1024):>8.2f} MB    {total_fp16/(1024*1024):>8.2f} MB    {total_reduction:>6.1f}%")
    print("="*70)
    print(f"\n✓ Conversion complete!")
    print(f"✓ Output: {output_dir.absolute()}")
    print(f"\nThis method stores weights in FP16 and adds Cast nodes to FP32")
    print(f"for computation, ensuring full compatibility with ONNX Runtime.")

if __name__ == "__main__":
    main()