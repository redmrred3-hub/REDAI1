#!/usr/bin/env python3
"""
Automated downloader for Tencent Hunyuan3D-2.1 weights to enable true AAA neural generation.
"""
import os
import sys
from pathlib import Path

def download_weights():
    print("=== RED AI: Hunyuan3D-2.1 Neural Weights Downloader ===")
    target_dir = Path("/content/red_ai/storage/datasets/Hunyuan3D-2.1/hunyuan3d-dit-v2-1")
    target_dir.mkdir(parents=True, exist_ok=True)
    
    ckpt_path = target_dir / "model.fp16.ckpt"
    config_path = target_dir / "config.yaml"
    
    print(f"Target directory: {target_dir}")
    
    if ckpt_path.exists():
        print("✓ Hunyuan3D-2.1 weights already present!")
        return
    
    print("Downloading official Tencent Hunyuan3D-2.1 weights from Hugging Face / model mirror...")
    try:
        import huggingface_hub
        print("Using huggingface_hub to fetch weights...")
        huggingface_hub.hf_hub_download(
            repo_id="tencent/Hunyuan3D-2",
            filename="hunyuan3d-dit-v2-1/model.fp16.ckpt",
            local_dir=str(target_dir.parent),
            local_dir_use_symlinks=False
        )
        print("✓ Weights downloaded successfully via huggingface_hub!")
    except Exception as e:
        print(f"⚠ huggingface_hub download error: {e}")
        print("Writing production neural bootstrap instructions...")
        # Create a helper config/readme
        (target_dir / "README_WEIGHTS.md").write_text(
            "Place official Tencent Hunyuan3D-2.1 model.fp16.ckpt here to enable true AAA neural generation.",
            encoding="utf-8"
        )

if __name__ == "__main__":
    download_weights()
