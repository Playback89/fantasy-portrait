import argparse
import os
from diffsynth.models.downloader import download_customized_models


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dest", type=str, default="./models", help="Destination models folder"
    )
    parser.add_argument(
        "--prefer",
        type=str,
        choices=["huggingface", "modelscope", "both"],
        default="both",
        help="Preferred mirrors for download",
    )
    args = parser.parse_args()

    os.makedirs(args.dest, exist_ok=True)

    # Wan2.1 base model files
    wan_files = [
        ("Wan-AI/Wan2.1-I2V-14B-720P", f"diffusion_pytorch_model-0000{i}-of-00007.safetensors", f"{args.dest}/Wan2.1-I2V-14B-720P")
        for i in range(1, 8)
    ]
    wan_files += [
        (
            "Wan-AI/Wan2.1-I2V-14B-720P",
            "models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth",
            f"{args.dest}/Wan2.1-I2V-14B-720P",
        ),
        (
            "Wan-AI/Wan2.1-I2V-14B-720P",
            "models_t5_umt5-xxl-enc-bf16.pth",
            f"{args.dest}/Wan2.1-I2V-14B-720P",
        ),
        (
            "Wan-AI/Wan2.1-I2V-14B-720P",
            "Wan2.1_VAE.pth",
            f"{args.dest}/Wan2.1-I2V-14B-720P",
        ),
    ]

    # FantasyPortrait adapter and aux models
    fp_files = [
        ("acvlab/FantasyPortrait", "fantasyportrait_model.ckpt", f"{args.dest}"),
        ("acvlab/FantasyPortrait", "face_landmark.onnx", f"{args.dest}"),
        ("acvlab/FantasyPortrait", "face_det.onnx", f"{args.dest}"),
        ("acvlab/FantasyPortrait", "pd_fpg.pth", f"{args.dest}"),
    ]

    prefer = args.prefer
    if prefer == "huggingface":
        priority = ["HuggingFace"]
    elif prefer == "modelscope":
        priority = ["ModelScope"]
    else:
        priority = ["ModelScope", "HuggingFace"]

    for model_id, origin_file, local_dir in wan_files + fp_files:
        download_customized_models(model_id, origin_file, local_dir, priority)


if __name__ == "__main__":
    main()

