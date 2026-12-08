import argparse
import os

from inference_core import IBISAgentInference


def main():
    parser = argparse.ArgumentParser(description="IBISAgent Multi-turn Interactive Segmentation")
    parser.add_argument("--image", type=str, required=True, help="Path to the input medical image")
    parser.add_argument("--prompt", type=str, required=True, help="User text prompt, e.g., 'Is there a colon tumor in this image?'")
    parser.add_argument("--mllm_path", type=str, default="infer/models/mllm", help="Path to the Qwen2.5-VL model")
    parser.add_argument("--sam2_path", type=str, default="infer/models/sam2/sam2_hiera_large.pt", help="Path to local SAM2 checkpoint (.pt), or HuggingFace model id")
    parser.add_argument("--max_turns", type=int, default=20, help="Maximum number of iterations")
    parser.add_argument("--use_history", type=int, default=1, help="Whether to use chat history (1 for True, 0 for False). Default is True.")
    parser.add_argument("--output_dir", type=str, default="./outputs", help="Directory to save the step-by-step results")

    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    print("=" * 60)
    print(">>> Initializing Models (This may take a while)...")
    print("=" * 60)

    inferencer = IBISAgentInference(
        mllm_path=args.mllm_path,
        sam2_path=args.sam2_path,
        max_turns=args.max_turns,
        use_history=bool(args.use_history),
    )

    print("\n" + "=" * 60)
    print(f">>> Starting Multi-turn Inference (Max turns: {args.max_turns})")
    print(f"User Prompt: {args.prompt}")
    print("=" * 60)

    result = inferencer.run_single(
        image_path=args.image,
        prompt=args.prompt,
        output_dir=args.output_dir,
        save_intermediate=True,
    )

    print("\n" + "=" * 60)
    print(">>> Inference Complete.")
    print(f"Clicks: {result['num_clicks']}, Terminated: {result['terminated']}")
    print(f"Final segmentation saved to: {os.path.join(args.output_dir, 'final_segmentation.png')}")
    print("=" * 60)


if __name__ == "__main__":
    main()
