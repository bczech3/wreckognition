import argparse
from src.evaluation.stacked_eval import stacked_evaluate


def main():
    parser = argparse.ArgumentParser(description="Wreckognition stacked evaluation")
    parser.add_argument("--stage1-ckpt", type=str, required=True, help="Stage-1 localizer checkpoint")
    parser.add_argument("--stage2-ckpt", type=str, required=True, help="Stage-2 damage classifier checkpoint")
    parser.add_argument("--data-dir", type=str, required=True, help="Path to data directory (images + masks)")
    parser.add_argument("--output-dir", type=str, default="eval_results", help="Output directory")
    parser.add_argument("--crop-size", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args()

    stacked_evaluate(
        stage1_ckpt=args.stage1_ckpt,
        stage2_ckpt=args.stage2_ckpt,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        crop_size=args.crop_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )


if __name__ == "__main__":
    main()
