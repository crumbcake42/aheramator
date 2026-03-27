import argparse
from src.settings import initialize_settings
from src.pipeline import run_pipeline


def main():
    parser = argparse.ArgumentParser(description="AHERA PDF Table Extractor")

    parser.add_argument("input", help="Path to the PDF file")
    parser.add_argument(
        "--config", default="configs/default.yaml", help="Path to YAML config profile"
    )
    parser.add_argument(
        "--dry-run",
        default=False,
        help="If dry run, script will stop after initial pdf processing so image handling can be debugged",
    )

    args = parser.parse_args()

    # 1. Load the frozen config instance
    initialize_settings(args.config)

    # 2. Execute the pipeline with that specific config
    print(f"Starting pipeline with profile: {args.config}")
    results = run_pipeline(args.input)

    print(f"Processed {len(results)} table sections.")


if __name__ == "__main__":
    main()
