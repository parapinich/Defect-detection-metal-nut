"""
Main entry point for Defect Detection AI.
Provides commands for: prepare dataset, train model, evaluate, start API.
"""
import argparse
import sys
from pathlib import Path

# Add project root to path
ROOT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_DIR))


def main():
    parser = argparse.ArgumentParser(
        description="Defect Detection AI — Metal Nut Quality Control",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run.py prepare          # Prepare dataset
  python run.py train            # Train model (50 epochs)
  python run.py train --epochs 5 # Quick training
  python run.py eval             # Evaluate model
  python run.py predict img.png  # Predict single image
  python run.py serve            # Start API server
  python run.py all              # Prepare + Train + Serve
        """
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Prepare dataset
    prep_parser = subparsers.add_parser("prepare", help="Prepare dataset for training")
    prep_parser.add_argument("--no-preprocess", action="store_true")
    prep_parser.add_argument("--val-split", type=float, default=0.3)
    prep_parser.add_argument("--clean", action="store_true")

    # Train
    train_parser = subparsers.add_parser("train", help="Train defect detection model")
    train_parser.add_argument("--epochs", type=int, default=50)
    train_parser.add_argument("--batch-size", type=int, default=16)
    train_parser.add_argument("--image-size", type=int, default=224)
    train_parser.add_argument("--resume", action="store_true")

    # Evaluate
    eval_parser = subparsers.add_parser("eval", help="Evaluate trained model")
    eval_parser.add_argument("--model", type=str, default=None)

    # Predict
    pred_parser = subparsers.add_parser("predict", help="Run prediction on image")
    pred_parser.add_argument("image", type=str, nargs="?", default=None)
    pred_parser.add_argument("--model", type=str, default=None)

    # Serve API
    serve_parser = subparsers.add_parser("serve", help="Start FastAPI server")
    serve_parser.add_argument("--host", type=str, default="0.0.0.0")
    serve_parser.add_argument("--port", type=int, default=8000)

    # All
    all_parser = subparsers.add_parser("all", help="Prepare → Train → Serve")
    all_parser.add_argument("--epochs", type=int, default=50)

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        return

    if args.command == "prepare":
        from src.prepare_dataset import prepare_dataset, clean_dataset
        if args.clean:
            clean_dataset()
        prepare_dataset(val_split=args.val_split, preprocess=not args.no_preprocess)

    elif args.command == "train":
        from src.train import train
        train(epochs=args.epochs, batch_size=args.batch_size, image_size=args.image_size, resume=args.resume)

    elif args.command == "eval":
        from src.train import evaluate
        evaluate(model_path=args.model)

    elif args.command == "predict":
        from src.predict import run_demo
        run_demo(args.image)

    elif args.command == "serve":
        import uvicorn
        print("🚀 Starting Defect Detection API...")
        print(f"   http://{args.host}:{args.port}")
        print(f"   Swagger UI: http://localhost:{args.port}/docs")
        uvicorn.run("api.main:app", host=args.host, port=args.port, reload=True)

    elif args.command == "all":
        from src.prepare_dataset import prepare_dataset
        from src.train import train
        import uvicorn

        print("🚀 Running Full Pipeline: Prepare → Train → Serve\n")
        prepare_dataset()
        train(epochs=args.epochs)

        print("\n🌐 Starting API server...")
        uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=True)


if __name__ == "__main__":
    main()
