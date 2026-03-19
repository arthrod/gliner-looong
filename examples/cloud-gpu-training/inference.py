"""GLiNER inference script — auto-detects local checkpoints or downloads from HF Hub."""
import argparse
from pathlib import Path
from gliner import GLiNER


def find_best_checkpoint(local_dir: str):
    """Find the highest-numbered checkpoint in a local directory."""
    p = Path(local_dir)
    if not p.exists():
        return None
    ckpts = sorted(p.glob("checkpoint-*"), key=lambda x: int(x.name.split("-")[1]))
    return str(ckpts[-1]) if ckpts else None


def load_model(hub_repo: str = None, local_dir: str = None):
    """Load GLiNER model: local checkpoint first, then hub, then hub checkpoint subfolder."""
    # 1) Try local checkpoint
    if local_dir:
        ckpt = find_best_checkpoint(local_dir)
        if ckpt:
            print(f"Loading from local checkpoint: {ckpt}")
            return GLiNER.from_pretrained(ckpt)

    if not hub_repo:
        raise ValueError("No local checkpoint found and no hub_repo specified")

    # 2) Try hub root (if repo has gliner_config.json at root)
    try:
        from huggingface_hub import HfApi
        api = HfApi()
        files = api.list_repo_files(hub_repo)
        if "gliner_config.json" in files:
            print(f"Loading from hub root: {hub_repo}")
            return GLiNER.from_pretrained(hub_repo)
    except Exception:
        pass

    # 3) Try hub checkpoint subfolders (find highest checkpoint-N)
    try:
        from huggingface_hub import snapshot_download
        ckpt_dirs = sorted(
            set(f.split("/")[0] for f in files if f.startswith("checkpoint-") and "/" in f),
            key=lambda x: int(x.split("-")[1]),
        )
        if ckpt_dirs:
            best = ckpt_dirs[-1]
            print(f"Loading from hub checkpoint: {hub_repo} / {best}")
            local_path = snapshot_download(
                hub_repo,
                allow_patterns=f"{best}/*",
            )
            return GLiNER.from_pretrained(str(Path(local_path) / best))
    except Exception as e:
        print(f"Error loading from hub: {e}")

    raise RuntimeError(f"Could not load model from {hub_repo}")


def main():
    parser = argparse.ArgumentParser(description="GLiNER inference")
    parser.add_argument("--hub_repo", type=str, default="arthrod/gliner-token-tiny-test")
    parser.add_argument("--local_dir", type=str, default="gliner_logs_token_tiny")
    parser.add_argument("--text", type=str, default="Elon Musk founded SpaceX in Hawthorne, California in 2002.")
    parser.add_argument("--labels", type=str, nargs="+", default=["person", "organization", "location", "date"])
    parser.add_argument("--threshold", type=float, default=0.3)
    args = parser.parse_args()

    model = load_model(hub_repo=args.hub_repo, local_dir=args.local_dir)
    print(f"Model loaded: {model.__class__.__name__}")

    entities = model.predict_entities(args.text, args.labels, threshold=args.threshold)
    print(f"\nText: {args.text}")
    print(f"Labels: {args.labels}")
    print(f"Threshold: {args.threshold}")
    print(f"\nEntities found: {len(entities)}")
    for ent in entities:
        print(f"  {ent['text']:20s}  {ent['label']:15s}  score={ent['score']:.4f}")

    if not entities:
        print("  (no entities found — expected for an untrained tiny model)")


if __name__ == "__main__":
    main()
