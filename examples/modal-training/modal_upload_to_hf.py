"""Upload all checkpoint directories from Modal volume to HuggingFace private repos.

Usage:
    modal run scripts/modal_upload_to_hf.py

This will:
1. Scan gliner2-checkpoints volume for all experiment directories
2. Skip empty experiments (no model content)
3. Upload each to arthrod/pii-{experiment_name} as a private repo
4. Print a summary of all uploads
"""

import modal

app = modal.App('upload-checkpoints-to-hf')

upload_image = (
    modal.Image.debian_slim(python_version='3.12')
    .pip_install('huggingface_hub[hf_xet]>=0.27.0', 'hf-transfer>=0.1.8')
    .env({'HF_HUB_ENABLE_HF_TRANSFER': '1'})
)

checkpoint_vol = modal.Volume.from_name('gliner2-checkpoints', create_if_missing=False)


@app.function(
    image=upload_image,
    volumes={'/checkpoints': checkpoint_vol},
    secrets=[modal.Secret.from_name('hf-secret')],
    timeout=4 * 60 * 60,  # 4 hours
    cpu=8.0,
    memory=32768,  # 32 GB RAM
)
def upload_all():
    """Upload all checkpoint directories to HuggingFace."""
    import json
    import os
    from pathlib import Path

    from huggingface_hub import HfApi, create_repo

    hf_token = os.environ.get('HF_TOKEN') or os.environ.get('HUGGING_FACE_HUB_TOKEN')
    if not hf_token:
        raise RuntimeError('No HF token found in environment')

    api = HfApi(token=hf_token)
    checkpoint_root = Path('/checkpoints')

    # Find all experiment directories
    experiments = sorted([d for d in checkpoint_root.iterdir() if d.is_dir()])
    print(f'Found {len(experiments)} experiment directories')

    results = []

    for exp_dir in experiments:
        exp_name = exp_dir.name
        model_dir = exp_dir / 'model'

        # Check if there's actual content
        if not model_dir.exists():
            print(f'[SKIP] {exp_name} — no model/ directory')
            results.append({'name': exp_name, 'status': 'skipped', 'reason': 'no model dir'})
            continue

        # Check for non-empty model dir
        model_contents = list(model_dir.iterdir()) if model_dir.exists() else []
        if not model_contents:
            print(f'[SKIP] {exp_name} — model/ directory is empty')
            results.append({'name': exp_name, 'status': 'skipped', 'reason': 'empty model dir'})
            continue

        # Count checkpoints
        checkpoints = [
            d for d in model_contents if d.is_dir() and ('checkpoint' in d.name or d.name in ('best', 'final'))
        ]
        total_files = sum(1 for _ in exp_dir.rglob('*') if _.is_file())
        total_size_mb = sum(f.stat().st_size for f in exp_dir.rglob('*') if f.is_file()) / 1e6

        print(f'\n{"=" * 70}')
        print(f'[UPLOAD] {exp_name}')
        print(f'  Checkpoints: {len(checkpoints)}, Files: {total_files}, Size: {total_size_mb:.0f} MB')

        repo_id = f'arthrod/pii-{exp_name}'

        try:
            # Create private repo
            create_repo(repo_id, private=True, token=hf_token, exist_ok=True, repo_type='model')
            print(f'  Repo: https://huggingface.co/{repo_id}')

            # Upload entire experiment directory
            api.upload_folder(
                folder_path=str(exp_dir),
                repo_id=repo_id,
                repo_type='model',
                commit_message=f'Upload checkpoints from Modal: {exp_name}',
            )

            print(f'  [OK] Uploaded {total_size_mb:.0f} MB to {repo_id}')
            results.append({
                'name': exp_name,
                'status': 'uploaded',
                'repo': repo_id,
                'checkpoints': len(checkpoints),
                'files': total_files,
                'size_mb': round(total_size_mb, 1),
            })

        except Exception as e:
            print(f'  [ERROR] {e}')
            results.append({'name': exp_name, 'status': 'error', 'error': str(e)})

    # Summary
    print(f'\n{"=" * 70}')
    print('UPLOAD SUMMARY')
    print(f'{"=" * 70}')

    uploaded = [r for r in results if r['status'] == 'uploaded']
    skipped = [r for r in results if r['status'] == 'skipped']
    errors = [r for r in results if r['status'] == 'error']

    print(f'Uploaded: {len(uploaded)}')
    for r in uploaded:
        print(f'  {r["repo"]} — {r["checkpoints"]} checkpoints, {r["size_mb"]} MB')

    print(f'\nSkipped: {len(skipped)}')
    for r in skipped:
        print(f'  {r["name"]} — {r["reason"]}')

    if errors:
        print(f'\nErrors: {len(errors)}')
        for r in errors:
            print(f'  {r["name"]} — {r["error"]}')

    # Save summary
    summary_path = Path('/checkpoints/upload_summary.json')
    summary_path.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print('\nSummary saved to volume: upload_summary.json')

    return results


@app.local_entrypoint()
def main():
    results = upload_all.remote()
    print(f'\nDone! {len([r for r in results if r["status"] == "uploaded"])} experiments uploaded to HuggingFace.')
