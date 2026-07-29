import os
from huggingface_hub import HfApi, login


def upload_model():
    # Token should be provided via environment variable or huggingface-cli login
    token = os.environ.get("HF_TOKEN")
    repo_id = "deepakj111/tiny-shakespeare-gpt"

    print("Logging into Hugging Face...")
    login(token=token)

    api = HfApi()

    print(f"Creating repository {repo_id} if it doesn't exist...")
    api.create_repo(repo_id=repo_id, exist_ok=True, private=False)

    files_to_upload = [
        ("out/model.safetensors", "model.safetensors"),
        ("out/ckpt_meta.pt", "ckpt_meta.pt"),
        ("out/loss_curve.png", "loss_curve.png"),
        ("hf_model_card.md", "README.md"),
    ]

    for local_path, repo_path in files_to_upload:
        if os.path.exists(local_path):
            print(f"Uploading {local_path} to {repo_path}...")
            api.upload_file(
                path_or_fileobj=local_path,
                path_in_repo=repo_path,
                repo_id=repo_id,
                repo_type="model",
            )
        else:
            print(f"Warning: {local_path} not found. Skipping.")

    print("Upload complete!")


if __name__ == "__main__":
    upload_model()
