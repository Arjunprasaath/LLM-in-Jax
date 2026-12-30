import modal

REPO_URL = "https://github.com/Arjunprasaath/LLM-in-Jax"
HF_DATA_REPO = "ArjunPrasaath/llm-in-jax-12-30-2026"
GPU = "H100"

data_vol = modal.Volume.from_name("llm-data", create_if_missing = True)
runs_vol = modal.Volume.from_name("llm-runs", create_if_missing = True)

image = (
    modal.Image.debian_slim(python_version = "3.12").apt_install("git")
    .uv_pip_install("torch==2.14.1", index_url = "https://download.pytorch.org/whl/cpu")
    .uv_pip_install(
        "jax[cuda13]==0.12.1", "flax==0.12.12", "optax==0.2.8", "grain==0.2.18",
        "orbax-checkpoint==0.12.1", "lighteval==0.13.0", "datasets==5.0.1",
        "tokenizers==0.23.2", "tensorboard==2.21.0", "matplotlib==3.11.0",
        "numpy==2.5.0", "pyyaml==6.0.3", "huggingface_hub==1.33.0", "hf-xet==1.6.0",
    )
    .env({"HF_HOME": "/data/hf_cache", "HF_XET_HIGH_PERFORMANCE": "1", "PYTHONUNBUFFERED": "1"})
)

app = modal.App("llm-in-jax", image = image)

R3Y = {
    "model_training_1": {
        "version": "R3y_MoE(sandwich)_sparse_SwiGLUexpert_16e_top4_weightdecay_0.1_PeriNorm_DepthScaled_LearnedQKNorm_Muon_lr8e-3"
    },
    "MoE": {
        "num_experts": 16,
        "top_k": 4,
        "expert_d_ff": 352
    },
}
SMOKE = {
    "max_steps": 300,
    "training_interval": 50,
    "eval_interval": 200,
    "checkpoint_interval": 300,
    "lighteval_interval": 300
}

@app.function(volumes = {"/data": data_vol}, secrets = [modal.Secret.from_name("huggingface-secret")], cpu = 4, memory = 8192, timeout = 2 * 60 * 60)
def fetch_data():
    from huggingface_hub import snapshot_download
    snapshot_download(HF_DATA_REPO, repo_type = "dataset", local_dir = "/data")
    data_vol.commit()

@app.function(gpu = GPU, cpu = 8, memory = 32768, timeout = 6 * 60 * 60, volume = {"/data": data_vol, "/runs": runs_vol},)
def train(git_ref: str, overrides: dict, script: str = "training_moe.py"):
    import os, time, subprocess, yaml
    from pathlib import Path

    # getting the code
    repo = Path("/root/LLM-in-Jax")
    url = REPO_URL
    subprocess.run(["git", "init", "-q", str(repo)], check = True)
    subprocess.run(["git", "-C", str(repo), "fetch", "-q", "FETCH_HEAD"], check = True)
    commit = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output = True, text = true).stdout.strip()
    print(f"Running commit: {commit}")

    # point the paths the code expects
    src = repo / "src"
    (repo / "data_bin").symlink_to("/data/data_bin")
    (repo / "final_tokenizer_32k").symlink_to("/data/final_tokenizer_32k")
    for d in ["checkpoints", "logs", "eval_results"]:
        Path("/runs", d).mkdir(parents = True, exist_ok = True)
        (src / d).symlink_to(f"/runs/{d}")
    
    # apply overrides
    cfg_path = src / "config.yaml"
    cfg = yaml.safe_load(cfg_path.read_text())
    for section, values in overrides.items():
        cfg[section].update(values)
    t = cfg["model_training_1"]
    ckpt_dir = Path("/runs/checkpoints") / f"checkpoint_{t['batch_size']}_{t["version"]}"
    t["resume"] = any(ckpt_dir.glob("step_*"))
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys = False))

    # record what run
    ckpt_dir.mkdir(parents = True, exist_ok = True)
    (ckpt_dir / f"run_info_{int(time.time())}.yaml").write_text(yaml.safe_dump({"commit": commit, "gpu": gpu, "config": cfg}, sort_keys = False))

    # train
    try:
        subprocess.run(["python", script], cwd = src, check = True)
    finally:
        runs_vol.commit()

@app.local_entrypoint()
def main(git_ref: str = "main", smoke: bool = False):
    overrides = {
        k: dict(v) for k, v in R3Y.items()
    }
    if smoke:
        overrides["model_training_1"].update(SMOKE)
        overrides["model_training_1"]["version"] += "_smoke"
    train.spawn(git_ref, overrides).get()