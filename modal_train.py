import modal

REPO_URL = "https://github.com/Arjunprasaath/LLM-in-Jax"
HF_DATA_REPO = "ArjunPrasaath/llm-in-jax-12-30-2026"
GPU = "B200"

data_vol = modal.Volume.from_name("llm-data", create_if_missing = True)
runs_vol = modal.Volume.from_name("llm-runs", create_if_missing = True)

fetch_image = (
    modal.Image.debian_slim(python_version = "3.12")
    .uv_pip_install("huggingface_hub==1.33.0", "hf-xet==1.6.0")
    .env({"HF_XET_HIGH_PERFORMANCE": "1"})
)

image = (
    modal.Image.debian_slim(python_version = "3.12").apt_install("git")
    .uv_pip_install("torch==2.14.1", index_url = "https://download.pytorch.org/whl/cpu")
    .uv_pip_install(requirements = ["requirements.txt"])
    .env({"HF_HOME": "/data/hf_cache", "HF_XET_HIGH_PERFORMANCE": "1", "PYTHONUNBUFFERED": "1"})
)

app = modal.App("llm-in-jax", image = image)

SMOKE = {
    "max_steps": 100,
    "training_interval": 50,
    "eval_interval": 100,
    "checkpoint_interval": 100,
    "lighteval_interval": 100
}

R6S_LR = ["2e-3", "4e-3", "8e-3", "2e-2", "4e-2"]
MODEL_S = {   # 84M active / 175M total
    "model_training_1": {"embed_dim": 512, "num_heads": 8, "num_transformer_blocks": 16, "d_ff": 1376},
    "MoE": {"num_experts": 16, "top_k": 4, "expert_d_ff": 352, "layout": "sandwich", "first_k_dense": 4, "moe_every": 2},
}
R6S_SCHEDULE = {
    "max_steps": 25600,
    "warmup_micro_steps": 1280,
    "stable_micro_steps": 19200,
    "decay_micro_steps": 5120,
    "eval_interval": 1280,
    "checkpoint_interval": 6400,
    "lighteval_interval": 25600,
}

R6M_LR = ["1e-3", "2e-3", "4e-3"]
MODEL_M = {   # 204M active / 489M total
    "model_training_1": {"embed_dim": 768, "num_heads": 12, "num_transformer_blocks": 22, "d_ff": 2048},
    "MoE": {"num_experts": 16, "top_k": 4, "expert_d_ff": 512, "layout": "sandwich", "first_k_dense": 4, "moe_every": 2},
}
R6M_SCHEDULE = {
    "max_steps": 62720,
    "warmup_micro_steps": 3136,
    "stable_micro_steps": 47040,
    "decay_micro_steps": 12544,
    "eval_interval": 1280,
    "checkpoint_interval": 6400,
    "lighteval_interval": 62720,
}

R6L_LR = ["6e-4", "1.1e-3", "2.2e-3"]
MODEL_L = {   # 395M active / 1B total
    "model_training_1": {"embed_dim": 1024, "num_heads": 16, "num_transformer_blocks": 26, "d_ff": 2752, "batch_size": 32, "grad_accum": 8},
    "MoE": {"num_experts": 16, "top_k": 4, "expert_d_ff": 688, "layout": "sandwich", "first_k_dense": 4, "moe_every": 2, "bias_update_speed": 5e-4},
}
R6L_SCHEDULE = {
    "max_steps": 240640,
    "warmup_micro_steps": 12032,
    "stable_micro_steps": 180480,
    "decay_micro_steps": 48128,
    "training_interval": 200,
    "eval_interval": 2560,
    "checkpoint_interval": 12800,
    "lighteval_interval": 240640,
}

MODEL_1B = {   # 1B active / 2.7B total
    "model_training_1": {"embed_dim": 1536, "num_heads": 24, "num_transformer_blocks": 32, "d_ff": 4096},
    "MoE": {"num_experts": 16, "top_k": 4, "expert_d_ff": 1024, "layout": "sandwich", "first_k_dense": 4, "moe_every": 2},
}

def make_overrides(base, extra):
    out = {k: dict(v) for k, v in base.items()}
    for section, values in extra.items():
        out.setdefault(section, {}).update(values)
    return out

@app.function(image = fetch_image, volumes = {"/data": data_vol}, secrets = [modal.Secret.from_name("huggingface-secret")], cpu = 4, memory = 8192, timeout = 2 * 60 * 60)
def fetch_data():
    from huggingface_hub import snapshot_download
    snapshot_download(HF_DATA_REPO, repo_type = "dataset", local_dir = "/data")
    data_vol.commit()

@app.function(gpu = GPU, cpu = 8, memory = 32768, timeout = 24 * 60 * 60, volumes = {"/data": data_vol, "/runs": runs_vol}, secrets = [modal.Secret.from_name("huggingface-secret")])
def train(git_ref: str, overrides: dict, script: str = "training_moe.py"):
    import os, time, subprocess, yaml, shutil
    from pathlib import Path

    # getting the code
    repo = Path("/root/LLM-in-Jax")
    url = REPO_URL
    subprocess.run(["git", "init", "-q", str(repo)], check = True)
    subprocess.run(["git", "-C", str(repo), "fetch", "-q", "--depth", "1", url, git_ref], check = True)
    subprocess.run(["git", "-C", str(repo), "checkout", "-q", "FETCH_HEAD"], check = True)
    commit = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output = True, text = True).stdout.strip()
    print(f"Running commit: {commit}")

    # point the paths the code expects
    src = repo / "src"
    (repo / "data_bin").symlink_to("/data")
    (repo / "final_tokenizer_32k").symlink_to("/data/final_tokenizer_32k")
    for d in ["checkpoints", "logs", "eval_results"]:
        Path("/runs", d).mkdir(parents = True, exist_ok = True)
        if (src / d).exists():
            shutil.rmtree(src / d)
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
    (ckpt_dir / f"run_info_{int(time.time())}.yaml").write_text(yaml.safe_dump({"commit": commit, "gpu": GPU, "config": cfg}, sort_keys = False))

    # train
    try:
        subprocess.run(["python", script], cwd = src, check = True)
    finally:
        runs_vol.commit()

@app.local_entrypoint()
def main(git_ref: str = "main", experiment: str = "R6S", smoke: bool = False):
    if experiment == "R6S":
        model = MODEL_S
        runs = [{"model_training_1": {**R6S_SCHEDULE, "lr": lr, "version": f"R6S_84M_lr{lr}"}} for lr in R6S_LR]
    elif experiment == "R6M":
        model = MODEL_M
        runs = [{
            "model_training_1": {**R6M_SCHEDULE, "lr": lr, "version": f"R6M_205M_lr{lr}"}
        } for lr in R6M_LR]
    elif experiment == "R6L":
        model = MODEL_L
        runs = [{
            "model_training_1": {**R6L_SCHEDULE, "lr": lr, "version": f"R6L_395M_lr{lr}"}
        } for lr in R6L_LR]
    else:
        raise ValueError(f"unknown experiment: {experiment}")

    overrides = [make_overrides(model, r) for r in runs]
    if smoke:
        overrides = overrides[:1]
        for o in overrides:
            o["model_training_1"].update(SMOKE)
            o["model_training_1"]["version"] += f"_smoke{GPU}"

    calls = [train.spawn(git_ref, o) for o in overrides]
    for o, c in zip(overrides, calls):
        print(f"started {o['model_training_1']['version']}: {c.object_id}")
    for o, c in zip(overrides, calls):
        try:
            c.get()
            print(f"done: {o['model_training_1']['version']}")
        except Exception as e:
            print(f"FAILED: {o['model_training_1']['version']}: {e}")