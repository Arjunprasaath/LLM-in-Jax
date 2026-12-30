# imports 
import os
import gc
import json
import time
import math
import yaml
from pathlib import Path
from itertools import islice
import matplotlib.pyplot as plt

import jax
jax.random.key(0).block_until_ready()
import numpy as np
import jax.numpy as jnp
import flax.nnx as nnx
import optax
import grain.python as grain
import orbax.checkpoint as orbax

from tensorboard.summary import Writer
from torch.utils.tensorboard import SummaryWriter

import lighteval
from lighteval.logging.evaluation_tracker import EvaluationTracker
from lighteval.pipeline import Pipeline, PipelineParameters, ParallelismManager
from lightevaluation import JaxEvalModel, ByteTokenizer

from model.hnet import HNet, HNet_v2 
from utils.optimizer import muon_dims
from hnet_support.utils import format_boundries
from utils.scheduler import warmup_stable_decay_scheduler

ROOT = Path(__file__).resolve().parent.parent   # repo root

# hyperparemeters
with open(Path(__file__).resolve().parent / "config.yaml", 'r') as f:
    config = yaml.safe_load(f)

# model configs
vocab_size = config["HNet"]["vocab_size"]
outer_dim = config["HNet"]["outer_dim"]
outer_heads = config["HNet"]["outer_heads"]
outer_d_ff = config["HNet"]["outer_d_ff"]
main_dim = config["HNet"]["main_dim"]
main_heads = config["HNet"]["main_heads"]
main_d_ff = config["HNet"]["main_d_ff"]
maxlen = config["HNet"]["maxlen"]
num_encoder_blocks = config["HNet"]["num_encoder_blocks"]
num_main_blocks = config["HNet"]["num_main_blocks"]
num_decoder_blocks = config["HNet"]["num_decoder_blocks"]
compression_ratio = config["HNet"]["compression_ratio"]
ratio_loss_weight = config["HNet"]["ratio_loss_weight"]
dtype = jnp.bfloat16

# training configuration
max_steps = config["HNet"]["max_steps"]
batch_size = config["HNet"]["batch_size"]
lr = float(config["HNet"]["lr"])
version = config["HNet"]["version"]
init_seed = config["HNet"]["init_seed"]
data_seed = config["HNet"]["data_seed"]
grad_accum = config["HNet"]["grad_accum"]
warmup_micro_steps = config["HNet"]["warmup_micro_steps"]
stable_micro_steps = config["HNet"]["stable_micro_steps"]
decay_micro_steps = config["HNet"]["decay_micro_steps"]
checkpoint_interval = config["HNet"]["checkpoint_interval"]
training_interval = config["HNet"]["training_interval"]
eval_interval = config["HNet"]["eval_interval"]
lighteval_interval = config["HNet"]["lighteval_interval"]
resume = config["HNet"]["resume"]

BOS_ID, EOS_ID = 256, 257
rngs = nnx.Rngs(init_seed)
log_dir = f"logs/tensorboard_{batch_size}_{version}{"_resumed" if resume else ""}"
writer = Writer(log_dir)
fig_writer = SummaryWriter(log_dir)

# Dataset
class PackedMemmapDataset(grain.RandomAccessDataSource):
    def __init__(self, bin_path, maxlen, dtype = np.uint16):
        self.maxlen = maxlen
        self.data = np.memmap(bin_path, dtype = dtype, mode = "r")
        self. num_sequences = (len(self.data) - 1) // maxlen

    def __len__(self):
        return self.num_sequences

    def __getitem__(self, idx):
        start = idx * self.maxlen
        chunk = self.data[start:  start + self.maxlen + 1].astype(np.int32)
        return {
            "input_ids": chunk[: -1],
            "target_ids": chunk[1:],
        }

def make_data_fun(source, seed = 100):
    return grain.MapDataset.source(source).shuffle(seed).repeat().to_iter_dataset()

print(f"Loading datasets ...")
WEB_WIKI_TRAIN_PATH = ROOT / "data_bin_bytes/web_wiki_train.bin"
WEB_WIKI_TEST_PATH = ROOT / "data_bin_bytes/web_wiki_test.bin"
MATH_TRAIN_PATH = ROOT / "data_bin_bytes/math_train.bin"
MATH_TEST_PATH = ROOT / "data_bin_bytes/math_test.bin"

web_wiki_train = make_data_fun(PackedMemmapDataset(WEB_WIKI_TRAIN_PATH, maxlen = maxlen), seed = data_seed)
web_wiki_test = make_data_fun(PackedMemmapDataset(WEB_WIKI_TEST_PATH, maxlen = maxlen), seed = 121)
math_train = make_data_fun(PackedMemmapDataset(MATH_TRAIN_PATH, maxlen = maxlen), seed = data_seed + 2)
math_test = make_data_fun(PackedMemmapDataset(MATH_TEST_PATH, maxlen = maxlen), seed = 123)

train_dataset = grain.IterDataset.mix([web_wiki_train, math_train], weights = [1, 0.8])
train_iterator = iter(train_dataset.batch(batch_size = batch_size, drop_remainder = True))
test_pipeline_web_wiki = web_wiki_test.batch(batch_size = batch_size, drop_remainder = True)
test_pipeline_math = math_test.batch(batch_size = batch_size, drop_remainder = True)

# model and optimizer
print(f'Loading models, optimizer and metrics ...')
model = HNet_v2(vocab_size, maxlen, outer_dim, outer_heads, outer_d_ff, main_dim, main_heads, main_d_ff, num_encoder_blocks, num_main_blocks, num_decoder_blocks, compression_ratio, rngs, dtype)

# print model size
num_params = sum(x.size for x in jax.tree.leaves(nnx.state(model, nnx.Param)))
print(f"Parameters: {num_params:,} ({num_params / 1e6:.2f}M)")
dims = jax.tree.leaves(muon_dims(nnx.state(model, nnx.Param)), is_leaf = lambda x: x is None or isinstance(x, optax.contrib.MuonDimensionNumbers))
print(f"Muon params: {sum(d is not None for d in dims)}, AdamW params: {sum(d is None for d in dims)}")

# LR scheduler
scheduler = warmup_stable_decay_scheduler(
    init_value = 0.0,
    peak_value = lr,
    warmup_steps = warmup_micro_steps // grad_accum,
    stable_steps = stable_micro_steps // grad_accum,
    decay_steps = decay_micro_steps // grad_accum,
    end_value = lr / 100,
    decay_type = "linear",
)

optimizer = nnx.Optimizer(
    model, 
    optax.MultiSteps(
        optax.chain(
            optax.clip_by_global_norm(1.0),
            optax.contrib.muon(
                learning_rate = scheduler,
                consistent_rms = 0.2,
                weight_decay = 1e-4,
                adam_weight_decay = 1e-4,
                muon_weight_dimension_numbers = muon_dims,
            ),
        ),
        every_k_schedule = grad_accum
    ),
    wrt = nnx.Param,
)

# Check for existing checkpoint and restore model, optimizer, and iterator state
step = 0
checkpointer = orbax.PyTreeCheckpointer()
# checkpoint_path = Path(f"checkpoint_{batch_size}_{version}").resolve()
checkpoint_path = Path(__file__).resolve().parent / "checkpoints" / f"checkpoint_{batch_size}_{version}"

if resume:
    step_dirs = sorted(checkpoint_path.glob("step_*"), key = lambda p: int(p.name.split("_")[1]))
    load_checkpoint_path = step_dirs[-1] if step_dirs else checkpoint_path
    if (load_checkpoint_path / "_METADATA").exists():
        # Restore Model and Optimizer
        abstract_state = nnx.state((model, optimizer))
        restored_state = checkpointer.restore(load_checkpoint_path, args=orbax.args.PyTreeRestore(item=abstract_state))
        nnx.update((model, optimizer), restored_state)
        print(f"Successfully restored model and optimizer from {load_checkpoint_path}")

        # Restore Iterator state and global step
        iter_state_path = load_checkpoint_path / "iterator_state.json"
        if iter_state_path.exists():
            with open(iter_state_path, "r") as f:
                saved_info = json.load(f)
            train_iterator.set_state(saved_info["iter_state"])
            step = saved_info.get("step", 0)
            print(f"Restored iterator state from step: {step}")
        else:
            print(f"Warning: No iterator_state.json found in {load_checkpoint_path}, starting data from step 0")
    else:
        print(f"Warning: Checkpoint not found at {load_checkpoint_path}, training from scratch with step: {step}")
else:
    print(f"Fresh run starting with step: {step}")


train_metrics = nnx.MultiMetric(loss = nnx.metrics.Average("loss"), perplexity = nnx.metrics.Average("perplexity"), grad_norm = nnx.metrics.Average("grad_norm"))
eval_metrics = nnx.MultiMetric(loss = nnx.metrics.Average("loss"), perplexity = nnx.metrics.Average("perplexity"))

history_path = checkpoint_path / "metric_history.json"
if resume and history_path.exists():
    with open(history_path ,'r') as f:
        metric_history = json.load(f)
    print(f"Loaded existing metric histroy with {len(metric_history['train_loss'])} and {len(metric_history.get('eval_web_wiki_loss', []))} eval entries\n")
else:
    metric_history = {"train_loss": [], "train_perplexity": [],}

# Set up Lighteval
byte_tokenizer = ByteTokenizer(bos_id = BOS_ID, eos_id = EOS_ID)
lighteval_evaluation_tracker = EvaluationTracker(
    output_dir=f"eval_results/{version}",
    save_details=True
)

# Configure the pipeline
lighteval_pipeline_params = PipelineParameters(
    launcher_type=ParallelismManager.CUSTOM,
    max_samples=500, # TO BE CHANGED
    custom_tasks_directory = str(ROOT / "src/custom_benchmarks.py"),
)

# Create and run the pipeline
lighteval_pipeline = Pipeline(
    tasks=",".join(["hellaswag_cloze", "arc:easy", "piqa_cloze", "sciq", "lambada_openai_acc", "openbookqa_cloze"]), # no spaces: lighteval doesn't strip names
    pipeline_parameters=lighteval_pipeline_params,
    evaluation_tracker=lighteval_evaluation_tracker,
    model=JaxEvalModel(model, byte_tokenizer, maxlen, "JAX_HNET")
)

def loss_fun(model, input_batch, target_batch):
    logits, aux = model.forward(input_batch)
    logits = logits.astype(jnp.float32)
    ce_loss = optax.softmax_cross_entropy_with_integer_labels(logits = logits, labels = target_batch).mean()
    total_loss = ce_loss + ratio_loss_weight * aux['ratio_loss']
    preplexity = jnp.exp(ce_loss)
    return total_loss, (ce_loss, preplexity, aux)

@nnx.jit
def train_step(model: HNet, optimizer: nnx.Optimizer, metrics: nnx.MultiMetric, input_batch, target_batch):
    grad_fun = nnx.value_and_grad(loss_fun, has_aux = True)
    (total_loss, (ce_loss, perplexity, aux)), grads = grad_fun(model, input_batch, target_batch)
    grad_norm = optax.global_norm(grads)
    metrics.update(loss = ce_loss, perplexity = perplexity, grad_norm = grad_norm, labels = target_batch)
    optimizer.update(model, grads)
    return total_loss, ce_loss, perplexity, aux, grad_norm

@nnx.jit
def eval_step(model: HNet, metrics: nnx.MultiMetric, input_batch, target_batch):
    _, (ce_loss, perplexity, aux) = loss_fun(model, input_batch, target_batch)
    metrics.update(loss = ce_loss, perplexity = perplexity, labels = target_batch)
    return ce_loss, aux

num_eval_batches = 100
loss_vs_tokens = []
tokens_per_step = batch_size * maxlen
total_tokens = step * tokens_per_step
window_tokens = 0
eval_dataset = {
    "web_wiki": list(islice(test_pipeline_web_wiki, num_eval_batches)),
    "math": list(islice(test_pipeline_math, num_eval_batches)),
}

window_start = time.perf_counter()
print("Training starts...")

for batch in train_iterator:
    model.train()
    input_batch = batch["input_ids"]
    target_batch = batch["target_ids"]

    # if step % checkpoint_interval == 0:
    #     print(f"\n Data check step {step + 1}: {input_batch[0: ].tolist()}")
    
    total_loss, ce_loss, perplexity, aux, grad_norm = train_step(model, optimizer, train_metrics, input_batch, target_batch)
    total_tokens += tokens_per_step
    window_tokens += tokens_per_step

    if (step + 1) % training_interval == 0:
        loss_val = float(ce_loss)

        mem = jax.devices()[0].memory_stats()
        writer.add_scalar("memory/in_use_gb", mem["bytes_in_use"] / 1e9, step = step)
        writer.add_scalar("memory/peak_gb", mem["peak_bytes_in_use"] / 1e9, step = step)
        writer.add_scalar("memory/limit_gb", mem["bytes_limit"] / 1e9, step = step)

        elapsed = time.perf_counter() - window_start
        tokens_per_sec = window_tokens / elapsed
        gradient_step = int(optimizer.opt_state.gradient_step[...])
        lr_now = float(scheduler(max(gradient_step - 1, 0)))

        writer.add_scalar("train_1/tokens_per_sec", tokens_per_sec, step = step)
        writer.add_scalar("train_1/total_tokens", total_tokens, step = step)
        writer.add_scalar("train_1/loss", loss_val, step = step)
        writer.add_scalar("hnet/total_loss", float(total_loss), step = step)
        writer.add_scalar("train_1/perplexity", float(perplexity), step = step)
        writer.add_scalar("train_1/bpb", loss_val / math.log(2), step = step)
        writer.add_scalar("train_1/gradient_step", gradient_step, step = step)
        writer.add_scalar("train_1/grad_norm", float(grad_norm), step = step)
        writer.add_scalar("train_1/lr", lr_now, step = step)
        
        writer.add_scalar("hnet/ratio_loss", float(aux["ratio_loss"]), step=step)
        writer.add_scalar("hnet/f", float(aux["f"]), step=step)
        writer.add_scalar("hnet/g", float(aux["g"]), step=step)
        writer.add_scalar("hnet/compression_ratio", float(aux["compression_ratio"]), step=step)
        writer.add_scalar("hnet/max_chunk_count", int(aux["max_chunk_count"]), step=step)
        writer.add_scalar("hnet/overflow_rate", float(aux["overflow_rate"]), step=step)
        

        loss_vs_tokens.append((int(total_tokens), loss_val))

        for metric, value in train_metrics.compute().items():
            metric_history.setdefault(f"train_{metric}", []).append(float(value))
        train_metrics.reset()

        writer.add_scalar("train_1/loss_avg", metric_history["train_loss"][-1], step = step)
        writer.add_scalar("train_1/grad_norm_avg", metric_history["train_grad_norm"][-1], step = step)
        print(
            f"\n Step {step + 1} | CE: {metric_history['train_loss'][-1]:.4f} | "
            f"PPL: {metric_history["train_perplexity"][-1]:.2f} | "
            f"Ratio: {float(aux['f']):.3f}, g = {float(aux['g']):.3f}, compression_ratio = {float(aux["compression_ratio"]):.3f}"
        )
        print("Boundaries: ", format_boundries(np.asarray(input_batch[0]), np.asarray(aux["boundaries"][0]), BOS_ID, EOS_ID))
        window_tokens = 0
        window_start = time.perf_counter()

    if (step + 1) % eval_interval == 0:
        eval_start = time.perf_counter()
        model.eval()

        for name, batches in eval_dataset.items():
            eval_metrics.reset()
            for eval_batch in batches:
                ce_loss, aux = eval_step(model, eval_metrics, eval_batch["input_ids"], eval_batch["target_ids"])
            
            computed_eval = eval_metrics.compute()
            for metric, value in computed_eval.items():
                metric_history.setdefault(f"eval_{name}_{metric}", []).append(float(value))
            
            eval_loss = float(computed_eval["loss"])
            eval_ppl = float(computed_eval["perplexity"])
            eval_bpb = eval_loss / math.log(2)
            metric_history.setdefault(f"eval_{name}_bpb", []).append(eval_bpb)

            writer.add_scalar(f"eval_1/{name}_loss", eval_loss, step=step)
            writer.add_scalar(f"eval_1/{name}_perplexity", eval_ppl, step=step)
            writer.add_scalar(f"eval_1/{name}_bpb", eval_bpb, step=step)
            print(f"\nEval {name} | Loss: {eval_loss:.4f} | PPL: {eval_ppl:.2f} | BPB: {eval_bpb:.4f} | Step {step + 1}")
        
        # Scaling law plot
        if loss_vs_tokens:
            toks, losses = zip(*loss_vs_tokens)
            fig, ax = plt.subplots(figsize=(8, 6))
            ax.loglog(toks, losses, label="Train Loss", color="royalblue")
            ax.set_xlabel("Training Bytes Tokens")
            ax.set_ylabel("Train CE Loss")
            ax.set_title("Scaling Law: Loss vs Tokens")
            ax.grid(True, which="both", linestyle="--", alpha=0.3)
            ax.legend()
            fig_writer.add_figure("scaling/loss_vs_tokens", fig, global_step=step)
            plt.close(fig)
        
        writer.add_scalar("eval_1/eval_seconds", time.perf_counter() - eval_start, step = step)
        writer.flush()
        window_tokens = 0
        window_start = time.perf_counter()

    if (step + 1) % lighteval_interval == 0:
        lighteval_start = time.perf_counter()
        model.eval()
        # clearing loggers so eval messuers only the current model performance.
        lighteval_pipeline.evaluation_tracker.metrics_logger.metrics_values.clear()
        lighteval_pipeline.evaluation_tracker.metrics_logger.metric_aggregated.clear()
        if hasattr(lighteval_pipeline.evaluation_tracker, "details_logger"):
            lighteval_pipeline.evaluation_tracker.details_logger.details.clear()
        lighteval_pipeline.final_dict = None
        lighteval_pipeline.evaluate()

        for task, scores in lighteval_pipeline.get_results()["results"].items():
            if task == "all": continue
            for metric, value in scores.items():
                writer.add_scalar(f"lighteval/{task}/{metric}", float(value), step = step)
                print(f"\n Lighteval {task} | {metric}: {float(value):.4f} | Step {step + 1}")

        writer.add_scalar("lighteval/eval_seconds", time.perf_counter() - lighteval_start, step = step)
        print("Generated text from model:")
        print(model.generate_bytes(BOS_ID, EOS_ID, maxlen, prompt = "Once upon a time"))
        window_tokens = 0
        window_start = time.perf_counter()

    # checkpoint every inplace_checkpoint epochs or at the end of training
    if (step + 1) % checkpoint_interval == 0 or (step + 1) >= max_steps:
        state = nnx.state((model, optimizer))
        save_path = checkpoint_path / f"step_{step + 1}"
        save_path.parent.mkdir(parents = True, exist_ok = True)
        checkpointer.save(save_path, args = orbax.args.PyTreeSave(state), force = True)

        with open(save_path / "iterator_state.json", "w") as f:
            json.dump({"step": step + 1, "iter_state": train_iterator.get_state()}, f)

        with open (history_path, "w") as f:
            json.dump(metric_history, f)

        window_tokens = 0
        window_start = time.perf_counter()

    step += 1
    if step >= max_steps: break

train_iterator.close()
del train_iterator
gc.collect()
writer.close()
fig_writer.close()
