# Qwen 3.5 9B on the HPC

Goal: Qwen 3.5 9B runs on a GPU node of the uni HPC and answers like an OpenAI API. Can uses it from his laptop through an SSH tunnel. The game loop stays on the laptop, so the HPC only serves the model.

Things in `<angle brackets>` depend on the account or the running job.

## 1. Environment and model

On the login node (compute nodes often have no internet):

```bash
python -m venv ~/qwen-env
source ~/qwen-env/bin/activate
pip install vllm

hf download Qwen/Qwen3.5-9B --local-dir "$SCRATCH/arc-agi-qwen/Qwen3.5-9B"
```

Older versions of the Hugging Face tools use `huggingface-cli download` instead of `hf download`. The model is about 20 GB, which is why it goes under `$SCRATCH`.

Create a key so that other users of the cluster cannot use our server:

```bash
openssl rand -hex 16 > ~/.qwen_key
chmod 600 ~/.qwen_key
```

## 2. Job script

Save as `qwen_server.sh`:

```bash
#!/bin/bash
#SBATCH --job-name=qwen-server
#SBATCH --partition=l40s
#SBATCH --qos=besteffort
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=2-00:00:00
#SBATCH --output=qwen-%j.log

source ~/qwen-env/bin/activate
echo "Node: $(hostname)"

vllm serve "$SCRATCH/arc-agi-qwen/Qwen3.5-9B" \
  --served-model-name qwen3.5-9b \
  --host 0.0.0.0 --port 8000 \
  --api-key "$(cat ~/.qwen_key)" \
  --max-model-len 32768
```

Start it with `sbatch qwen_server.sh`. The node name is at the top of `qwen-<job id>.log`, and the server is ready when the log says it is listening on port 8000.

The default `gpu` partition gives a V100 (32 GB), and vLLM fails there with "no kernel image is available for execution on the device". The `l40s` partition works. Under the `students` account it needs `--qos=besteffort`, which allows jobs of up to 2 days.

A `besteffort` job can be stopped and put back in the queue when a job with higher priority needs the GPU. When it starts again it may run on another node, so look up the new node name in the log and open the tunnel again.

The L40S has 48 GB, so a longer `--max-model-len` such as 65536 should fit. Nobody has tried it yet.

## 3. Test

From the login node, with the node name from the log:

```bash
curl http://<node>:8000/v1/chat/completions \
  -H "Authorization: Bearer $(cat ~/.qwen_key)" \
  -H "Content-Type: application/json" \
  -d '{"model": "qwen3.5-9b", "messages": [{"role": "user", "content": "Say hello"}]}'
```

Then the same request with thinking switched off, by adding this field next to `messages`:

```json
"chat_template_kwargs": {"enable_thinking": false}
```

Both should answer. The second one should answer without a reasoning part.

## 4. Tunnel from Can's laptop

```bash
ssh -N -L 8000:<node>:8000 <user>@<login host>
```

While this runs, the model is at `http://localhost:8000/v1` on the laptop. The server must not be opened to the internet in any other way.

## What to send back

- the exact tunnel command, with the real login host and port
- the key from `~/.qwen_key` (send it privately, not in the repo or a group chat)
- how long the model takes to load
- whether both test requests in step 3 answer, and whether the second one skips the reasoning
- whether the `students` account has a QOS on `l40s` that can't be preempted, even with a shorter time limit
