source ~/negot/.vllm/bin/activate
exec vllm serve Qwen/Qwen2.5-7B-Instruct --quantization fp8 --gpu-memory-utilization 0.45 --max-model-len 2048 --port 8000 --disable-log-requests
