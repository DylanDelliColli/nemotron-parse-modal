FROM vllm/vllm-openai:v0.14.1

# Create python symlink so Modal's setup can find it
RUN ln -sf $(which python3) /usr/local/bin/python

# Install extra deps into vLLM's own Python environment
RUN pip3 install albumentations timm open_clip_torch
