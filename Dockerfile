FROM pytorch/pytorch:2.1.2-cuda12.1-cudnn8-runtime

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    WANDB_MODE=offline

WORKDIR /workspace

COPY docker/requirements-runtime.txt /tmp/requirements-runtime.txt
RUN python -m pip install --upgrade pip \
    && python -m pip install -r /tmp/requirements-runtime.txt

COPY . /workspace

RUN chmod +x /workspace/scripts/train_robot_fault_*.sh \
    && mkdir -p /workspace/MetaIndux-TS/weights/syn_data /workspace/checkpoints

CMD ["bash"]
