"""Loss callbacks and Q/V LoRA adapters for Hugging Face PyTorch models.

Use normalization="tokens" with either callback. A token in the classification
case is one labeled example. The model and the tokenized minibatch must already
be on the worker's device. Importing this module does not import Transformers
or PEFT, and the callbacks also accept models with the same forward contract.
"""

from copy import deepcopy
from pathlib import Path

from ._optional import require_torch
from ._token_batches import TokenBatches

__all__ = ["causal_lm_loss", "classification_loss", "qv_lora", "export_qv_adapter",
           "QwenLoRAFactory", "TokenBatches"]


def _objective(torch, logits, labels):
    # Accumulate the sum in at least FP32, even with lower precision logits.
    if logits.dtype in (torch.float16, torch.bfloat16):
        logits = logits.float()
    loss = torch.nn.functional.cross_entropy(
        logits.reshape(-1, logits.size(-1)), labels.reshape(-1), ignore_index=-100, reduction="sum"
    )
    return loss, labels.ne(-100).sum()


def classification_loss(model, batch):
    """Compute summed single-label classification loss, ignoring label -100."""
    torch = require_torch()
    inputs = dict(batch)
    labels = inputs.pop("labels", None)
    if not isinstance(labels, torch.Tensor) or labels.ndim != 1 or labels.dtype != torch.long:
        raise ValueError("Classification needs int64 labels shaped [batch]")
    inputs["return_dict"] = True
    logits = model(**inputs).logits
    if logits.ndim != 2 or logits.size(0) != labels.size(0) or logits.size(1) < 2:
        raise ValueError("Expected classification logits shaped [batch, classes] with at least two classes")
    return _objective(torch, logits, labels)


def causal_lm_loss(model, batch):
    """Compute a summed next-token loss from unshifted labels or input_ids.

    Exclude -100 targets and pairs crossing padding in a 2-D 0/1 attention
    mask. A masked prompt label still provides context for the first response
    token. Keep the model's own handling of position_ids and attention.
    """
    torch = require_torch()
    inputs = dict(batch)
    labels = inputs.pop("labels", inputs.get("input_ids"))
    if not isinstance(labels, torch.Tensor) or labels.ndim != 2 or labels.dtype != torch.long:
        raise ValueError("Causal LM needs unshifted int64 labels or input_ids shaped [batch, sequence]")
    targets = labels[:, 1:]
    mask = inputs.get("attention_mask")
    if mask is not None:
        if not isinstance(mask, torch.Tensor) or mask.shape != labels.shape:
            raise ValueError("attention_mask and causal labels must have the same [batch, sequence] shape")
        keep = mask.ne(0)
        targets = targets.masked_fill(~(keep[:, 1:] & keep[:, :-1]), -100)
    # Do not pass labels through to the model. It would shift and average them.
    inputs.update(return_dict=True, use_cache=False)
    logits = model(**inputs).logits
    if logits.ndim != 3 or logits.shape[:2] != labels.shape:
        raise ValueError("Expected full causal logits shaped [batch, sequence, vocabulary]")
    return _objective(torch, logits[:, :-1], targets)


def qv_lora(model, *, rank=8, alpha=16):
    """Attach PEFT LoRA to q_proj and v_proj of a fresh causal LM in place.

    Wrap before creating the optimizer. Use export_qv_adapter to save and
    PeftModel.from_pretrained to reload onto the same base.
    """
    if type(rank) is not int or rank < 1 or type(alpha) is not int or alpha < 1:
        raise ValueError("LoRA rank and alpha must be positive integers")
    targets = {"q_proj", "v_proj"}
    if not targets.issubset(name.rsplit(".", 1)[-1] for name, _ in model.named_modules()):
        raise ValueError("Q/V LoRA requires separate q_proj and v_proj modules")
    try:
        from peft import LoraConfig, TaskType, get_peft_model
    except ModuleNotFoundError as exc:
        if exc.name == "peft":
            raise ImportError("Install forest-p[lora] to enable PEFT adapters") from exc
        raise
    config = LoraConfig(task_type=TaskType.CAUSAL_LM, r=rank, lora_alpha=alpha,
                        target_modules=sorted(targets), lora_dropout=0.0, bias="none")
    return get_peft_model(model, config)


class QwenLoRAFactory:
    """Create isolated Q/V LoRA models from one private local Qwen2 CPU snapshot.

    Use as the model_factory of successive TrainingJobs in a single process.
    Only load trusted local safetensors. Config, tokenizer and weights are
    cached on first use. With cache_base=False, each call reloads the local
    weights and keeps no template. Otherwise each call copies the module
    including its parameters and buffers. Allow memory for both the FP32
    template and the active model. Release each TrainingResult before the
    next job unless you want multiple replicas. No optimizer is cached.

    Use a new factory if the model files change. Do not share with concurrent
    jobs or pass a loaded factory to spawned workers.
    """

    def __init__(self, model_dir, *, rank=8, alpha=16, cache_base=True):
        if type(cache_base) is not bool:
            raise ValueError("cache_base must be a boolean")
        if type(rank) is not int or rank < 1 or type(alpha) is not int or alpha < 1:
            raise ValueError("LoRA rank and alpha must be positive integers")
        self._path = Path(model_dir).resolve()
        if not self._path.is_dir():
            raise ValueError("Supply a local Qwen2 model directory")
        self._rank, self._alpha = rank, alpha
        self._cache_base = cache_base
        self._base = self._config = self._tokenizer = None
        self._closed = False
        self.base_loads = self.tokenizer_loads = 0

    def _check(self):
        if self._closed:
            raise RuntimeError("QwenLoRAFactory is closed")
        if self._base is None and (self._path / "adapter_config.json").is_file():
            raise ValueError("Use a clean Qwen2 base directory without adapter_config.json")

    @property
    def config(self):
        """Return a private copy of the original local model configuration."""
        self._check()
        if self._config is None:
            from transformers import AutoConfig

            config = AutoConfig.from_pretrained(self._path, local_files_only=True, trust_remote_code=False)
            if config.model_type != "qwen2" or getattr(config, "quantization_config", None) is not None:
                raise ValueError("Expected an unquantized Qwen2 or Qwen2.5 model")
            self._config = config
        return deepcopy(self._config)

    def tokenizer(self):
        """Return an isolated copy. Changing padding or tokens cannot affect the next job."""
        self._check()
        if self._tokenizer is None:
            from transformers import AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(self._path, local_files_only=True,
                                                            trust_remote_code=False)
            self.tokenizer_loads += 1
        return deepcopy(self._tokenizer)

    def __call__(self):
        self._check()
        if self._base is None:
            from transformers import Qwen2ForCausalLM
            from .training import _random_streams

            torch = require_torch()
            # Loading the template on the first call must not advance the
            # adapter's random stream relative to subsequent, warm calls.
            with _random_streams(torch, torch.device("cpu"), 0), torch.device("cpu"):
                base, loading = Qwen2ForCausalLM.from_pretrained(
                    self._path, config=self.config, local_files_only=True, use_safetensors=True,
                    output_loading_info=True)
                if any(loading.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
                    raise ValueError("Incomplete or mismatched Qwen2 base weights")
                base = base.float().eval().requires_grad_(False)
                if self._cache_base:
                    self._base = base
                self.base_loads += 1
        if self._cache_base:
            base = deepcopy(self._base)
        return qv_lora(base, rank=self._rank, alpha=self._alpha).train()

    def close(self):
        """Release this cache without modifying any already returned replica."""
        self._closed = True
        self._base = self._config = self._tokenizer = None

    def __enter__(self):
        self._check()
        return self

    def __exit__(self, *exc):
        self.close()


def _publish_adapter(stage, destination):
    """Atomically publish the directory without replacing even an empty directory."""
    import ctypes
    import os
    import sys

    if os.name == "nt":
        stage.rename(destination)  # Windows rename is exclusive.
        return
    libc = ctypes.CDLL(None, use_errno=True)
    source, target = os.fsencode(stage), os.fsencode(destination)
    if sys.platform == "darwin":
        status = libc.renamex_np(source, target, 4)  # RENAME_EXCL
    elif sys.platform.startswith("linux") and hasattr(libc, "renameat2"):
        status = libc.renameat2(-100, source, -100, target, 1)  # AT_FDCWD, RENAME_NOREPLACE
    else:
        # Reserve our own empty directory if the libc lacks exclusive rename.
        destination.mkdir(mode=0o700)
        try:
            stage.rename(destination)
        except BaseException:
            destination.rmdir()
            raise
        return
    if status:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), destination)


def _adapter_state(model):
    """Identify all Q/V adapter tensors independently of the PEFT serializer."""
    from peft import LoraConfig, PeftModel
    from peft.tuners.lora import LoraLayer

    if not isinstance(model, PeftModel) or set(model.peft_config) != {"default"}:
        raise ValueError("Expected a single default PEFT adapter from qv_lora")
    cfg = model.peft_config["default"]
    targets = {"q_proj", "v_proj"}
    if (not isinstance(cfg, LoraConfig) or cfg.peft_type != "LORA" or cfg.task_type != "CAUSAL_LM"
            or set(cfg.target_modules or ()) != targets or cfg.bias != "none" or cfg.modules_to_save
            or cfg.lora_dropout or cfg.use_dora or cfg.use_rslora or cfg.rank_pattern or cfg.alpha_pattern
            or type(cfg.r) is not int or cfg.r < 1 or type(cfg.lora_alpha) is not int or cfg.lora_alpha < 1):
        raise ValueError("Expected the Q/V configuration produced by qv_lora")
    params, seen = {}, set()
    for name, layer in model.named_modules():
        target = name.rsplit(".", 1)[-1]
        if not isinstance(layer, LoraLayer) and target not in targets:
            continue
        if (not isinstance(layer, LoraLayer) or target not in targets or layer.merged or layer.disable_adapters
                or set(layer.lora_A) != {"default"} or set(layer.lora_B) != {"default"}
                or layer.scaling.get("default") != cfg.lora_alpha / cfg.r):
            raise ValueError("Expected unmerged, active default Q/V LoRA layers with matching scaling")
        seen.add(target)
        for factor, dim in (("lora_A", 0), ("lora_B", 1)):
            weight = getattr(layer, factor)["default"].weight
            if weight.ndim != 2 or weight.shape[dim] != cfg.r or not weight.is_floating_point():
                raise ValueError("Adapter dimensions or dtype do not match Q/V LoRA")
            params[f"{name}.{factor}.default.weight"] = weight
    if seen != targets:
        raise ValueError("Missing Q/V LoRA weights")
    if any(p.requires_grad and params.get(name) is not p for name, p in model.named_parameters(remove_duplicate=False)):
        raise ValueError("Export would omit extra trainable parameters")
    return cfg, params


def export_qv_adapter(model, destination, *, include_base_path=True):
    """Export one qv_lora adapter to a new PEFT directory and return file digests.

    Call after optimization has stopped. Only adapter tensors are copied to
    CPU. The base, embeddings and optimizer are excluded. This is a portable
    adapter for inference. Retain the matching base and use a separate training
    checkpoint to resume. Existing destinations are never replaced.
    Pass include_base_path=False to omit a local base model path from the
    PEFT configuration. Supply the base explicitly when reloading.
    """
    from hashlib import sha256
    import json
    import os
    from pathlib import Path
    from tempfile import TemporaryDirectory

    if type(include_base_path) is not bool:
        raise TypeError("include_base_path must be a boolean")
    destination = Path(destination)
    if "\x00" in os.fspath(destination):
        raise ValueError("Invalid adapter destination")
    if os.path.lexists(destination):
        raise FileExistsError(destination)
    torch = require_torch()
    try:
        from peft import get_peft_model_state_dict
        from safetensors import SafetensorError
        from safetensors.torch import load_file, save_file
    except ModuleNotFoundError as exc:
        if exc.name in ("peft", "safetensors"):
            raise ImportError("Install forest-p[lora] to export PEFT adapters") from exc
        raise

    cfg, params = _adapter_state(model)
    configuration = cfg.to_dict()
    configuration.update(inference_mode=True, target_modules=sorted(cfg.target_modules))
    if not include_base_path:
        configuration["base_model_name_or_path"] = None
    config_bytes = json.dumps(configuration, sort_keys=True, indent=2, allow_nan=False).encode()
    snapshot = {k: v.detach().to("cpu", copy=True).contiguous() for k, v in params.items()}
    expected = {k.removesuffix(".default.weight") + ".weight": v for k, v in snapshot.items()}
    if not all(torch.isfinite(t).all().item() for t in expected.values()):
        raise ValueError("Non-finite adapter weights")
    # Ask PEFT for its canonical portable keys without traversing the base state dict.
    state = get_peft_model_state_dict(model, state_dict=snapshot, adapter_name="default", save_embedding_layers=False)
    if state.keys() != expected.keys():
        raise ValueError("Unexpected PEFT adapter keys")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp) / "adapter"
        stage.mkdir(mode=0o700)
        config = stage / "adapter_config.json"
        weights = stage / "adapter_model.safetensors"
        config.write_bytes(config_bytes)
        save_file({k: t.clone() for k, t in state.items()}, weights, metadata={"format": "pt"})
        if (set(stage.iterdir()) != {config, weights} or config.is_symlink() or weights.is_symlink()
                or config.read_bytes() != config_bytes):
            raise ValueError("Unexpected adapter files or configuration")
        try:
            saved = load_file(weights, device="cpu")
        except SafetensorError as exc:
            raise ValueError("Invalid adapter safetensors") from exc
        if (saved.keys() != expected.keys() or any(saved[k].dtype != t.dtype or not torch.equal(saved[k], t)
                                                  for k, t in expected.items())):
            raise ValueError("Adapter weights differ from the model")
        del saved  # Release memory mappings before the Windows directory rename.
        content = weights.read_bytes()
        report = dict(tensor_count=len(expected), parameter_count=sum(t.numel() for t in expected.values()),
                      bytes=len(content), sha256=sha256(content).hexdigest(), config_sha256=sha256(config_bytes).hexdigest())
        _publish_adapter(stage, destination)
        return report
