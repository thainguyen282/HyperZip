"""Cross-model adapter generators with shared conditioning encoders."""

from pathlib import Path

import torch
from torch import nn

from .model import generated_lora, target_spec


class ModelEncoder(nn.Module):
    """Encode the model ID, layer count, and hidden width directly."""
    def __init__(self):
        super().__init__()
        self.projection = nn.Linear(3, 32)
        self.norm = nn.LayerNorm(32)

    def forward(self, ids, properties):
        features = torch.log1p(properties.to(dtype=self.projection.weight.dtype))
        inputs = torch.cat((ids.unsqueeze(-1).to(dtype=features.dtype), features), dim=-1)
        return self.norm(self.projection(inputs))


class SharedEncoders(nn.Module):
    """Shared document and identity encoders across both model branches."""
    def __init__(self, layer_count, module_names, model_properties=None):
        super().__init__()
        self.module_names = sorted(module_names)
        self.document_encoder = nn.Sequential(nn.Linear(512, 512), nn.LayerNorm(512))
        self.model_encoder = (ModelEncoder() if model_properties is not None else
                              nn.Sequential(nn.Embedding(2, 32), nn.LayerNorm(32)))
        if model_properties is not None:
            self.register_buffer('model_properties', torch.tensor(
                [model_properties[key] for key in ('3b', '8b')], dtype=torch.float32))
        self.layer_encoder = nn.Sequential(nn.Embedding(layer_count, 32), nn.LayerNorm(32))
        self.module_encoder = nn.Sequential(nn.Embedding(len(self.module_names), 32), nn.LayerNorm(32))

    def encode_model(self, ids):
        if hasattr(self, 'model_properties'):
            return self.model_encoder(ids, self.model_properties[ids])
        return self.model_encoder(ids)


def load_shared_encoders(contract, state, hyper, device):
    metadata = contract.get('shared_encoders')
    if metadata is None:
        return None
    if hyper.config.architecture != 'four_block':
        raise ValueError('Shared encoders require the four_block architecture')
    if metadata.get('model_properties') is not None and metadata.get('model_encoder_type') != 'direct':
        raise ValueError('Embedded model encoder checkpoints are no longer supported')
    shared = SharedEncoders(metadata['layer_count'], metadata['module_names'],
                            metadata.get('model_properties')).to(device).eval()
    prefix = 'shared_encoders.'
    shared.load_state_dict({key[len(prefix):]: value for key, value in state.items()
                            if key.startswith(prefix)}, strict=True)
    return shared


def save_model_architecture(model, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / 'model_architecture.txt').open('w') as stream:
        print(model, file=stream)


class CrossModelHypernetworkModel(nn.Module):
    """Pair frozen 3B/8B backbones with separate 512-context hypernetworks.

    Pass mappings keyed by ``3b`` and ``8b``. Hypernetworks must use the
    existing HyperConfig interface and have no internal context projection.
    Forward applies the selected generated adapters for that forward pass.
    This wrapper does not implement activation checkpointing or a training loop.
    """

    MODEL_IDS = ('3b', '8b')

    def __init__(self, backbones, hypernetworks, native_dim, separate_projections=False):
        super().__init__()
        if set(backbones) != set(self.MODEL_IDS) or set(hypernetworks) != set(self.MODEL_IDS):
            raise ValueError('Expected exactly the 3b and 8b models')
        if type(native_dim) is not int or native_dim < 1:
            raise ValueError('native_dim must be a positive integer')
        if backbones['3b'] is backbones['8b'] or hypernetworks['3b'] is hypernetworks['8b']:
            raise ValueError('Backbones and hypernetworks must be separate instances')
        if {id(p) for p in hypernetworks['3b'].parameters()} & {id(p) for p in hypernetworks['8b'].parameters()}:
            raise ValueError('Hypernetworks must not share parameters')
        for model_id in self.MODEL_IDS:
            hyper = hypernetworks[model_id]
            if (getattr(hyper, 'context_dim', None) != 512 or
                    getattr(hyper.config, 'projection', None) != 'none' or
                    getattr(hyper.config, 'architecture', None) == 'perceiver'):
                raise ValueError('Each hypernetwork must accept a 512-dimensional vector without a projection')
            targets = tuple(sorted({item['module'] for item in hyper.spec}))
            if target_spec(backbones[model_id], targets) != hyper.spec:
                raise ValueError(f'Hypernetwork targets do not match {model_id} backbone')
        self.backbones = nn.ModuleList(backbones[key].eval().requires_grad_(False) for key in self.MODEL_IDS)
        self.hypernetworks = nn.ModuleList(hypernetworks[key] for key in self.MODEL_IDS)
        if all(hyper.config.architecture == 'four_block' for hyper in self.hypernetworks):
            specs = [item for hyper in self.hypernetworks for item in hyper.spec]
            properties = {key: [backbones[key].config.num_hidden_layers, backbones[key].config.hidden_size]
                          for key in self.MODEL_IDS}
            self.shared_encoders = SharedEncoders(max(item['layer'] for item in specs) + 1,
                                                  {item['module'] for item in specs}, properties)
            if any(hasattr(hyper, 'document_encoder') for hyper in self.hypernetworks):
                raise ValueError('Build four_block branches with shared_encoders=True')
        self.context_projection = (nn.ModuleList([nn.Linear(native_dim, 512) for _ in self.MODEL_IDS])
                                   if separate_projections else nn.Linear(native_dim, 512))

    def _index(self, model_id):
        if model_id not in self.MODEL_IDS:
            raise ValueError(f'Unknown model identity: {model_id!r}')
        return self.MODEL_IDS.index(model_id)

    def train(self, mode=True):
        super().train(mode)
        for backbone in self.backbones:
            backbone.eval()
        return self

    def context(self, model_id, embedding):
        """Project one finite native document embedding for either model."""
        index = self._index(model_id)
        projection = self.context_projection[index] if isinstance(self.context_projection, nn.ModuleList) else self.context_projection
        if (embedding.ndim != 1 or embedding.numel() != projection.in_features
                or not torch.isfinite(embedding).all()):
            raise ValueError('Expected one finite native document embedding')
        return projection(embedding.to(dtype=projection.weight.dtype))

    def generate_adapters(self, model_id, embedding):
        index = self._index(model_id)
        hyper = self.hypernetworks[index]
        context = self.context(model_id, embedding)
        if hyper.config.architecture == 'four_block':
            return hyper(context, model_id=model_id, encoders=self.shared_encoders)
        return hyper(context)

    def forward(self, model_id, input_ids, embedding, **kwargs):
        index = self._index(model_id)
        hyper = self.hypernetworks[index]
        factors = self.generate_adapters(model_id, embedding)
        kwargs.pop('use_cache', None)
        with generated_lora(self.backbones[index], factors, hyper.config.alpha, hyper.config.rank):
            return self.backbones[index](input_ids=input_ids, use_cache=False, **kwargs)
