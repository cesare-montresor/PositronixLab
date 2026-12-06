
from __future__ import annotations

import logging
import math
import os
import tempfile
import time
from collections import OrderedDict
from typing import TYPE_CHECKING

import torch
import torch.nn as nn

from positronixlab.metamodel.metacriterion import MetaCriterion

if TYPE_CHECKING:
    from positronixlab.pipeline import PipelineConfig

logger = logging.getLogger(__name__)


class BaseModel(nn.Module):
    def __init__(self, name: str | None = None, device=None):
        super().__init__()
        self.name = self.__class__.__name__ if name is None else name
        self.timestamp = time.time()
        self.basepath = None
        self.device = device if device is not None else torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    def model_path(self, path=None):
        if path is None and self.basepath is None:
            path = f'./checkpoint/{self.name}.pth'
        elif path is None and self.basepath is not None:
            path = os.path.join(self.basepath, f'{self.name}.pth')
        assert path is not None
        path = os.path.abspath(path)
        return path

    def save(self, path=None):
        """Atomically write the ``state_dict`` (temp file + ``os.replace``)."""
        path = self.model_path(path)
        dirname = os.path.dirname(path)
        os.makedirs(dirname, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(dir=dirname, prefix=".tmp_", suffix=".pth")
        try:
            with os.fdopen(fd, "wb") as f:
                torch.save(self.state_dict(), f)
            os.replace(tmp_path, path)
        except BaseException:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            raise
        return path

    def load(self, path=None):
        """Load a ``state_dict``; raises ``FileNotFoundError`` when *path* is missing."""
        path = self.model_path(path)
        if not os.path.exists(path):
            raise FileNotFoundError(f"No checkpoint at {path}")
        self.load_state_dict(torch.load(path, map_location=self.device, weights_only=True))
        return path


    

class MetaModel(BaseModel):
    """
    A class representing a meta module that can contain multiple sub-modules.
    This class is used to manage and interact with a collection of modules.
    """

    TASK_LIST = ['classification', 'regression','autoencoder']
    LAYER_TYPES = {'fc': nn.Linear, 'cnn': nn.Conv2d, 'decnn': nn.ConvTranspose2d, 'rnn': nn.RNN}
    # TODO: 'transformer' is not implemented; 'rnn' blocks are experimental.
        
    def __init__(self, name, config:PipelineConfig, device=None):
        super().__init__(name=name, device=device)
        self.name = name
        self.config = config
        self.criterion = None

        self.nn_input = None
        self.nn_latent = None
        self.nn_output = None

        self.build_model()
        if device is not None:
            self.device = torch.device(device)
            self.to(self.device)
        else:
            self.to_gpu()

    def forward(self, x):
        assert self.nn_input is not None and self.nn_latent is not None and self.nn_output is not None
        x = self.nn_input(x)
        x = self.nn_latent(x)
        x = self.nn_output(x)
        return x

    def to_gpu(self, num=None):
        has_cuda = torch.cuda.is_available()
        if not has_cuda: 
            logger.warning("No GPU available, CPU fallback")
            self.device = torch.device("cpu")
            self.to("cpu")
        else:
            device_name = "cuda" if num is None else f"cuda:{num}"
            self.device = torch.device(device_name)
            self.to(device_name)

    def print(self, input_size=None):
        """Print a ``torchsummary`` table.

        ``input_size`` is the per-sample shape without batch dim; defaults to
        ``(input_data_shape,)`` for ``fc``/``rnn``. Conv models must pass it
        (e.g. ``(C, H, W)``), since the config only stores the channel count.
        """
        try:
            from torchsummary import summary
        except ImportError as exc:
            raise ImportError(
                "MetaModel.print() requires `torchsummary`. Install with: pip install torchsummary"
            ) from exc
        if input_size is None:
            if self.config.model_type in ("cnn", "decnn"):
                raise ValueError(
                    "MetaModel.print() needs input_size=(C, H, W) for conv models."
                )
            input_size = (self.config.input_data_shape,)
        # torchsummary only accepts "cuda" / "cpu" (not "cuda:1").
        summary(self, input_size=tuple(input_size), device=torch.device(self.device).type)
        print(f"Model size: {self.get_model_size():.2f} MB")

    def to_cpu(self):
        self.device = torch.device("cpu")
        self.to("cpu")

    def loss(self, x, y, y_hat):
        if self.criterion is None:
            raise ValueError("Criterion not defined. Please set a criterion before calling loss.")
        return self.criterion.loss(x, y, y_hat)
        
    def build_model(self):
        task = self.config.task
        model_type = self.config.model_type
        self.criterion = MetaCriterion(self.config)

        if self.config.task not in MetaModel.TASK_LIST:
            raise ValueError(f"Task must be one of {MetaModel.TASK_LIST}, got {task}")
        if self.config.model_type not in MetaModel.LAYER_TYPES:
            raise ValueError(f"Model type must be one of {MetaModel.LAYER_TYPES}, got {model_type}")
        
        self.build_model_input()
        self.build_model_latent()
        self.build_model_output()


    ## Build NN INPUT
    def build_model_input(self):
        self.nn_input = nn.Sequential()
        for layer_num in range(self.config.input_num_layers):
            name = f'input_{self.config.model_type}_{layer_num}'
            block = self.build_model_input_block(layer_num)
            self.nn_input.add_module(name, block)
    

    ## Build NN LATENT
    def build_model_latent(self):
        self.nn_latent = nn.Identity()  # Placeholder for latent layer, can be extended later if needed
    
    
    ## Build NN OUTPUT
    def build_model_output(self):
        self.nn_output = nn.Sequential()  # Placeholder for output layer, can be extended later if needed 

        num_layers = self.config.output_num_layers if self.config.task != 'autoencoder' else self.config.input_num_layers

        for layer_num in range(num_layers):
            layer_name = f'output_{self.config.model_type}_{layer_num}'
            if self.config.task == 'autoencoder':
                block = self.build_model_output_block_autoencoder(layer_num)
            else:
                block = self.build_model_output_block(layer_num)
            self.nn_output.add_module(layer_name, block)
        
## General block parts
    def block_activation(self, name):
        # activation
        if name == 'relu':
            return nn.ReLU()
        if name == 'sigmoid':
            return nn.Sigmoid()
        if name == 'tanh':
            return nn.Tanh()
        if name == 'leaky_relu':
            return nn.LeakyReLU()
        if name == 'elu':
            return nn.ELU()
        
        raise ValueError(f"Unsupported activation function: {name}")
    
## General block parts
    def block_layer(self, model_type, input_dim, output_dim= None):
        if output_dim is None:
            output_dim = input_dim 
        # layer
        if model_type == 'fc':
            return nn.Linear(input_dim, output_dim)
        if model_type == 'cnn':
            padding = self.config.cnn_kernel_size // 2
            return nn.Conv2d(input_dim, output_dim, kernel_size=self.config.cnn_kernel_size, stride=1, padding=padding)
        if model_type == 'decnn':
            padding = self.config.cnn_kernel_size // 2
            return nn.ConvTranspose2d(input_dim, output_dim, kernel_size=self.config.cnn_kernel_size, stride=1, padding=padding)
        if model_type == 'rnn':
            return nn.RNN(input_dim, output_dim, batch_first=True)
        # if model_type == 'transformer':
        #     return nn.TransformerEncoderLayer(d_model=self.options.input_hidden_dim, nhead=8, dim_feedforward=self.options.hidden_dim)
        
        raise ValueError(f"Unsupported model type: {model_type}")
    
    def block_batch_norm(self, model_type, input_dim):
        # batch normalization
        if model_type in ('fc', 'rnn'):
            return nn.BatchNorm1d(input_dim)
        elif model_type in ('cnn', 'decnn'):
            if self.config.task == 'autoencoder':
                return nn.GroupNorm(input_dim, input_dim)
            else:    
                return nn.BatchNorm2d(input_dim) 
        # elif model_type == 'transformer':
        #     return nn.LayerNorm(output_dim)  # LayerNorm
        else:
            raise ValueError(f"Unsupported model type for batch normalization: {model_type}")

## Build INPUT block
    def build_model_input_block(self, layer_num):
        
        reduce_every = self.config.input_reduce_every
        dropout_every = self.config.input_dropout_every
        batch_norm = self.config.input_batch_norm
        input_residual = self.config.input_residual

        # Same cadence as the output blocks: every ``reduce_every``-th layer (1-based).
        reduce_dim = reduce_every > 1 and (layer_num + 1) % reduce_every == 0
        is_first_layer = layer_num == 0


        # handle input player 
        if is_first_layer: 
            input_dim = self.config.input_data_shape
            output_dim = self.config.input_hidden_dim  
        else:
            last_size = self.last_layer_size()
            input_dim = self.config.input_hidden_dim if last_size is None else last_size[1]
            output_dim = input_dim // 2 if reduce_dim else input_dim
       


        input = OrderedDict()
        
        input['layer'] = self.block_layer(self.config.model_type, input_dim, output_dim)
        input['activation'] = self.block_activation(self.config.activation)
        if batch_norm:
            input['batch_norm'] = self.block_batch_norm(self.config.model_type, output_dim)

        # dropout
        if dropout_every > 0 and (layer_num + 1) % dropout_every == 0:
            input['dropout'] = nn.Dropout(self.config.dropout)

        block = nn.Sequential(input)
        if input_residual and not is_first_layer and input_dim == output_dim:
            
            block = ResNet(block)

        return block
    
## Build OUTPUT block
    def build_model_output_block(self, layer_num):

        reduce_every = self.config.output_reduce_every
        dropout_every = self.config.output_dropout_every
        batch_norm = self.config.output_batch_norm
        output_residual = self.config.output_residual
        
        reduce_dim = reduce_every > 1 and (layer_num + 1) % reduce_every == 0

        is_first_layer = layer_num == 0
        is_last_layer = layer_num == self.config.output_num_layers - 1


        # handle latent -> output 
        last_size = self.last_layer_size()
        if is_last_layer:
            assert last_size is not None
            input_dim = last_size[1]
            output_dim = self.config.output_data_shape
        elif is_first_layer:
            assert last_size is not None
            input_dim = last_size[1]
            output_dim = self.config.output_hidden_dim
        else:
            input_dim = self.config.output_hidden_dim if last_size is None else last_size[1]
            output_dim = input_dim // 2 if reduce_dim else input_dim



        output = OrderedDict()
        
        model_type = self.config.model_type
        if self.config.task in ['classification', 'regression']:
            model_type = 'fc'  # For classification and regression, we use fully connected layers

        if is_first_layer and self.config.model_type == 'cnn' and model_type == 'fc':
            output['pool'] = nn.AdaptiveAvgPool2d(1)
            output['flatten'] = nn.Flatten()

        output['layer'] = self.block_layer(model_type, input_dim, output_dim)

        # The last layer emits raw logits / regression targets: no activation,
        # normalization or dropout on it (the criterion applies softmax etc.).
        if not is_last_layer:
            output['activation'] = self.block_activation(self.config.activation)
            if batch_norm:
                output['batch_norm'] = self.block_batch_norm(model_type, output_dim)

            # dropout
            if dropout_every > 0 and (layer_num + 1) % dropout_every == 0:
                output['dropout'] = nn.Dropout(self.config.dropout)

        block = nn.Sequential(output)
        # A pool+flatten block changes the tensor shape, so it cannot carry a residual skip.
        if output_residual and not is_last_layer and input_dim == output_dim and "pool" not in output:
            block = ResNet(block)
        

        return block

    def build_model_output_block_autoencoder(self, layer_num):

        dropout_every = self.config.output_dropout_every
        batch_norm = self.config.output_batch_norm
        output_residual = self.config.output_residual

        num_layers = self.config.input_num_layers
        is_last_layer = layer_num == num_layers - 1

        # handle latent -> output
        assert self.nn_input is not None
        cur_block = self.nn_input[((num_layers - 1) - layer_num)]
        if isinstance(cur_block, ResNet):
            cur_block = cur_block.module  # Unwrap ResNet if it is a residual block
        size = self.layer_size(cur_block.layer)
        assert size is not None
        input_dim, output_dim = size
        input_dim, output_dim = output_dim, input_dim  # Reverse the dimensions for autoencoder



        output = OrderedDict()
        
        model_type = self.config.model_type
        if model_type == 'cnn':
            model_type = 'decnn'
        
        output['layer'] = self.block_layer(model_type, input_dim, output_dim)
        
        output['activation'] = self.block_activation(self.config.activation)
        if batch_norm:
            output['batch_norm'] = self.block_batch_norm(self.config.model_type, output_dim)
        
        # dropout
        if dropout_every > 0 and (layer_num + 1) % dropout_every == 0:
            output['dropout'] = nn.Dropout(self.config.dropout)

        block = nn.Sequential(output)
        if output_residual and not is_last_layer and input_dim == output_dim:
            block = ResNet(block)
        

        return block



    ## Utility 

    def last_layer(self):
        out_layer = self.last_output_layer()
        if out_layer is not None:
            return out_layer
        in_layer = self.last_input_layer()
        return in_layer
    
    def last_layer_size(self):
        out_size = self.last_output_layer_size()
        if out_size is not None:
            return out_size
        in_size = self.last_input_layer_size()
        return in_size 

    
    def last_input_layer(self):
        if self.nn_input is None:
            return None
        last_input = list(self.nn_input)
        if len(last_input) == 0:
            return None
        last_input = last_input[-1]
        
        if last_input is None:
            return None
        if isinstance(last_input, ResNet):
            last_input = last_input.module
        return last_input.layer
    
    def last_input_layer_size(self):
        li = self.last_input_layer()
        return self.layer_size(li)
    
    def last_output_layer(self):
        if self.nn_output is None:
            return None
        last_output = list(self.nn_output)
        if len(last_output) == 0:
            return None
        last_output = last_output[-1]

        if last_output is None:
            return None
        if isinstance(last_output, ResNet):
            last_output = last_output.module
        return last_output.layer
    
    def last_output_layer_size(self):
        lo = self.last_output_layer()
        return self.layer_size(lo)
        

    def layer_size(self, layer):
        if layer is None:
            return None
        if isinstance(layer, ResNet):
            layer = layer.module
        if isinstance(layer, nn.Sequential) and hasattr(layer, 'layer'):
            layer = layer.layer
        if isinstance(layer, nn.Linear):
            return (layer.in_features, layer.out_features)
        if isinstance(layer, (nn.Conv1d, nn.Conv2d, nn.Conv3d, nn.ConvTranspose1d, nn.ConvTranspose2d, nn.ConvTranspose3d)):
            return (layer.in_channels, layer.out_channels)
        if isinstance(layer, (nn.RNN, nn.LSTM, nn.GRU)):
            return (layer.input_size, layer.hidden_size)
        # elif isinstance(lo, (nn.TransformerEncoderLayer, nn.TransformerDecoderLayer)):
        #     return (lo.d_model, lo.d_model)
        
        raise ValueError(f"Unsupported layer type: {type(layer)}")
    
    def get_model_size(self):
        param_size = sum(p.numel() * p.element_size() for p in self.parameters())
        buffer_size = sum(b.numel() * b.element_size() for b in self.buffers())
        return (param_size + buffer_size) / 1024**2  # In MB
    
    def nmum_fop(self):
        """
        Returns the number of floating point operations (FLOPs) in the model.
        This is a rough estimate and may not be accurate for all layer types.
        """
        flops = 0
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                flops += layer.in_features * layer.out_features
            elif isinstance(layer, (nn.Conv1d, nn.Conv2d, nn.Conv3d)):
                flops += layer.in_channels * layer.out_channels * math.prod(layer.kernel_size)
            elif isinstance(layer, (nn.RNN, nn.LSTM, nn.GRU)):
                flops += layer.input_size * layer.hidden_size
            # elif isinstance(layer, (nn.TransformerEncoderLayer, nn.TransformerDecoderLayer)):
            #     flops += layer.d_model * layer.d_model
        return flops
        

# resnet utility module
class ResNet(nn.Module):
    def __init__(self, module: nn.Module| OrderedDict):
        super().__init__()
        if isinstance(module, OrderedDict):
            module = nn.Sequential(module)
        self.module = module

    def forward(self, inputs):
        return self.module(inputs) + inputs
    
