import numpy as np
import pytest

from ml_genn import InputLayer, Layer, SequentialNetwork
from ml_genn.compilers import InferenceCompiler
from ml_genn.connectivity import AvgPoolConv2D
from ml_genn.initializers import Normal, Uniform, Wrapper
from ml_genn.neurons import IntegrateFire, BinarySpikeInput


@pytest.mark.parametrize("prefer_in_memory_connect", [True, False])
@pytest.mark.parametrize(
    "weight",
    [np.full((1, 1, 1, 1), 2.0),
     2.0,
     Uniform(min=2.0, max=2.0),
     Normal(mean=2.0, sd=0.0)],
    ids=["array", "constant", "uniform", "normal"])
def test_avg_pool_conv_2d_weight(weight, prefer_in_memory_connect, request):
    """Check that array, constant, Uniform and Normal weights are all
    divided by the pool area
    """
    x = np.ones((1, 4, 4, 1))
    y_true = np.full((1, 4), 2.0)

    network = SequentialNetwork()
    with network:
        input = InputLayer(BinarySpikeInput(), (4, 4, 1))
        output = Layer(
            AvgPoolConv2D(
                weight, filters=1, pool_size=2, conv_size=1, flatten=True
            ),
            IntegrateFire(
                v_thresh=np.float64(np.finfo(np.float32).max), readout="var"
            ),
        )

    compiler = InferenceCompiler(
        evaluate_timesteps=2, prefer_in_memory_connect=prefer_in_memory_connect
    )
    compiled_net = compiler.compile(network, request.keywords.node.name)

    with compiled_net:
        metrics, _ = compiled_net.evaluate(
            {input: x}, {output: y_true}, "mean_square_error"
        )
    assert metrics[output].result < 1e-03


def test_avg_pool_conv_2d_unsupported_weight(request):
    """Check that Wrapper initializers raise NotImplementedError."""
    network = SequentialNetwork()
    with network:
        InputLayer(BinarySpikeInput(), (4, 4, 1))
        Layer(
            AvgPoolConv2D(
                Wrapper("Constant", {"constant": 2.0}),
                filters=1,
                pool_size=2,
                conv_size=1,
                flatten=True,
            ),
            IntegrateFire(readout="var"),
        )

    compiler = InferenceCompiler(evaluate_timesteps=2)
    with pytest.raises(NotImplementedError):
        compiler.compile(network, request.keywords.node.name)
