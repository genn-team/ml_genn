from pytest import raises

from ml_genn import InputLayer, Layer, SequentialNetwork
from ml_genn.connectivity import Dense
from ml_genn.neurons import BinarySpikeInput, IntegrateFire
from ml_genn.serialisers import Numpy


def test_load_unknown_checkpoint(tmp_path):
    """
    Test load network from unknown checkpoint error
    """
    network = SequentialNetwork()
    with network:
        InputLayer(BinarySpikeInput(), 10)
        Layer(Dense(1.0), IntegrateFire(v_thresh=1.0), 10)

    serialiser = Numpy(str(tmp_path))

    with raises(RuntimeError):
        network.load(("unknown",), serialiser)
