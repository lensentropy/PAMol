import numpy as np
import pytest

from train_paper_decoder import feature_dimension


def test_decoder_training_config_feature_dimension_uses_raw_feature_matrix():
    features = np.zeros((7, 2053), dtype=np.float32)
    assert feature_dimension(features) == 2053


def test_decoder_training_feature_dimension_rejects_non_matrix():
    with pytest.raises(ValueError):
        feature_dimension(np.zeros(10, dtype=np.float32))
