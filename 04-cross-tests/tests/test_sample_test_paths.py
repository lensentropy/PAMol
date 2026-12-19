from sample_test import relative_pocket_stem


def test_final_test_sampler_keeps_output_under_proteins_for_absolute_paths():
    stem = relative_pocket_stem("/data/crossdock/test_data/targetA/protein.pdb")
    assert stem.as_posix() == "targetA/protein"


def test_final_test_sampler_rejects_parent_traversal():
    import pytest
    with pytest.raises(ValueError):
        relative_pocket_stem("../../outside/protein.pdb")
