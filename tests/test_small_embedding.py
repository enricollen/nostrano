from nostrano.train.small_embedding import keep_layers


def test_keep_layers_spreads_and_keeps_ends():
    assert keep_layers(22, 6) == [0, 4, 8, 13, 17, 21]
    assert keep_layers(22, 1) == [0]
    assert keep_layers(22, 22) == list(range(22))
