import numpy as np

from src.models import BASE, build_model, make_targets, predict_classes, to_class_probabilities


def test_architecture():
    m = build_model({**BASE, "units": [8, 4]}, 87)
    assert m.output_shape == (None, 5)


def test_probabilites_et_classes():
    m = build_model(BASE, 10)
    p = to_class_probabilities(m.predict(np.zeros((3, 10), "float32"), verbose=0), BASE["head"])
    assert p.shape == (3, 5) and np.allclose(p.sum(1), 1, atol=1e-5)
    assert set(predict_classes(p, BASE["head"])) <= {0, 1, 2, 3, 4}


def test_cibles():
    assert make_targets(np.array([0, 4]), "softmax").tolist() == [0, 4]
