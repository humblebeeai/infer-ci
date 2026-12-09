"""Tests for pos_label in the binary metrics and the zero-denominator deprecation."""

import numpy as np
import pytest

from infer_ci.utils import binarize_labels


# --- binarize_labels -------------------------------------------------------

def test_binarize_string_labels():
    y_true, y_pred = binarize_labels(["yes", "no", "yes"], ["yes", "yes", "no"], pos_label="yes")
    assert y_true.tolist() == [1, 0, 1]
    assert y_pred.tolist() == [1, 1, 0]


def test_binarize_pos_label_zero_flips_the_classes():
    y_true, y_pred = binarize_labels([0, 1, 1], [1, 0, 1], pos_label=0)
    assert y_true.tolist() == [1, 0, 0]
    assert y_pred.tolist() == [0, 1, 0]


def test_binarize_default_keeps_0_1_labels():
    y_true, y_pred = binarize_labels([0, 1, 1, 0], [0, 1, 0, 0])
    assert y_true.tolist() == [0, 1, 1, 0]
    assert y_pred.tolist() == [0, 1, 0, 0]
    assert binarize_labels([True, False], [True, True])[0].tolist() == [1, 0]


@pytest.mark.parametrize("labels", [[1, 2, 2], ["yes", "no", "yes"]])
def test_binarize_default_rejects_other_labels(labels):
    # Without pos_label, two labels such as {1, 2} are not treated as binary by accident.
    with pytest.raises(ValueError, match="binary values"):
        binarize_labels(labels, labels)


def test_binarize_explicit_pos_label_accepts_1_2():
    assert binarize_labels([1, 2, 2], [1, 1, 2], pos_label=2)[0].tolist() == [0, 1, 1]


def test_binarize_single_label():
    assert binarize_labels([0, 0], [0, 0])[0].tolist() == [0, 0]
    assert binarize_labels([2, 2], [2, 2], pos_label=1)[0].tolist() == [0, 0]
    assert binarize_labels(["a", "a"], ["a", "a"], pos_label="a")[1].tolist() == [1, 1]


def test_binarize_rejects_more_than_two_labels():
    with pytest.raises(ValueError, match="only for binary classification"):
        binarize_labels([0, 1, 2], [0, 1, 2], pos_label=1)


def test_binarize_rejects_pos_label_not_in_two_labels():
    with pytest.raises(ValueError, match=r"pos_label='c' is not one of the labels \['a', 'b'\]"):
        binarize_labels(["a", "b"], ["a", "b"], pos_label="c")
