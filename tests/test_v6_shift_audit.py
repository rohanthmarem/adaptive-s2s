import numpy as np
import pytest

from scripts import v6_shift_audit as audit
from scripts import v6_zed as z


def test_delay_charges_unheard_time_and_never_uses_more_than_the_prefix():
    ref = z.reference(0.8, "happy", 0.16, 0.64)
    truth = np.eye(4)[[0, 0, 2, 2, 2, 2, 2, 2, 0, 0]]
    perfect = audit.error_parts(ref, truth, 0)
    assert perfect["miss"] == pytest.approx(0)
    assert perfect["false_alarm"] == pytest.approx(0)
    assert perfect["wrong_emotion"] == pytest.approx(0)
    delayed = audit.error_parts(ref, truth, 1)
    assert delayed["miss"] == pytest.approx(0.1)
    assert delayed["false_alarm"] == pytest.approx(0.1)
    assert delayed["error"] == pytest.approx(0.2)
    angry = audit.error_parts(ref, np.eye(4)[[1] * 10], 0)
    assert angry["error"] == pytest.approx(1.0)
    assert angry["wrong_emotion"] == pytest.approx(0.6)


def test_rounding_matches_first_readout_and_is_not_a_free_deletion():
    ref = z.reference(0.23, "angry", 0.09, 0.19)
    score = np.eye(4)[[0, 1]]
    assert audit.error_parts(ref, score, 0)["error"] == pytest.approx(0.05 / 0.23)
    with pytest.raises(ValueError):
        audit.error_parts(ref, score[:1], 0)
