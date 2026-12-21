from io import StringIO

import numpy as np
import pytest

from scripts.winter_trial import HEADER, parse


def test_native_log_strips_commands_and_unobserved_fields():
    messages = ["EV,13000000,10", "MODE,1234,foo,2,1", "EV,18000000,11"]
    messages.extend(f"NKF1,{t},x,x,x,1,2,3,x,4,5,6,x,x,x,x" for t in range(0, 20000001, 40000))
    stream = "\n".join([HEADER, *messages])
    stamps, vel, pos, anchors = parse(StringIO(stream))
    assert len(stamps) == 501 and np.array_equal(vel[0], [1, 2, 3])
    assert np.array_equal(pos[0], [4, 5, 6])
    assert anchors.tolist() == [14000000, 15000000, 16000000, 17000000]
    for bad in (
        stream.replace("EV,18000000,11", ""),
        stream.replace("1,2,3,", "nan,2,3,"),
        stream.replace("VN,VE", "VE,VN"),
        stream + "\n" + messages[-1],
    ):
        with pytest.raises(ValueError):
            parse(StringIO(bad))
