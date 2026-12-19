import numpy as np
import pytest
from pamol_baseline.ddc_batch import predict_rows

@pytest.mark.parametrize("n",[1,255,256,257,1000,25600])
def test_tail(n):
    class Decoder:
        def predict_batch(self,x,temp):
            assert len(x)==256 and temp==0
            return x[:,0],None
    assert predict_rows(Decoder(),np.arange(n)[:,None])[0]==list(range(n))
