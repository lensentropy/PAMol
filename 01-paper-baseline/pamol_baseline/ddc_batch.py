"""Keep the public DDC state size, returning only real rows."""
import numpy as np

def predict_rows(model, rows, temp=0):
    size = int(getattr(model, "batch_input_length", 256))
    if size < 1:
        raise ValueError("Invalid DDC state size")
    smiles, scores = [], []
    for start in range(0, len(rows), size):
        x = np.asarray(rows[start:start+size], dtype=np.float32)
        n = len(x)
        if n < size:
            x = np.concatenate((x, np.repeat(x[-1:], size-n, axis=0)))
        result = model.predict_batch(x, temp=temp)
        if result is None:
            smiles.extend([None]*n)
            scores.extend([None]*n)
            continue
        values, nll = result
        if len(values) != size:
            raise ValueError("Unexpected number of DDC outputs")
        smiles.extend(values[:n])
        scores.extend([None]*n if nll is None else nll[:n])
    return smiles, scores
