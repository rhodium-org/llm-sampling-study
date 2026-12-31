"""llm-sampling-study REQ-0010. usage: dump.py recording.npz out_dir   Recorded keys and the last prompt token's queries as raw files
in the engine's layout. Values were not recorded, so each layer gets the next layer's keys as values: their content does not
change the time of exact attention."""
import os, sys, numpy as np
z = np.load(sys.argv[1]); n = int(z["prompt"]); k = z["k"][:, :, :n].transpose(0, 2, 1, 3); os.makedirs(sys.argv[2], exist_ok=True)
k.tofile(sys.argv[2] + "/k.bin"); np.roll(k, -1, 0).tofile(sys.argv[2] + "/v.bin")
z["q"][:, :, n - 1 - int(z["first"])].astype(np.float32).tofile(sys.argv[2] + "/q.bin"); print(n, "cells", k.shape)
