import torch
from common import *
def test():
    x, y = torch.randn(3, 896), torch.randn(3, 896); s = torch.randint(0, 2, (1024,)) * 2. - 1
    assert torch.allclose((x * y).sum(-1), (rotate(x, s) * rotate(y, s)).sum(-1), atol=1e-3)
    assert abs(r_c(.5) - 2/3) < 1e-9 and abs(r_c(1/16) - .516) < 1e-3
    assert r_c_optimist(.1, 0) == r_c(.1) and abs(r_c_optimist(.1, 1e6) - .1) < 1e-4
    # the thesis' own iteration model must grow a location above r_c and starve one below it
    for r, grows in ((r_c(.1) + .03, True), (r_c(.1) - .03, False)):
        pb, p = .99, .01
        for _ in range(3000): a = 1 - (pb*.1 + p*r); pb, p = pb*.1*(1+a) + a*a, p*r*(1+a)
        assert (p > .02) == grows, (r, p)
test(); print("ok")
