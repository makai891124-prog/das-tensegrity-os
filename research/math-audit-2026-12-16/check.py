from pathlib import Path
import sys
root = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
sys.path.insert(0, str(root))

import torch as t
sys.path.insert(0, str(root / "python"))
import tensegrity_lm as lm

t.set_num_threads(1)
t.manual_seed(73)
block = lm.SymplecticBlock(8, 0, num_heads=2, num_struts=2, strut_hidden=8).eval()
x = t.randn(1, 4, 8)
y = t.randn_like(x)
z = t.cat([x.flatten(), y.flatten()])
def forward(v):
    a, b = v.chunk(2)
    return t.cat([j.flatten() for j in block.forward_step(a.view_as(x), b.view_as(y))])
J = t.autograd.functional.jacobian(forward, z).double()
I = t.eye(x.numel(), dtype=t.double)
Z = t.zeros_like(I)
O = t.cat((t.cat((Z,I),1), t.cat((-I,Z),1)))
defect = (J.T @ O @ J - O).norm()
a, b = block.forward_step(x, y)
yr = b - block.res_scale * block.g_moe(a)
xr = a - block.res_scale * block.f_seq(yr)
err = max((x-xr).abs().max(), (y-yr).abs().max())
print("inverse_max det symplectic_F", err.item(), J.det().item(), defect.item())
assert err < 1e-5 and abs(J.det()-1)<1e-4 and defect > 1e-3

def test_suffix(module, x, n, factor):
    y = x.clone()
    y[:,n:] = factor * t.randn_like(y[:,n:])
    return (module(x)[:,:n]-module(y)[:,:n]).abs().max().item()

with t.no_grad():
    u = t.randn(1, 64, 8)
    # Mean alpha first matters when S is no longer zero.
    d = test_suffix(block.f_seq, u, 33, 1)
    first = test_suffix(block.f_seq, u, 31, 1)
    m = test_suffix(block.g_moe, u, 16, 100)
    block.g_moe.metabolic_skip_ratio = 0.
    m0 = test_suffix(block.g_moe, u, 16, 100)
    print("Delta 33/31, MoE on/off", d, first, m, m0)
    assert min(d,m)>1e-6 and max(first,m0)<1e-6
    r = lm.QuatSU2RoPE(4)
    e = t.eye(4)[:,None,None,:].expand(-1,1,3,-1).contiguous()
    M = r(e)[:,0].transpose(0,1).transpose(1,2)
    rel = (M[0].T@M[1]-M[1].T@M[2]).norm()
    assert rel>0.1 and (M.transpose(1,2)@M-t.eye(4)).norm()<1e-5
    print("relative defect", rel.item())
