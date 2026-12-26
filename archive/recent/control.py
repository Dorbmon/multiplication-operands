"""Repeat the diagnostic that motivated using layout-invariant expert products.

This saves only identity controls. Its output must never replace selection data.
"""
import os

def extract(o):
    assert o['bs']==18 and len(o['pairs'])==54
    z={k:o[k]for k in ('bs','pairs','meta')}
    # The initial development run predated the explicit implementation tag.
    z['meta']=dict(z['meta'],experts='vendor')
    for field in ('ids','digit_logits'):
        z[field]={k:o[field][k]for k in ('reference','identity','sham')}
    return z

def main():
    import torch
    from runtime import Model,archive
    from panel import sample
    from plans import scan
    from interchange import perform
    assert os.environ.get('Q4_VENDOR')=='1'
    with torch.inference_mode():
        model=Model('q4')
        o=perform(model,sample('dev'),scan(len(model.layers)),18)
        o['bs']=18
        archive('q4_vendor_controls',extract(o))
if __name__=='__main__':main()
