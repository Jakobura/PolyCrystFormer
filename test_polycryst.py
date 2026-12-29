import unittest
import torch
from polycryst import *

class TestPolyCrystFormer(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2); seed_all(42)
        self.x,self.y,self.h=make_synthetic(4,199)
        self.model=PolyCrystFormer().eval()
    def test_bounds_monotonicity(self):
        with torch.no_grad(): l,h=self.model(self.x)
        self.assertTrue((h>=0).all())
        self.assertTrue((l>=self.x[...,7]-1e-7).all())
        self.assertTrue((l<=self.x[...,5]+1e-7).all())
        self.assertTrue((torch.diff(l,dim=-1)>=-1e-7).all())
    def test_causality(self):
        x2=self.x.clone(); x2[:,12:,1]+=2.
        with torch.no_grad(): a,_,weights=self.model(self.x,True); b,_=self.model(x2)
        torch.testing.assert_close(a[:,:12],b[:,:12],atol=1e-6,rtol=1e-6)
        self.assertEqual(float(weights.triu(1).abs().max()),0.)
    def test_zero_elapsed_time(self):
        x=self.x.clone(); x[:,0,0]=0
        with torch.no_grad(): l,_=self.model(x)
        torch.testing.assert_close(l[:,0],x[:,0,7])
    def test_gradients(self):
        loss,_,_=loss_fn(self.model,self.x,self.y)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in self.model.parameters() if p.grad is not None))
    def test_data_reproducible(self):
        a=make_synthetic(3,77); b=make_synthetic(3,77)
        for x,y in zip(a,b): torch.testing.assert_close(x,y)
    def test_no_test_overlap(self):
        x,_,_=make_synthetic(4,101); y,_,_=make_synthetic(4,303)
        self.assertFalse(torch.eq(x[:,None],y[None]).all(dim=-1).all(dim=-1).any())
if __name__=='__main__': unittest.main(verbosity=2)
