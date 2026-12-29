"""Run with python -B test_heads.py. Pure CPU and in-memory checkpoints."""
import io
import unittest

import torch
if __package__:
    from . import heads as h
else:
    import heads as h


def fixed_design():
    # M[0] = H_0, M[1] = H_0 - H_1, contrasting actions 1 vs 0.
    m = torch.zeros(2, 2, 3)
    m[:, 0, :2] = torch.tensor([-1., 1.])
    m[1, 1, :2] = torch.tensor([1., -1.])
    return dict(M=m, v=torch.tensor([.2, -.3]), p=torch.tensor([.25, .75]),
                indices=torch.tensor([[0, 1], [1, 1]]), z=torch.tensor([[1., 0.], [-1., 1.]]))


class TestHeads(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(176)
        self.x = torch.randn(2, 3, 4)
        self.future = torch.randn(2, 3, 4, 5)
        self.mask = torch.tensor([[True, True, False], [True, True, True]])

    def test_mc_conditional_probability_and_capacity(self):
        a, b = h.ReturnHead(4, 5, 12), h.DirectCritic(4, 5, 12)
        count = lambda m: sum(p.numel() for p in m.parameters() if p.requires_grad)
        self.assertEqual(count(a), count(b))
        b.load_state_dict(a.state_dict())
        built = a(self.x, self.future)
        reference = torch.stack([a(self.x, y) for y in self.future.unbind(2)]).mean(0)
        self.assertEqual(tuple(built.shape), (2, 3))
        self.assertTrue(((built > 0) & (built < 1)).all())
        torch.testing.assert_close(built, reference)
        torch.testing.assert_close(a(self.x, torch.zeros_like(self.future[:,:,0])), b(self.x))
        future = self.future.requires_grad_()
        a(self.x, future).sum().backward()
        self.assertGreater(float(future.grad.abs().sum()), 0)
        with self.assertRaises(ValueError):
            a(self.x, future[:, :, :0])

    def test_variance_value_gradients_and_frozen_design(self):
        q = torch.tensor([[.1, .6, .2], [.4, .65, .3]], requires_grad=True)
        design = fixed_design()
        for k in ('M', 'v', 'p', 'z'):
            design[k].requires_grad_()
        value = h.comparison_variance_loss(q, **design)
        # Centers are .5 and .25. U pairs are (.4,.1) and (.5,-.3).
        self.assertAlmostEqual(value.item(), .25 * (.3**2 + .8**2), places=6)
        value.backward()
        self.assertGreater(float(q.grad.abs().sum()), 0)
        self.assertTrue(all(design[k].grad is None for k in ('M','v','p','z')))
        design['p'] = torch.tensor([1.,0.])
        with self.assertRaises(ValueError):
            h.comparison_variance_loss(q.detach(), **design)

    def test_selector_and_masked_kl(self):
        sel = h.Selector(4, 3, hidden=12, embed_dim=4)
        x = self.x.requires_grad_()
        target = torch.tensor([[.8,.2,0.],[.1,.3,.6]], requires_grad=True)
        mu = torch.tensor([.3,.7], requires_grad=True)
        p = sel(x, self.mask)
        self.assertTrue(torch.equal(p[~self.mask],torch.zeros_like(p[~self.mask])))
        torch.testing.assert_close(p.sum(1),torch.ones(2))
        expected = sum(mu[i] * sum(target[i,j] * (target[i,j] / p[i,j]).log()
                                   for j in range(3) if self.mask[i,j]) for i in range(2))
        got = h.masked_kl(p, target, self.mask, mu)
        torch.testing.assert_close(got, expected)
        losses = h.fit_selector(sel, x, target, self.mask, mu=mu, epochs=50, lr=.025, batch_size=1)
        self.assertLess(losses[-1],losses[0])
        self.assertIsNone(target.grad)
        self.assertIsNone(x.grad)
        self.assertIsNone(mu.grad)
        self.assertFalse(sel.training)
        one = torch.tensor([[False, True, False], [True, False, False]])
        torch.testing.assert_close(sel(x, one), one.float())
        with self.assertRaises(ValueError):
            sel(x, torch.zeros_like(one))
        with self.assertRaises(ValueError):
            h.masked_kl(p, torch.full_like(p,1/3), self.mask)
        self.roundtrip(sel, x, self.mask)

    def test_heads_fit_full_and_mini(self):
        x = self.x.requires_grad_()
        future = self.future.requires_grad_()
        y = torch.tensor([[0.,1.,float('nan')],[1.,0.,1.]], requires_grad=True)
        for w in (True, False):
            m = h.ReturnHead(4,5,12) if w else h.DirectCritic(4,5,12)
            losses = h.fit_return(m, x, y, future if w else None, mask=self.mask,
                                  epochs=40, lr=.025, batch_size=1 if w else None, seed=5,
                                  design=fixed_design(), lambda_var=.1)
            self.assertFalse(m.training)
            self.assertLess(losses[-1],losses[0])
            self.assertTrue(all(torch.isfinite(param).all() for param in m.parameters()))
            self.roundtrip(m, x, future) if w else self.roundtrip(m, x)
        self.assertIsNone(x.grad)
        self.assertIsNone(y.grad)
        self.assertIsNone(future.grad)
        design = fixed_design()
        design['M'][0,0,2] = 1.
        with self.assertRaises(ValueError):
            h.fit_return(m, x, y, mask=self.mask, epochs=1, design=design, lambda_var=.1)

    def roundtrip(self, model, *args):
        f = io.BytesIO()
        h.save_head(model, f)
        f.seek(0)
        copy = h.load_head(f)
        self.assertIs(type(copy),type(model))
        self.assertFalse(copy.training)
        torch.testing.assert_close(model(*args),copy(*args),rtol=0,atol=0)


if __name__ == '__main__':
    torch.set_num_threads(1)
    print('Testing heads on PyTorch',torch.__version__)
    unittest.main(verbosity=2)
