import unittest
import numpy as np
from terrain import Terrace

class TerrainCases(unittest.TestCase):
    def test_crest_both_directions_and_vertical(self):
        surface = Terrace([-.5,-.2,.2,.5],[0,.35,.35,.15])
        a = np.array([[-1,0,.25],[1,0,.25],[0,0,1],[1,0,.25],[0,0,.5]])
        b = np.array([[1,0,.25],[-1,0,.25],[0,0,0],[1,0,.05],[1,0,.5]])
        np.testing.assert_allclose(surface.first_contact(a,b),
                                   [(.5+.3*.25/.35)/2, (.5+.3*.1/.2)/2,.65,.5,np.inf])

    def test_rotated_and_translated(self):
        surface = Terrace([-1,0,1],[0,.5,0],(0,1),(0,3))
        a = np.array([[0,1,.25],[0,3,.4]])
        b = np.array([[0,5,.25],[0,3,.6]])
        np.testing.assert_allclose(surface.first_contact(a,b),[.375,0])

    def test_flat(self):
        rng = np.random.default_rng(17)
        a,b = rng.random((2,100,3))
        b[:,2] -= 1
        np.testing.assert_allclose(Terrace([0,1],[0,0]).first_contact(a,b),
                                   a[:,2]/(a[:,2]-b[:,2]))

if __name__ == "__main__":
    unittest.main()
