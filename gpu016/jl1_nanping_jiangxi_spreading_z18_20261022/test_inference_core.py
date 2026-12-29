import tempfile, unittest
from pathlib import Path
import numpy as np
from PIL import Image
from inference_core import make_blocks, read_block, transform_for, ridge_labels, require_download

class GeometryAndScope(unittest.TestCase):
    def test_no_extra_core_tiles_and_north_up_with_halo(self):
        coords=[(120,180),(121,180),(120,181),(145,199)]
        blocks=make_blocks(coords)
        self.assertEqual(sorted(tuple(c) for b in blocks for c in b['coords']), sorted(coords))
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            for x,y in coords:
                p=root/'tiles'/str(x)/f'{y}.tile';p.parent.mkdir(parents=True,exist_ok=True)
                Image.new('RGB',(256,256),(x%256,y%256,20)).save(p,format='PNG')
            b=next(b for b in blocks if (120,180) in map(tuple,b['coords']))
            rgb,valid=read_block(root,b,set(coords))
            self.assertEqual(tuple(rgb[192,192]),(120,180,20))
            self.assertEqual(tuple(rgb[448,192]),(120,181,20))
            self.assertEqual(int(valid.sum()),3*256*256)
            tr=transform_for(b);self.assertLess(tr.e,0)
            self.assertAlmostEqual(tr.a,40075016.68557849/(2**18*256),12)
            with self.assertRaises(FileNotFoundError):read_block(root,b,set(coords)|{(122,180)})
    def test_threshold_road_priority_nodata(self):
        p=np.array([[[.7,.45,.35,.9]],[[.1,.1,.6,.1]]],np.float32)
        valid=np.array([[1,1,1,0]],bool)
        self.assertEqual(ridge_labels(p,valid,.5).tolist(),[[1,0,2,255]])
        self.assertEqual(ridge_labels(p,valid,.4).tolist(),[[1,1,2,255]])
    def test_complete_gate_cannot_accept_wrong_manifest_or_partial_count(self):
        plan=dict(coords_sha256='a',tile_count=4)
        require_download(plan,dict(status='download_verified',coords_sha256='a',verified_tiles=4))
        for s in [dict(status='download_verified',coords_sha256='b',verified_tiles=4),dict(status='download_verified',coords_sha256='a',verified_tiles=3),dict(status='download',coords_sha256='a',verified_tiles=4)]:
            with self.assertRaises(ValueError):require_download(plan,s)

if __name__=='__main__':unittest.main()
