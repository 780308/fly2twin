"""Reject a plausible but uncommitted sensor release without ever rendering an image."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from scripts.phase12.runtime import sha,write
from .release import PREP,permit


class TestGrant(unittest.TestCase):
    @unittest.skipUnless((PREP/'lists/lock.json').exists(),'needs the room geometry inventory')
    def test_not_any_ancestor(self):
        name='confirm'
        design=PREP/'lists/confirm.json'
        with TemporaryDirectory() as d:
            path=Path(d)/'permit.json'
            write(path,dict(stage='confirmation',freeze_commit='5e3eab9b337a3b4ebe4b4d27c3299252bfa50620',
                            room_lock_sha256=sha(PREP/'lists/lock.json'),allowed={name:sha(design)}))
            with self.assertRaisesRegex(ValueError,'no confirmation lock'):
                permit(PREP,path,'confirmation',name,design)
