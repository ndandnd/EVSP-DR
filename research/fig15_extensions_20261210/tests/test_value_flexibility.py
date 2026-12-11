"""Optional private-data integration; no optimizer or dataset is bundled."""
import argparse
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code'))
import compute_value_flexibility as V

PRIVATE_WAVE=None


class ValueIntegrationTests(unittest.TestCase):
    def test_private_archive_arithmetic_and_public_outputs(self):
        if PRIVATE_WAVE is None:
            self.skipTest('Private dataset integration requires --wave; no dataset is bundled')
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            report,summary=V.calculate(PRIVATE_WAVE,root)
            self.assertEqual(report['status'],'verified_historical_no_solver')
            self.assertEqual(report['complete_cells'],3765)
            self.assertEqual(report['archived_table_arithmetic_checks'],405)
            self.assertEqual(report['independent_max_saving_identity_checks'],135)
            self.assertEqual(report['midpoint_envelope_checks'],252)
            self.assertEqual(len(summary),15)
            self.assertNotIn('source_sha256',report)
            self.assertFalse((root/'value_flexibility_instances.json').exists())
            self.assertFalse((root/'interpolation_midpoint_bounds.json').exists())
            exported=json.loads((root/'interpolation_midpoint_summary.json').read_text())
            self.assertEqual(len(exported),14)
            self.assertTrue(all('inst' not in r for r in exported))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--wave',type=Path,help='Private historical input; integration is skipped if omitted')
    opts,remaining=parser.parse_known_args()
    PRIVATE_WAVE=opts.wave
    unittest.main(argv=[sys.argv[0],*remaining],verbosity=2)
