import unittest

from src import update_mask


class UpdateMaskTest(unittest.TestCase):
    def test_selftest(self):
        update_mask.selftest()


if __name__ == '__main__':
    unittest.main()
