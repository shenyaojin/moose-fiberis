# This file is part of the MOOSE framework
# https://mooseframework.inl.gov
#
# All rights reserved, see COPYRIGHT for full restrictions
# https://github.com/idaholab/moose/blob/master/COPYRIGHT
#
# Licensed under LGPL 2.1, please see LICENSE for details
# https://www.gnu.org/licenses/lgpl-2.1.html

import os
from unittest.mock import patch
from TestHarnessTestCase import TestHarnessTestCase


class TestHarnessTester(TestHarnessTestCase):
    def testDisplayRequired(self):
        """
        Test that the display required is working.
        """

        with patch.dict(os.environ):
            os.environ.pop("DISPLAY", None)
            output = self.runTests("--no-color", "-i", "display_required").output
        self.assertRegex(
            output, r"test_harness\.display_required.*? \[NO DISPLAY\] SKIP"
        )
