################################################################################
#
# Copyright (c) 2009 The MadGraph5_aMC@NLO Development team and Contributors
#
# This file is a part of the MadGraph5_aMC@NLO project, an application which
# automatically generates Feynman diagrams and matrix elements for arbitrary
# high-energy processes in the Standard Model and beyond.
#
# It is subject to the MadGraph5_aMC@NLO license which should accompany this
# distribution.
#
# For more information, visit madgraph.phys.ucl.ac.be and amcatnlo.web.cern.ch
#
################################################################################
"""Tests of the multicore submission"""

from __future__ import absolute_import

import threading

import tests.unit_tests as unittest

import madgraph.various.cluster as cluster


class TestMultiCoreFailure(unittest.TestCase):
    """A failing job stops the workers: wait() has to report the failure, also
    when jobs are still in the queue."""

    def test_wait_ends_when_a_job_fails(self):
        multicore = cluster.MultiCore(nb_core=2, cluster_temp_path=None)
        multicore.submit('false')
        for _ in range(8):
            multicore.submit('sleep', ['0.2'])
        result = []

        def wait():
            try:
                multicore.wait('', lambda idle, run, done: None)
            except Exception as error:
                result.append(str(error))

        thread = threading.Thread(target=wait, daemon=True)
        thread.start()
        thread.join(30)
        self.assertFalse(thread.is_alive(), 'wait() never ends')
        self.assertEqual(len(result), 1)
        self.assertIn('non zero status', result[0])

        # and without failure all the jobs are done
        done = []
        multicore = cluster.MultiCore(nb_core=2, cluster_temp_path=None)
        for _ in range(5):
            multicore.submit('true')
        multicore.wait('', lambda idle, run, nb: done.append(nb))
        self.assertEqual(done[-1], 5)
